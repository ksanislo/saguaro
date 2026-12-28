// models/mm3/mm3_runtime.cpp - the family's Model over src/mm3's engine (mm3_runtime.hpp).  Without the engine (a
// CPU-only build, or cards below sm_70 alone) bind() refuses by name.
#include "mm3/mm3_runtime.hpp"

#include "ds4_os.hpp"          // (replace_file: the learned profile's atomic rename, as src/mm3's program does it)
#include "mm3/mm3_spec.hpp"
#include "mm3/mm3_tower.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <vector>

namespace saguaro::model::mm3 {

#if !defined(SAGUARO_MM3_ENGINE)

namespace {
class NoEngine final : public Model {
    static Status no() {
        return Status::fail("mm3: this build has no MiniMax-M3.1 engine (it needs CUDA for sm_70 or newer, or HIP)");
    }
public:
    Status bind(const BindInput&) override { return no(); }
    Status prefill(const SeqView&, std::span<const int32_t>, ReadCtx&) override { return no(); }
    Status decode(const Step&, StepOut&) override { return no(); }
};
}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig&) { return std::make_unique<NoEngine>(); }

#else

namespace {

// (unit 5) The DSpark drafter: the engine's draft behind the host's seat.  propose() runs each conversation's request
// on its own - the engine's draft() takes one conversation at a time - binding that conversation's ring (its state
// part, DRAFT-3) first.  A drafter error never ends an answer: one is said once, every request's count is zeroed and
// the step is made without drafts, and the drafter stays off until the model is loaded again (the engine's own
// context-feed failure - draft_failed() - turns it off the same way).
class Mm3Drafter final : public spec::ModelDrafter {
public:
    Mm3Drafter(::mm3::Model* engine, int part, const ::mm3::DraftRing& ring, int dev)
        : engine_(engine), part_(part), ring_(ring), dev_(dev) {}

    DraftKind kind() const override { return DraftKind::dspark; }
    int max_drafts() const override {
        const int b = engine_ ? engine_->draft_block() : 0;
        return b > 0 ? b - 1 : 0;   // (the block's tokens less the anchor's; DFlash's shape, model.hpp's contract)
    }
    // width_by_cost() stays false: the family's widths are not measured on a card yet, so the host's fixed width
    // (--draft) stands, as host_main's fixed_draft reads it.

    Status propose(std::span<const spec::DraftReq> reqs, spec::DraftOut& out) override {
        if (out.n.size() < reqs.size())
            return Status::fail("mm3: the draft output's counts are fewer than the requests");
        const auto none = [&] { std::fill_n(out.n.begin(), reqs.size(), 0); };
        const auto stop = [&](const std::string& why) { turn_off(why); none(); return Status{}; };
        // (the engine's context feed failed on an earlier step: no drafts from here on, until the next load)
        if (off_.load() || (engine_ != nullptr && engine_->draft_failed())) return none(), Status{};
        for (size_t i = 0; i < reqs.size(); ++i) {
            out.n[i] = 0;
            const spec::DraftReq& r = reqs[i];
            const int w = std::min<int>(r.max_drafts, max_drafts());
            if (w <= 0) continue;
            if ((size_t) w > (size_t) out.stride || (i + 1) * (size_t) out.stride > out.tokens.size() ||
                (!out.q.empty() && (i + 1) * (size_t) out.stride > out.q.size()))
                return stop("the draft output's buffers are smaller than the requests");
            if ((int) r.row.kv.parts.size() <= part_)
                return stop("conversation " + std::to_string(r.row.conv) + " carries no DSpark ring part");
            const PartView& pv = r.row.kv.parts[(size_t) part_];
            if (!pv.vram.base || pv.vram.bytes < ring_.bytes)
                return stop("conversation " + std::to_string(r.row.conv) + "'s DSpark ring is below " +
                            std::to_string(ring_.bytes) + " B");
            if (pv.vram.dev != dev_)
                return stop("conversation " + std::to_string(r.row.conv) + "'s DSpark ring is not on card " +
                            std::to_string(dev_));
            std::string err;
            if (!engine_->bind_draft_ring(pv.vram.base, pv.vram.bytes, err)) return stop(err);
            std::vector<int> drafts;
            std::vector<float> conf;
            if (!engine_->draft(r.anchor, (int) r.row.pos, w, drafts, conf, err)) return stop(err);
            for (int k = 0; k < w; ++k) {
                out.tokens[(i * (size_t) out.stride) + (size_t) k] = drafts[(size_t) k];
                if (!out.q.empty()) out.q[(i * (size_t) out.stride) + (size_t) k] = conf[(size_t) k];
            }
            out.n[i] = w;
        }
        return {};
    }

private:
    Status turn_off(const std::string& why) {
        if (!off_.exchange(true))
            std::fprintf(stderr, "[mm3] the drafter failed (%s): answers go on without drafts until the model is "
                                 "loaded again\n",
                         why.c_str());
        return {};
    }
    ::mm3::Model* engine_;
    int part_;                    // the ring's state part (ModelSpec::state's order)
    ::mm3::DraftRing ring_;       // the ring's geometry (the part's size to bind against)
    int dev_;                     // the head card the draft - and so the ring - live on
    std::atomic<bool> off_{false};
};

class Mm3Model final : public Model {
public:
    explicit Mm3Model(const ModelConfig& cfg) : cfg_(cfg) {}

    Status bind(const BindInput&) override {
        std::string err;
        const auto shape = read_shape(cfg_.pack, err);
        if (!shape) return Status::fail("mm3: " + err);
        spec_ = describe(*shape, cfg_);
        if (!spec_.placement || spec_.placement->devices.empty())
            return Status::fail(spec_.placement && !spec_.placement->notes.empty() ? spec_.placement->notes.front() : "mm3: no placement");
        // (unit 5: the DSpark draft - the ring state part describe() declared IS the switch, so the plan and the load
        // agree; the engine's draft loads with it (o.dspark below) and its ring lives in each conversation's state
        // part, bound per call.  ring_ the geometry the drafter validates a part against.)
        ring_part_ = -1;
        for (size_t i = 0; i < spec_.state.size(); ++i)
            if (spec_.state[i].name == "dspark_ring") ring_part_ = (int) i;
        have_ring_ = ring_part_ >= 0;
        if (have_ring_) {
            draft_switch(cfg_, shape->pk, ring_);   // (the same gate describe() ran: it fills ring_ here)
            ring_dev_ = spec_.state[(size_t) ring_part_].dev;
        }
        ctx_ = cfg_.max_context > 0 ? cfg_.max_context : shape->trained;
        ::mm3::Options o;
        o.pack = cfg_.pack;
        o.host_kv = true;
        o.max_ctx = (int) ctx_;
        o.seqs = std::max(1, cfg_.parallel);
        o.chunk = chunk_tokens(cfg_);
        o.chunk_given = true;   // (the plan booked this chunk's buffers)
        o.staging = staging_slots(cfg_);
        // (unit 4: the tower in the pack itself - the engine loads it when the family's describe() serves it
        // (spec_.vision), on the first card the placement names, as the host's picture step books its loan)
        o.vision = spec_.vision.has_value();
        o.vision_gpu = 0;
        o.kv_k = o.kv_v = kKvFmt;
        o.kv_rot = true;
        o.dspark = have_ring_;   // (unit 5: the engine's DSpark draft, gated by the ring part describe() declared)
        // (unit 3: the family's own settings - the host's config names them, else the environment, as before)
        o.profile = profile_path(cfg_);
        profile_out_ = profile_out_path(cfg_);
        if (!profile_out_.empty())
            std::fprintf(stderr, "[mm3] the learned expert profile is saved to %s at quiet points\n", profile_out_.c_str());
        for (const DevicePlace& d : spec_.placement->devices) {
            if (!o.gpus.empty()) o.layer_split.push_back(d.layers.begin);
            o.gpus.push_back(d.dev);
            int64_t n = -1;
            for (size_t i = 0; i < cfg_.cache_slots.size() && i < cfg_.devices.size(); ++i)
                if (cfg_.devices[i] == d.dev) n = cfg_.cache_slots[i];
            o.host_slots.push_back(n);
        }
        o.host_gather = gather_blocks(cfg_, ctx_, shape->g.blk);
        if (cfg_.expert_ram_bytes >= 0) o.host_pool_gb = (double) cfg_.expert_ram_bytes / (double) (1u << 30);   // (the plan's grant)
        auto e = std::make_unique<::mm3::Model>();
        if (!e->load(o, err)) return Status::fail("mm3: " + err);
        for (const std::string& l : e->info_lines()) std::fprintf(stderr, "[mm3] %s\n", l.c_str());
        // (mm3-joined-144 step 4, unit 8: the switch's load line, as hy4's bind says its own)
        if (dev_logits_on())
            std::fprintf(stderr, "[mm3] the logits window stays on the card (SAGUARO_MM3_DEV_LOGITS=1): the picks run there\n");
        if (e->vocab() != (int) spec_.info.vocab || e->seqs() != o.seqs) return Status::fail("mm3: the engine loaded another shape than declared");
        engine_ = std::move(e);
        // (unit 5: the DSpark drafter - the engine's draft behind the host's seat, when the switch is on.  The
        // engine validates the shape above; the ring part's card is the draft's, so the drafter checks a
        // conversation's ring is on that card before binding it.)
        if (have_ring_)
            drafter_ = std::make_unique<Mm3Drafter>(engine_.get(), ring_part_, ring_, ring_dev_);
        profile_saved_ = engine_->stats().profiled;   // (the loaded profile's routings count: nothing new since the load)
        // (unit 4: the seat adapter over the engine's tower.  The plan's loan and the tower's room are the
        // same figures - mm3_vision.hpp's - a drift says so, by name.)
        if (::mm3::Vision* vis = engine_->vision_tower()) {
            tower_ = std::make_unique<Mm3Tower>(vis);
            if (spec_.vision && vis->room_bytes() != spec_.vision->peak_bytes)
                std::fprintf(stderr, "[mm3] NOTE: the vision loan planned (%llu MiB) differs from the tower's room (%llu MiB)\n",
                             (unsigned long long) (spec_.vision->peak_bytes >> 20),
                             (unsigned long long) (vis->room_bytes() >> 20));
        }
        dim_ = shape->g.dim;
        return {};
    }

    // (the pool is pinned at the load and stays)
    int64_t expert_ram_held() const override { return engine_ ? (int64_t) (engine_->stats().pinned_gb * (double) (1u << 30)) : -1; }
    int read_chunk() const override { return engine_ ? engine_->chunk() : 0; }
    void set_stop_flag(const std::atomic<bool>* flag) override { stop_ = flag; }

    Status prefill(const SeqView& row, std::span<const int32_t> ids, ReadCtx& ctx) override {
        if (!engine_) return Status::fail("mm3: not bound");
        if (ids.empty()) return Status::fail("mm3: an empty prompt chunk");
        if (Status s = seat_images(ctx.pictures); !s.ok) return s;
        if (Status s = seat(0, row, (int64_t) ids.size()); !s.ok) return s;
        float* out = nullptr;
        bool dev = false;
        if (ctx.logits != nullptr)
            if (Status s = window(*ctx.logits, 1, 1, out, dev); !s.ok) return s;   // (a prefill's ReadCtx window stays width 1)
        engine_->bind(0);
        bind_ring(row);   // (unit 5: the draft's context feed writes the prompt's taps into the conversation's ring)
        std::string err;
        const size_t n = ids.size(), step = (size_t) std::max(1, engine_->chunk());
        for (size_t a = 0; a < n; a += step) {
            if (a > 0 && stop_ != nullptr && stop_->load()) {
                Status s;
                s.stopped = true;
                s.done = (int64_t) a;
                return s;
            }
            const size_t m = std::min(step, n - a);
            const bool last = a + m == n && out != nullptr;
            if (!engine_->forward(ids.data() + a, (int) m, (int) (row.pos + (int64_t) a), last ? 1 : 0,
                                  last ? out : nullptr, err, dev))
                return Status::fail("mm3: " + err);
        }
        return {};
    }

    Status decode(const Step& step, StepOut& out) override {
        if (!engine_) return Status::fail("mm3: not bound");
        const size_t n = step.rows.size();
        const int W = step.shape.width;
        // (unit 5: with the drafter on, every step goes row by row through forward() - its context feed is what keeps
        // the draft's ring fed (the engine feeds it only when the call carries no row sequence, mm3_model.cu's
        // chunk_), and forward_rows' batched path skips it.  Without the drafter the step is width 1 and the batched
        // path serves it as before.)
        if (n == 0 || n > (size_t) engine_->seqs() || step.tokens.size() < n * (size_t) W)
            return Status::fail("mm3: a step of " + std::to_string(n) + " rows of width " + std::to_string(W) +
                                " (at most " + std::to_string(engine_->seqs()) + " rows)");
        if (drafter_ == nullptr && W != 1)
            return Status::fail("mm3: a step of width " + std::to_string(W) + " needs the DSpark drafter (none here)");
        float* lg = nullptr;
        bool dev = false;
        if (Status s = window(out.logits, (int) n, W, lg, dev); !s.ok) return s;
        if (drafter_ != nullptr) {
            // (row by row: each row's W tokens at its position, its W logits at its window cell, its ring bound and
            // the engine's sequence bound before the forward whose context feed writes this step's taps to the ring -
            // the same draft-then-verify-per-step flow the engine's own DSpark loop runs, mm3_main.cpp's rounds)
            std::string err;
            const size_t v = (size_t) engine_->vocab();
            for (size_t r = 0; r < n; ++r) {
                if (Status s = seat((int) r, step.rows[r], W); !s.ok) return s;
                bind_ring(step.rows[r]);
                engine_->bind((int) r);
                const int32_t* tok = step.tokens.data() + r * (size_t) W;
                float* row_out = lg + r * (size_t) W * v;   // (= out.logits.cell_at(r, 0): the host reads it there)
                if (!engine_->forward(tok, W, (int) step.rows[r].pos, W, row_out, err, dev))
                    return Status::fail("mm3: " + err);
            }
            return {};
        }
        // (the drafter is off: width 1, the batched path as before)
        int seq[kMaxRows], pos[kMaxRows];
        for (size_t r = 0; r < n; ++r) {
            if (Status s = seat((int) r, step.rows[r], 1); !s.ok) return s;
            seq[r] = (int) r;
            pos[r] = (int) step.rows[r].pos;
        }
        std::string err;
        if (!engine_->forward_rows(step.tokens.data(), seq, pos, (int) n, lg, err, dev)) return Status::fail("mm3: " + err);
        return {};
    }

    uint64_t give_way(int dev, uint64_t bytes) override { return engine_ ? engine_->give_way(dev, (size_t) bytes) : 0; }
    uint64_t take_back(int dev, uint64_t bytes) override { return engine_ ? engine_->take_back(dev, (size_t) bytes) : 0; }

    // (unit 4) the family's seat adapter over the engine's tower (null without one: the pack carries no tower,
    // or its geometry is unexpected - the placement's note says which)
    saguaro::model::vision::Tower* tower() override { return tower_.get(); }

    // (unit 5) the DSpark drafter (null without one: the switch is off - no --draft, or the pack carries no draft)
    spec::ModelDrafter* drafter() override { return drafter_.get(); }

    // (unit 5) returns once the draft's context feed - the ring write behind a step - is done, so the host may move,
    // copy or free the conversation's ring (its state part) without racing the card.  A no-op without the draft.
    void settle(uint64_t /*conv*/) override { if (engine_) engine_->settle_draft(); }

    // A quiet point (the host's loop idle, nothing in flight): the learned expert profile saved beside the last
    // one's, atomically, and only when routings moved since the last save (docs/design/MM3-ON-HOST.md's item 2).
    // The engine counts the loaded profile's routings in stats().profiled, so a load with no traffic since saves
    // nothing; a failed save says so once, by name.
    void quiet() override {
        if (!engine_ || profile_out_.empty()) return;
        const long n = engine_->stats().profiled;
        if (n == profile_saved_) return;
        std::string err;
        const std::string tmp = profile_out_ + ".tmp";
        if (!engine_->save_profile(tmp, err) || !maya::ds4::os::replace_file(tmp, profile_out_)) {
            std::remove(tmp.c_str());
            if (!profile_warned_) {
                profile_warned_ = true;
                std::fprintf(stderr, "[mm3] the expert profile %s not saved: %s\n", profile_out_.c_str(), err.c_str());
            }
            return;
        }
        profile_saved_ = n;
    }

private:
    // (unit 4) the read's pictures as the engine's images: the engine's forwards splice them at the image
    // tokens' positions (absolute, intersected with each chunk), an empty set clearing the last prompt's.
    // Every prefill call seats them anew, so a read's chunks - and another row's reads between them - carry
    // the right picture's rows, whichever way the loop interleaves.
    Status seat_images(std::span<const PictureRows> pics) {
        std::vector<::mm3::Model::Image> imgs;
        imgs.reserve(pics.size());
        for (const PictureRows& p : pics) {
            if (p.n_embd != dim_)
                return Status::fail("mm3: the picture rows are " + std::to_string(p.n_embd) +
                                    "-wide, the model's embedding is " + std::to_string(dim_) + "-wide");
            imgs.push_back({(int) p.pos, std::vector<float>(p.rows, p.rows + (size_t) p.n * (size_t) p.n_embd)});
        }
        engine_->set_images(std::move(imgs));
        return {};
    }
    // the row's state as the engine's sequence s, room for n tokens at its position
    Status seat(int s, const SeqView& row, int64_t n) {
        if (row.pos < 0 || row.pos + n > ctx_) return Status::fail("mm3: the context is full (" + std::to_string(ctx_) + ")");
        std::string err;
        if (!layer_caches(spec_, row.kv, row.pos, row.pos + n, caches_, err)) return Status::fail(err);
        if (!engine_->set_host_kv(s, caches_.data(), err)) return Status::fail("mm3: " + err);
        return {};
    }
    // the logits window: host memory (the placement's logits_dev -1) or - with SAGUARO_MM3_DEV_LOGITS=1 and the
    // placement's logits_dev naming the head card (mm3-joined-144 step 4, unit 8) - the head card's: rows x width
    // x vocab either way.  `dev` says which, and the engine's copy follows (mm3_model.cu's chunk_).
    Status window(const sample::LogitsWindow& w, int rows, int width, float*& out, bool& dev) const {
        if (w.where != sample::Where::kHost && w.where != sample::Where::kDevice)
            return Status::fail("mm3: the logits window is host memory or the head card's, not a unified one");
        if (w.rows == nullptr || w.n_rows < rows || w.width != width || w.vocab != (int) spec_.info.vocab)
            return Status::fail("mm3: the logits window does not hold " + std::to_string(rows) + " rows of the vocabulary");
        dev = w.where == sample::Where::kDevice;
        out = const_cast<float*>(w.cell_at(0, 0));   // (the runtime's buffer, written by the model: ARCH 3.1)
        return {};
    }
    // (unit 5) binds the conversation's DSpark ring into the draft.  Best effort: a ring that cannot be bound is a
    // state that should not happen - the draft's context feed refuses it (the engine says so once and the
    // conversation decodes without drafts), so this never fails the call.  A no-op without the draft.
    void bind_ring(const SeqView& row) {
        if (ring_part_ < 0 || !engine_) return;
        if ((int) row.kv.parts.size() <= ring_part_) return;
        const PartView& pv = row.kv.parts[(size_t) ring_part_];
        if (!pv.vram.base || pv.vram.bytes < ring_.bytes) return;
        std::string err;
        (void) engine_->bind_draft_ring(pv.vram.base, pv.vram.bytes, err);
    }

    ModelConfig cfg_;
    ModelSpec spec_;
    int64_t ctx_ = 0;
    std::unique_ptr<::mm3::Model> engine_;
    std::vector<::mm3::HostKv> caches_;
    const std::atomic<bool>* stop_ = nullptr;
    std::string profile_out_;   // (unit 3: where quiet()'s saves the learned profile; empty: never)
    long profile_saved_ = -1;   // (the routings count of the last save, or of the load)
    bool profile_warned_ = false;
    std::unique_ptr<Mm3Tower> tower_;   // (unit 4: the engine's tower behind the vision seat; null: text only)
    int dim_ = 0;                       // (the model's embedding width: the picture rows' n_embd)
    // (unit 5: the DSpark draft.  have_ring_ is the switch describe() declared - the ring state part's presence -
    // so the plan and the load agree; ring_ its geometry; ring_part_ the part's index in spec_.state; ring_dev_ the
    // head card the draft - and so the ring - live on.  drafter_ is the engine's draft behind the host's seat.)
    bool have_ring_ = false;
    ::mm3::DraftRing ring_;
    int ring_part_ = -1;
    int ring_dev_ = -1;
    std::unique_ptr<Mm3Drafter> drafter_;
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Mm3Model>(cfg); }

#endif

}  // namespace saguaro::model::mm3
