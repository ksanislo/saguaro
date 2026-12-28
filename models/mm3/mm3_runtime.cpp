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
        if (e->vocab() != (int) spec_.info.vocab || e->seqs() != o.seqs) return Status::fail("mm3: the engine loaded another shape than declared");
        engine_ = std::move(e);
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
        if (ctx.logits != nullptr)
            if (Status s = window(*ctx.logits, 1, out); !s.ok) return s;
        engine_->bind(0);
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
            if (!engine_->forward(ids.data() + a, (int) m, (int) (row.pos + (int64_t) a), last ? 1 : 0, last ? out : nullptr, err))
                return Status::fail("mm3: " + err);
        }
        return {};
    }

    Status decode(const Step& step, StepOut& out) override {
        if (!engine_) return Status::fail("mm3: not bound");
        const size_t n = step.rows.size();
        if (step.shape.width != 1) return Status::fail("mm3: drafts are not on the model host yet (a step of width 1)");
        if (n == 0 || n > (size_t) engine_->seqs() || step.tokens.size() < n)
            return Status::fail("mm3: a step of " + std::to_string(n) + " rows (at most " + std::to_string(engine_->seqs()) + ")");
        float* lg = nullptr;
        if (Status s = window(out.logits, (int) n, lg); !s.ok) return s;
        int seq[kMaxRows], pos[kMaxRows];
        for (size_t r = 0; r < n; ++r) {
            if (Status s = seat((int) r, step.rows[r], 1); !s.ok) return s;
            seq[r] = (int) r;
            pos[r] = (int) step.rows[r].pos;
        }
        std::string err;
        if (!engine_->forward_rows(step.tokens.data(), seq, pos, (int) n, lg, err)) return Status::fail("mm3: " + err);
        return {};
    }

    uint64_t give_way(int dev, uint64_t bytes) override { return engine_ ? engine_->give_way(dev, (size_t) bytes) : 0; }
    uint64_t take_back(int dev, uint64_t bytes) override { return engine_ ? engine_->take_back(dev, (size_t) bytes) : 0; }

    // (unit 4) the family's seat adapter over the engine's tower (null without one: the pack carries no tower,
    // or its geometry is unexpected - the placement's note says which)
    saguaro::model::vision::Tower* tower() override { return tower_.get(); }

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
    // the host's logits window: host memory (the placement's logits_dev -1), rows x 1 x vocab
    Status window(const sample::LogitsWindow& w, int rows, float*& out) const {
        if (w.where == sample::Where::kDevice) return Status::fail("mm3: the logits window is host memory, not a card's");
        if (w.rows == nullptr || w.n_rows < rows || w.width != 1 || w.vocab != (int) spec_.info.vocab)
            return Status::fail("mm3: the logits window does not hold " + std::to_string(rows) + " rows of the vocabulary");
        out = const_cast<float*>(w.cell_at(0, 0));   // (the runtime's buffer, written by the model: ARCH 3.1)
        return {};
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
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<Mm3Model>(cfg); }

#endif

}  // namespace saguaro::model::mm3
