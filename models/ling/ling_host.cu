// models/ling/ling_host.cu - Ling behind the model host's interface: ling::Model (src/ling) with the conversations'
// state in the host's regions.  A step runs its rows one after another, as saguaro-ling --parallel does.
// The pictures (ling-pictures-144 unit 5): the engine's own tower (ling::VisionTower) behind the host's vision
// seat (LingTower, ling_vision_host.hpp's), the read's PictureRows spliced by the engine's prefill, and the
// conversation's M-RoPE rope delta kept in its state (StateMeta::reserved[0]) across chunks and turns.
#include "ling/ling_host.hpp"

#include "ling/ling_spec.hpp"
#include "ling/ling_vision_host.hpp"
#include "ling_model.hpp"
#include "saguaro/sched/img1.hpp"

#include <atomic>
#include <cstdio>
#include <exception>
#include <utility>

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

vision::PlacePlan LingTower::place(const vision::PlaceFacts& f) const {   // (QfnTower::place, models/qfn/qfn_tower.cpp)
    vision::PlacePlan plan;
    if (!want_gpu_) return plan;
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
    if (!want_gpu_) {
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
    on_gpu_ = true;
    return in.close() && to.close();
}

namespace {

class LingModel final : public Model {
public:
    explicit LingModel(ModelConfig cfg) : cfg_(std::move(cfg)) {}

    Status bind(const BindInput&) override {
        try {
            Facts f = read_facts(cfg_.pack);
            if (const std::string why = make_shape(f, cfg_, &shape_); !why.empty()) return Status::fail(why);
            state_parts(f.c, shape_.split, shape_.devices, shape_.q8, shape_.ctx, &index_);
            ::ling::Options o;
            o.host_state = true;
            o.host_rows = std::max(1, cfg_.parallel);
            o.ctx = (int) shape_.ctx;
            o.kv_q8 = shape_.q8;
            o.mmproj_path = cfg_.mmproj;   // (the engine loads the tower itself: the M-RoPE factor, and the refuse-by-name of a broken file)
            if (cfg_.expert_ram_bytes >= 0) o.ram_cap_gib = (double) cfg_.expert_ram_bytes / (double) (1ull << 30);
            o.prefill_chunk = shape_.chunk;
            o.gpus = shape_.devices;
            o.auto_sort_gpus = false;   // (the plan's cards, in its order)
            for (const LayerRange& r : shape_.split) o.layer_split.push_back(r.end - r.begin);
            for (size_t i = 0; i < shape_.devices.size(); ++i) {
                const int64_t slots = i < cfg_.cache_slots.size() ? cfg_.cache_slots[i] : -1;
                o.host_pool_bytes.push_back(slots < 0 ? -1.0 : (double) slots * (double) f.max_blob);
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
            vocab_ = engine_->cfg().vocab;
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
            if (ctx.logits && done == (int64_t) chunk.size()) copy_logits(lg, *ctx.logits, 0);
            return done;
        });
    }

    Status decode(const Step& step, StepOut& out) override {
        if (step.shape.width != 1) return Status::fail("ling: a step of more than one token a row is not on the model host yet");
        if (step.rows.size() > step.tokens.size()) return Status::fail("ling: a step with fewer tokens than rows");
        for (size_t r = 0; r < step.rows.size(); ++r) {
            const SeqView& row = step.rows[r];
            const Status s = run(row, 1, [&]() -> int64_t {
                copy_logits(engine_->step(step.tokens[r], (int) row.pos), out.logits, (int) r);
                return 1;
            });
            if (!s.ok) return s;
        }
        return {};
    }

    // Two or more cards take turns on a chunk's blocks: enough of them that the later cards are not idle.
    int read_chunk() const override { return shape_.devices.size() > 1 ? shape_.chunk * 2 * (int) shape_.devices.size() : shape_.chunk; }

    int64_t expert_ram_held() const override { return engine_ ? (int64_t) engine_->host_ram_bytes() : -1; }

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

    // (a stop, or the chat's own cancel, ends a read of several cards between blocks)
    void set_stop_flag(const std::atomic<bool>* flag) override {
        stop_ = flag;
        if (engine_) engine_->host_stop(flag);
    }

private:
    // One call on one conversation: its state bound, its position checked, `fn` (the tokens it did), then the position
    // moved on by those: fewer than `n` is a call the host stopped, whose tokens stand.  A call
    // that failed half way leaves the recurrent state unusable: only a call at 0 is taken after it.
    template <class Fn>
    Status run(const SeqView& row, int64_t n, Fn&& fn) {
        if (!engine_) return Status::fail("ling: not bound");
        if (row.pos < 0 || row.pos + n > shape_.ctx)
            return Status::fail("ling: positions " + std::to_string(row.pos) + ".." + std::to_string(row.pos + n) + " are past the context");
        std::vector<LayerState> ls;
        if (const std::string why = layer_states(engine_->cfg(), shape_.split, index_, row.kv, row.pos + n, &ls); !why.empty())
            return Status::fail(why);
        const PartRegion& mr = row.kv.parts[(size_t) index_.meta].host;
        if (!mr.base || mr.bytes < sizeof(StateMeta)) return Status::fail("ling: no room for the state's position");
        StateMeta& meta = *(StateMeta*) mr.base;
        if (row.pos != 0 && row.pos != meta.len)
            return Status::fail("ling: conversation " + std::to_string(row.conv) + " stands at " + std::to_string(meta.len) +
                                " positions; a call at " + std::to_string(row.pos) + " is neither its next position nor 0");
        const int64_t end = row.pos + n;
        const RowLevel level = row_level(index_, row.kv, row.pos);
        if (level == kMixed)
            return Status::fail("ling: conversation " + std::to_string(row.conv) +
                                " failed while its rows moved to another rope level: only a call at 0 is taken");
        try {
            ::ling::Model::HostState h;
            for (const LayerState& l : ls) {
                h.lat.push_back(l.lat);
                h.k_pe.push_back((uint16_t*) l.k_pe);
                h.state.push_back((float*) l.state);
                h.conv.push_back((float*) l.conv);
            }
            meta.len = -1;
            const bool turns = engine_->host_turns_rows(row.pos, end, level);
            if (turns) set_row_level(index_, row.kv, 0, row.pos, kMixed);
            engine_->host_bind(h, row.pos, end, level);
            engine_->host_mrope(meta.reserved[0]);   // (the conversation's M-RoPE delta: host_bind clears it per call, but it belongs to the conversation)
            if (row.pos == 0) engine_->reset();
            const int64_t done = fn();
            engine_->host_sync();
            set_row_level(index_, row.kv, turns ? 0 : row.pos, row.pos + done, engine_->rope_level() ? kYarn : kPlain);
            meta.len = row.pos + done;
            meta.reserved[0] = engine_->rope_delta();   // (the delta this call left: the next chunk and step continue from it)
            if (done < n) return Status{true, "", true, done};
            return {};
        } catch (const std::exception& e) {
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

    // The engine's logits row into the host's window, complete on return.
    void copy_logits(const float* lg, const sample::LogitsWindow& w, int row) {
        if (!lg || !w.rows || row >= w.n_rows || w.vocab < vocab_) throw std::runtime_error("no logits row for the step");
        const cudaStream_t s = engine_->output_stream();
        cudaSetDevice(engine_->output_dev());
        cudaError_t e = cudaMemcpyAsync((void*) w.cell_at(row, 0), lg, (size_t) vocab_ * sizeof(float), cudaMemcpyDefault, s);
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
};

}  // namespace

std::unique_ptr<Model> make_model(const ModelConfig& cfg) { return std::make_unique<LingModel>(cfg); }

}  // namespace saguaro::model::ling
