// models/ling/ling_vision_host.hpp - Ling's picture tower on the model host (ling-pictures-144 unit 5).
//
// Two things.  First, the vision facts a published mmproj's headers carry (tools/ling/convert_mmproj.py's
// clip.vision.* keys), read without a GPU build - describe()'s vision fact prices the loan with the engine's
// own room arithmetic (src/ling/ling_vision.hpp's inline functions, the same figures src/ling/ling_vision.cu's
// per-encode scratch takes), so the planner counts what the card will be asked for.  Second, the seat adapter
// (LingTower, implemented in ling_host.cu over the engine's own ling::VisionTower): the host's picture step
// (runtime/sched's HostLoop) calls it without naming a family, as with every other tower on the seat
// (models/nemochonk/model/nc_vision.hpp's NcTower is the in-host shape this follows).
//
// The tower computes on a card and nowhere else: the weights stay mmapped on the host and stream into the
// card's room per encode (src/ling/ling_vision.hpp's header note), so there is no CPU reader to fall back to -
// a picture request whose encode cannot get the loan's room ends that request, by name.
#pragma once

#include "ling_gguf.hpp"
#include "ling_vision.hpp"

#include "saguaro/model/model.hpp"

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace saguaro::model::ling {

// The geometry a published mmproj's headers carry - the same reads src/ling/ling_vision.cu's load() makes of
// them (the engine loads the whole tower from the same file).  Throws (std::runtime_error) naming the file on
// one that is not a Ling mmproj (the clip.vision.* keys a mmproj is made of, absent).
inline ::ling::VisionGeo vision_geometry(const std::string& path) {
    const ::ling::GgufSet g(path);
    const auto req = [&g, &path](const char* key) {
        const maya::MetaValue* v = g.get(key);
        if (v == nullptr || !v->is_num())
            throw std::runtime_error("GGUF: " + path + " is not a Ling mmproj (no " + key + ")");
        return v->num();
    };
    ::ling::VisionGeo geo;
    geo.layers = (int) req("clip.vision.block_count");
    geo.dim = (int) req("clip.vision.embedding_length");
    geo.ff = (int) req("clip.vision.feed_forward_length");
    geo.heads = (int) req("clip.vision.attention.head_count");
    geo.hd = geo.heads > 0 ? geo.dim / geo.heads : 0;
    geo.patch = (int) req("clip.vision.patch_size");
    geo.merge = (int) req("clip.vision.spatial_merge_size");
    geo.temporal_patch = (int) ::ling::opt_num(g, "clip.vision.temporal_patch_size", 2);
    const int npos = (int) ::ling::opt_num(g, "clip.vision.num_position_embeddings", 2304);
    geo.grid = (int) std::lround(std::sqrt((double) npos));
    geo.out_dim = (int) req("clip.vision.projection_dim");
    geo.eps = (float) ::ling::opt_num(g, "clip.vision.attention.layer_norm_epsilon", 1e-6);
    geo.rope_theta = (float) ::ling::opt_num(g, "clip.vision.rope_theta", 10000.0);
    geo.min_pixels = (int) ::ling::opt_num(g, "clip.vision.min_pixels", 4096);
    geo.max_pixels = (int) ::ling::opt_num(g, "clip.vision.max_pixels", 4194304);
    geo.image_token = (int) ::ling::opt_num(g, "clip.vision.image_token_id", 157157);
    geo.image_start = (int) ::ling::opt_num(g, "clip.vision.vision_start_token_id", 157158);
    geo.image_end = (int) ::ling::opt_num(g, "clip.vision.vision_end_token_id", 157159);
    if (geo.layers < 1 || geo.heads <= 0 || geo.hd * geo.heads != geo.dim || geo.patch <= 0 || geo.merge <= 0 ||
        geo.out_dim <= 0 || geo.max_pixels < geo.min_pixels || geo.max_side() <= 0 ||
        geo.tokens(geo.max_side(), geo.max_side()) <= 0)
        throw std::runtime_error("GGUF: " + path + " is not a Ling mmproj its tower can read (geometry)");
    return geo;
}

// The facts describe()'s vision spec carries: the activation loan at the tower's maximum input (the engine's
// own room arithmetic at max_side x max_side - the scratch one encode of the largest picture takes) and the
// tokens one picture's span carries (Ling's rule: (max_side / factor)^2, the merged grid's cells).  False +
// err when the file is not a readable mmproj - the caller then reports the vision fact off by name (bind
// refuses a file that is there but broken, by name, as NemoChonk's describe does).
inline bool vision_facts(const std::string& path, uint64_t& peak, int& tokens, std::string& err) {
    try {
        const ::ling::VisionGeo geo = vision_geometry(path);
        peak = (uint64_t) ::ling::vision_max_room_bytes(geo);
        tokens = geo.tokens(geo.max_side(), geo.max_side());
        return peak > 0 && tokens > 0;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The seat adapter (engine builds only: over ling::VisionTower, src/ling/ling_vision.cu).  The constructor
// throws naming the mmproj's problem; a tower that exists reads pictures - on a card, or not at all.
class LingTower final : public vision::Tower {
public:
    explicit LingTower(std::string mmproj_path);
    ~LingTower() override;

    // The activation loan at the tower's maximum input (D-031): vision_max_room_bytes of the mmproj's geometry -
    // the scratch one encode of the largest picture the tower reads takes.  Only the activations are a loan; the
    // weights stay mmapped on the host and are not counted (src/ling/ling_vision.hpp's header note).
    uint64_t peak_bytes() const override;

    // The rows the largest picture the tower reads carries: (max_side / factor)^2 - Ling's rule, no newline row.
    int tokens_per_picture() const override;

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (nx, ny the
    // merged grid's columns and rows, the rows [ny][nx] row-major - the engine's own output order).  False + err:
    // the blob is not IMG1, the tower refused a picture, or the encode failed; `abandon` is checked before the
    // file is opened and before every picture.  The card is the only backend: want_gpu_ false refuses by name.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // Where the LAST encode ran (R1's order answered per encode; the loan is the tower's peak_bytes()).  Reset
    // at every encode's start, set true only by a completed one: a refusal or a failure leaves it false (REVIEW-
    // RESULT F3: the old never-reset member still answered true after the first success plus any later refusal).
    // Lock-free like want_gpu_ - mu_ guards the tower's lifecycle alone (the glimmer twin's convention,
    // models/glimmer/vision/glm_tower.hpp:99-108).
    bool on_gpu() const override { return on_gpu_.load(); }

    // R1's order (QfnTower::place's, models/qfn/qfn_tower.cpp:99-112): the free VRAM now; else the park, then the
    // encode; else - here, a refusal at the next encode, for Ling has no CPU reader to fall back to.  A pure
    // function of the facts (REVIEW-RESULT F1): it reads no per-request state, so a request placed off the card
    // ends that request only and the next request is placed from the facts of its own moment.
    vision::PlacePlan place(const vision::PlaceFacts& f) const override;

    // The backend the loop's place answered for the next encode (host_loop.cpp's run_tower tells it, on the
    // encoder thread, before each encode).  Atomic (REVIEW-RESULT F2, the external twin's own member,
    // models/glimmer/vision/glm_tower.hpp:105): set_gpu and encode run on the encoder thread today, but this is
    // the tower's one mutable per-request state and place() must never read it - lock-free for any caller.
    void set_gpu(bool gpu) override { want_gpu_.store(gpu); }
    void set_device(int dev) override;
    // The card the encodes run on (-1: none told yet).
    int device() const override { return dev_; }
    // Nothing of the tower stands on a card between encodes (the weights are the file's own pages); the room
    // the encode borrowed goes back with the encode's own cleanup.
    void release() override {}
    bool resident() const override { return false; }
    bool release_idle() override { return true; }

private:
    // The tower, loaded on its card at the first encode (set_device comes before it: the host tells the card
    // once, at the loop's start).  False + err when the file will not load.
    bool ensure(std::string& err);

    std::mutex mu_;
    std::string mmproj_;
    ::ling::VisionGeo geo_;
    std::unique_ptr<::ling::VisionTower> tw_;
    int dev_ = -1;
    std::atomic<bool> want_gpu_{true};
    std::atomic<bool> on_gpu_{false};
};

}  // namespace saguaro::model::ling