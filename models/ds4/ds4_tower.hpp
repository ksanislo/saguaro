// models/ds4/ds4_tower.hpp - DeepSeek-V4.1's seat adapter over the engine's own tower (ds4-pictures-144, unit 6).
//
// The host's picture step (runtime/sched's HostLoop) encodes a request's IMG1 blob with the family's
// vision::Tower and splices the SVE1 answer's rows into every read (host-pictures-141 step 1).  This is the
// DS4 seat adapter over the ENGINE'S OWN tower (src/ds4's maya::ds4::VisionTower, loaded by the engine the
// family's Model holds, as models/mm3/mm3_tower.hpp is MiniMax's): the pack's tower needs no mmproj file
// beside the pack, and the weights stay where the engine's load put them (pinned host memory, streamed a block
// at a time; nothing of the tower stays on the card between pictures - an encode is handed its room and gives
// it back, ds4_vision.cuh's header).
//
// The seam is a callback, not the engine: Ds4Model seats an encoder that takes the engine's own mutex and calls
// Model::encode_image (ds4_model.cu's span build: the three image marks, the aligner's rows between them); this
// file never names maya::ds4::Model, so the tower is pure CPU and the family's test seats a fake encoder (the
// fake card) without the engine's symbols.  The engine is single-threaded by origin and the loop runs the encode
// on its own thread beside every other row's reads and steps (host_loop.cpp's pic_turn/encode_loop), so the
// engine's own rule is one call at a time - the mutex is the seat's, not the tower's.
//
// Q9 (ref/DECISIONS-ken-glimmer.md), as mm3 has it: nothing is resident between pictures - an encode takes the
// device room it needs and gives it back (the engine's own rule): the prompt buffers and the expert slots lent
// for it (ds4_model.cu's take_vis_room), or free memory.  The engine's tower has no CPU path: a picture the room
// will not hold is refused, and that request alone ends (place()'s answer says so; encode()'s partial file goes).
#pragma once

#include "saguaro/model/model.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace saguaro::model::ds4 {

// IMG1's limits (serve/img1.py, transcribed as runtime/sched/include/saguaro/sched/img1.hpp does): a blob's
// pictures, one side's pixels, one picture's pixels.  The family keeps its own copy (the rule's note: the
// tower's encode reads the blob itself, pixels included - models/mm3/mm3_tower.cpp's copy is the pattern).
inline constexpr int32_t kDs4Img1Magic = 0x31474d49;   // "IMG1"
inline constexpr int32_t kDs4Img1MaxCount = 4096;
inline constexpr int32_t kDs4Img1MaxSide = 8192;
inline constexpr int64_t kDs4Img1MaxPixels = 4194304;
inline constexpr int32_t kDs4Sve1Magic = 0x31455653;   // "SVE1"

/// One IMG1 picture record's header and pixels (the family's copy; runtime/sched's reader skips the pixels).
struct Ds4Pic {
    int64_t start = -1;
    int32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;   // height x width x 3, RGB888, row-major, top row first
};

// The blob's pictures, pixels included.  False + err: not IMG1 (short, magic, count, sides, pixels) - the
// same words serve/img1.py's readers use.
inline bool ds4_img1_read(const std::string& path, std::vector<Ds4Pic>& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "ds4: the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    int32_t magic = 0, count = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&count, 4, 1, f) != 1) {
        err = "ds4: not an IMG1 picture file (short header)";
        return false;
    }
    if (magic != kDs4Img1Magic) {
        err = "ds4: not an IMG1 picture file (magic)";
        return false;
    }
    if (count < 1 || count > kDs4Img1MaxCount) {
        err = "ds4: an IMG1 file claims " + std::to_string(count) + " pictures: IMG1 reads 1 .. " +
              std::to_string(kDs4Img1MaxCount);
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        int64_t start = -1;
        int32_t w = 0, h = 0;
        if (std::fread(&start, 8, 1, f) != 1 || std::fread(&w, 4, 1, f) != 1 || std::fread(&h, 4, 1, f) != 1) {
            err = "ds4: not an IMG1 picture file (short record)";
            return false;
        }
        if (w < 1 || w > kDs4Img1MaxSide || h < 1 || h > kDs4Img1MaxSide) {
            err = "ds4: an IMG1 picture is " + std::to_string(w) + " x " + std::to_string(h) +
                  ": IMG1 reads sides of 1 .. " + std::to_string(kDs4Img1MaxSide);
            return false;
        }
        if ((int64_t) w * h > kDs4Img1MaxPixels) {
            err = "ds4: not an IMG1 picture file (pixels)";
            return false;
        }
        Ds4Pic p;
        p.start = start;
        p.width = w;
        p.height = h;
        p.rgb.resize((size_t) w * h * 3);
        if (std::fread(p.rgb.data(), 1, p.rgb.size(), f) != p.rgb.size()) {
            err = "ds4: not an IMG1 picture file (pixels)";
            return false;
        }
        out.push_back(std::move(p));
    }
    return true;
}

// The tower's rows are BF16 (the engine's aligner, ds4_vision.cuh's encode) and the SVE1 record's rows are
// f32 (runtime/sched's sve1_read): widen on the way out, narrow on the way in.  Both directions are exact for
// values that came from BF16 (the seat's rows round trip); a float's high half is its BF16 form.
inline float ds4_bf16_to_f32(uint16_t bf) {
    const uint32_t bits = ((uint32_t) bf) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
inline uint16_t ds4_f32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof bits);
    return (uint16_t) (bits >> 16);
}

// The engine's call, as the seat asks it: one picture's pixels (height x width x 3, RGB888) -> its span's rows
// (BF16, the engine's own span build's shape: n_h * (n_w + 1) + 2 tokens of dim_ half words, the marks
// included - ds4_model.cu's encode_image).  The seat's callback holds the engine's mutex; false + err: the
// picture was refused (its side not a multiple of the patch, the room would not hold it, ...).
using Ds4SpanEncoder = std::function<bool(const uint8_t* rgb, int width, int height, std::vector<uint16_t>& span,
                                          std::string& err)>;

/// The family's seat adapter.  Pure: no engine, no device - the encode is the seated callback's, and the facts
/// (the loan, the tokens a picture carries, the card) come from the pack and the load (Ds4Model seats it after
/// the engine's load, from the pack's vision facts and the engine's own answers).  Nothing is owned or started
/// here; the callback must outlive the tower (Ds4Model holds both).
class Ds4Tower final : public saguaro::model::vision::Tower {
public:
    Ds4Tower(Ds4SpanEncoder span_of, int dim, uint64_t peak_bytes, int tokens_per_picture, int device)
        : span_of_(std::move(span_of)), dim_(dim), peak_bytes_(peak_bytes), tokens_per_picture_(tokens_per_picture),
          device_(device) {}

    // The activation loan at the tower's maximum input (D-031): the device memory one encode of the largest
    // picture the tower reads takes - the engine's own figure (the pack books it from vision_room_max, the load
    // answers room_bytes; the two must agree, and Ds4Model's drift note says so when they do not).  Q9: only the
    // activations are a loan; the weights stay in pinned host memory and are not counted.
    uint64_t peak_bytes() const override { return peak_bytes_; }

    // The tokens one picture's span carries in the prompt at most (the engine's rule: n_h * (n_w + 1) + 2 within
    // the geometry's max_tokens, ds4_vision.cuh's VisionGeo).  The server scales every picture to the tower's
    // maximum before encoding (the seat's contract), so this is also the worst case the loan is sized against.
    int tokens_per_picture() const override { return tokens_per_picture_; }

    // One encode: the IMG1 blob's pictures in prompt order -> one SVE1 file, one record per picture (the
    // host's sve1_read reads it back and splices the rows at each picture's `start`).  False + err: the blob is
    // not IMG1, the seated encoder refused a picture, or the write failed; the partial file is removed.
    // `abandon` is checked before the file is opened and before every picture: an abandoned encode writes no
    // usable file.
    bool encode(const std::string& blob, const std::string& out, std::string& err,
                const std::atomic<bool>* abandon = nullptr) override;

    // The encodes run on the engine's card (the engine's vision_device()); the engine's tower has no CPU path,
    // so a card encode that failed runs again at the same card (run_tower's CPU retry cannot help it).
    bool on_gpu() const override { return device_ >= 0; }

    // The card the encodes run on, as this process numbers it (the engine's vision_device - the plan's first
    // card).  -1 without the engine's tower.
    int device() const override { return device_; }

    // R1's order, as this tower has it: the encode runs on the engine's card - its room is the engine's to give
    // (the prompt buffers and the expert slots lent for it, ds4_model.cu's take_vis_room) - and there is no CPU
    // path: a picture the room will not hold is refused, and that request alone ends.  No park: the loan is not
    // the chats' K/V's (as mm3's seat, models/mm3/mm3_tower.cpp).
    saguaro::model::vision::PlacePlan place(const saguaro::model::vision::PlaceFacts& f) const override {
        (void) f;
        return {true, 0};
    }

private:
    Ds4SpanEncoder span_of_;   // the seated engine call (holds the engine's mutex; must outlive the tower)
    int dim_;                  // the engine's embedding width (the span's rows' width)
    uint64_t peak_bytes_;      // the pack's booked loan (vision_room_max of the pack's geometry)
    int tokens_per_picture_;   // the pack's figure (the geometry's max_tokens)
    int device_;               // the engine's card (-1: none)
};

}  // namespace saguaro::model::ds4