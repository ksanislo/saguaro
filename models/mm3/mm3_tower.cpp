// models/mm3/mm3_tower.cpp - MiniMax-M3.1's seat adapter over the engine's own tower (mm3-pictures-144, unit 4).
//
// The encode reads the request's IMG1 blob itself (the family's reader below - the host's img1.hpp skips the
// pixels; the tower's encode reads them, as every in-engine tower's does) and hands each picture's pixels to
// the engine's Vision::encode: the device room an encode takes is the engine's own (its lender's - the experts'
// staging slots - beside what the loop lent), and it is given back after.  The answer is one SVE1 record per
// picture (runtime/sched's sve1_read reads it back and splices the rows at each picture's `start`).
#include "mm3/mm3_tower.hpp"

#include "mm3_vision.hpp"   // (::mm3::Vision's and VisionGeo's definitions - a pure header, no GPU include)

#include <cstdio>
#include <cstdlib>

namespace saguaro::model::mm3 {

namespace {

// IMG1's limits (serve/img1.py, transcribed as runtime/sched/include/saguaro/sched/img1.hpp does): a blob's
// pictures, one side's pixels, one picture's pixels.  The family keeps its own copy (the rule's note: the
// tower's encode reads the blob itself, pixels included).
constexpr int32_t kImg1Magic = 0x31474d49;   // "IMG1"
constexpr int32_t kImg1MaxCount = 4096;
constexpr int32_t kImg1MaxSide = 8192;
constexpr int64_t kImg1MaxPixels = 4194304;
constexpr int32_t kSve1Magic = 0x31455653;   // "SVE1"

struct Pic {
    int64_t start = -1;
    int32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;   // height x width x 3, RGB888, row-major, top row first
};

// The blob's pictures, pixels included.  False + err: not IMG1 (short, magic, count, sides, pixels) - the
// same words serve/img1.py's readers use.
bool img1_read(const std::string& path, std::vector<Pic>& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "mm3: the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    int32_t magic = 0, count = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&count, 4, 1, f) != 1) {
        err = "mm3: not an IMG1 picture file (short header)";
        return false;
    }
    if (magic != kImg1Magic) {
        err = "mm3: not an IMG1 picture file (magic)";
        return false;
    }
    if (count < 1 || count > kImg1MaxCount) {
        err = "mm3: an IMG1 file claims " + std::to_string(count) + " pictures: IMG1 reads 1 .. " +
              std::to_string(kImg1MaxCount);
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        int64_t start = -1;
        int32_t w = 0, h = 0;
        if (std::fread(&start, 8, 1, f) != 1 || std::fread(&w, 4, 1, f) != 1 || std::fread(&h, 4, 1, f) != 1) {
            err = "mm3: not an IMG1 picture file (short record)";
            return false;
        }
        if (w < 1 || w > kImg1MaxSide || h < 1 || h > kImg1MaxSide) {
            err = "mm3: an IMG1 picture is " + std::to_string(w) + " x " + std::to_string(h) +
                  ": IMG1 reads sides of 1 .. " + std::to_string(kImg1MaxSide);
            return false;
        }
        if ((int64_t) w * h > kImg1MaxPixels) {
            err = "mm3: not an IMG1 picture file (pixels)";
            return false;
        }
        Pic p;
        p.start = start;
        p.width = w;
        p.height = h;
        p.rgb.resize((size_t) w * h * 3);
        if (std::fread(p.rgb.data(), 1, p.rgb.size(), f) != p.rgb.size()) {
            err = "mm3: not an IMG1 picture file (pixels)";
            return false;
        }
        out.push_back(std::move(p));
    }
    return true;
}

}  // namespace

uint64_t Mm3Tower::peak_bytes() const { return vis_->room_bytes(); }

int Mm3Tower::tokens_per_picture() const { return (int) ::mm3::vision_tokens_per_picture(vis_->geo()); }

bool Mm3Tower::on_gpu() const { return vis_->device() >= 0; }

int Mm3Tower::device() const { return vis_->device(); }

saguaro::model::vision::PlacePlan Mm3Tower::place(const saguaro::model::vision::PlaceFacts& f) const {
    (void) f;   // (R1's order, as this tower has it: the engine's card, its lender's room beside the loan the
                // loop lent; no park - the loan is not the chats' K/V's - and no CPU path: a picture the room
                // will not hold is refused, and that request alone ends)
    return {true, 0};
}

bool Mm3Tower::encode(const std::string& blob, const std::string& out, std::string& err,
                      const std::atomic<bool>* abandon) {
    if (abandon && abandon->load()) {
        err = "mm3: the encode was abandoned";
        return false;
    }
    std::vector<Pic> pics;
    if (!img1_read(blob, pics, err)) return false;
    if (pics.empty()) {
        err = "mm3: the picture blob carries no pictures";
        return false;
    }
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "mm3: the embeddings file cannot be opened: " + out;
        return false;
    }
    bool ok = true;
    const int factor = vis_->geo().factor();
    const int out_dim = vis_->geo().out_dim;
    for (const Pic& p : pics) {
        if (abandon && abandon->load()) {
            err = "mm3: the encode was abandoned";
            ok = false;
            break;
        }
        std::vector<float> rows;
        if (!vis_->encode(p.rgb.data(), p.width, p.height, rows, err)) {
            ok = false;
            break;
        }
        const int nx = p.width / factor, ny = p.height / factor;
        if (rows.size() != (size_t) nx * ny * (size_t) out_dim) {
            err = "mm3: the tower answered " + std::to_string(rows.size()) + " floats for a " + std::to_string(nx) +
                  " x " + std::to_string(ny) + " picture of " + std::to_string(out_dim) + "-wide rows";
            ok = false;
            break;
        }
        // one SVE1 record (runtime/sched's sve1_read): the int32 header then the rows, row-major
        const int32_t head[5] = {kSve1Magic, (int32_t) ((int64_t) nx * ny), nx, ny, out_dim};
        if (std::fwrite(head, 4, 5, f) != 5 || std::fwrite(rows.data(), 4, rows.size(), f) != rows.size()) {
            err = "mm3: the embeddings file's write failed";
            ok = false;
            break;
        }
    }
    std::fclose(f);
    if (!ok) {
        std::remove(out.c_str());
        return false;
    }
    return true;
}

}  // namespace saguaro::model::mm3