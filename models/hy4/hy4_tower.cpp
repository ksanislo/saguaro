// models/hy4/hy4_tower.cpp - see hy4_tower.hpp.  The encode reads the request's IMG1 blob itself (the family's
// reader below - the host's img1.hpp skips the pixels; the tower's encode reads them, as every in-engine tower's
// does) and hands each picture's pixels to the engine's Model::encode_image (the seat's TowerEngine::encode): the
// device room an encode takes is the engine's own (lent by the head GPU's prompt buffers, or allocated and freed
// by the encode), and it is given back after.  The answer is one SVE1 record per picture (runtime/sched's
// sve1_read reads it back and splices the rows at each picture's `start`).
#include "hy4/hy4_tower.hpp"

#include <cstdio>
#include <cstdlib>

namespace saguaro::model::hy4fam {

namespace {

// IMG1's limits (serve/img1.py, transcribed as runtime/sched/include/saguaro/sched/img1.hpp does): a blob's
// pictures, one side's pixels, one picture's pixels.  The family keeps its own copy (the rule's note: the tower's
// encode reads the blob itself, pixels included).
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

// The blob's pictures, pixels included.  False + err: not IMG1 (short, magic, count, sides, pixels) - the same
// words serve/img1.py's readers use.
bool img1_read(const std::string& path, std::vector<Pic>& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "hy4: the picture file cannot be opened: " + path;
        return false;
    }
    struct Close {
        FILE* f;
        ~Close() { std::fclose(f); }
    } close{f};
    int32_t magic = 0, count = 0;
    if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&count, 4, 1, f) != 1) {
        err = "hy4: not an IMG1 picture file (short header)";
        return false;
    }
    if (magic != kImg1Magic) {
        err = "hy4: not an IMG1 picture file (magic)";
        return false;
    }
    if (count < 1 || count > kImg1MaxCount) {
        err = "hy4: an IMG1 file claims " + std::to_string(count) + " pictures: IMG1 reads 1 .. " +
              std::to_string(kImg1MaxCount);
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        int64_t start = -1;
        int32_t w = 0, h = 0;
        if (std::fread(&start, 8, 1, f) != 1 || std::fread(&w, 4, 1, f) != 1 || std::fread(&h, 4, 1, f) != 1) {
            err = "hy4: not an IMG1 picture file (short record)";
            return false;
        }
        if (w < 1 || w > kImg1MaxSide || h < 1 || h > kImg1MaxSide) {
            err = "hy4: an IMG1 picture is " + std::to_string(w) + " x " + std::to_string(h) +
                  ": IMG1 reads sides of 1 .. " + std::to_string(kImg1MaxSide);
            return false;
        }
        if ((int64_t) w * h > kImg1MaxPixels) {
            err = "hy4: not an IMG1 picture file (pixels)";
            return false;
        }
        Pic p;
        p.start = start;
        p.width = w;
        p.height = h;
        p.rgb.resize((size_t) w * h * 3);
        if (std::fread(p.rgb.data(), 1, p.rgb.size(), f) != p.rgb.size()) {
            err = "hy4: not an IMG1 picture file (pixels)";
            return false;
        }
        out.push_back(std::move(p));
    }
    return true;
}

}  // namespace

int Hy4Tower::tokens_per_picture() const {
    if (!e_.geo) return 1;
    return (int) ::hy4::vision_tokens_per_picture(*e_.geo);
}

saguaro::model::vision::PlacePlan Hy4Tower::place(const saguaro::model::vision::PlaceFacts& f) const {
    (void) f;   // (R1's order, as this tower has it: the engine's card, its room - the head GPU's prompt buffers
                // beside what the loop lent - and no CPU path: a picture the room will not hold is refused, and
                // that request alone ends.  No park: the loan is not the chats' K/V's.)
    return {true, 0};
}

bool Hy4Tower::encode(const std::string& blob, const std::string& out, std::string& err,
                      const std::atomic<bool>* abandon) {
    if (abandon && abandon->load()) {
        err = "hy4: the encode was abandoned";
        return false;
    }
    if (!e_.geo || !e_.encode) {
        err = "hy4: the model host serves no pictures for this start (no vision tower loaded)";
        return false;
    }
    std::vector<Pic> pics;
    if (!img1_read(blob, pics, err)) return false;
    if (pics.empty()) {
        err = "hy4: the picture blob carries no pictures";
        return false;
    }
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "hy4: the embeddings file cannot be opened: " + out;
        return false;
    }
    bool ok = true;
    const ::hy4::VisionGeo& g = *e_.geo;
    const int factor = g.factor();
    const int64_t out_dim = g.out_dim;   // the rows' width (the geometry check ties it to the model's embedding)
    for (const Pic& p : pics) {
        if (abandon && abandon->load()) {
            err = "hy4: the encode was abandoned";
            ok = false;
            break;
        }
        std::vector<float> rows;
        if (!e_.encode(p.rgb.data(), p.width, p.height, rows, err)) {
            ok = false;
            break;
        }
        // the engine's encode_image checked the rows against the tower's rule (tokens(w, h) of out_dim); derive
        // the record's counts from them (a defensive check: the rows are whole rows of out_dim)
        if (rows.empty() || rows.size() % (size_t) out_dim != 0) {
            err = "hy4: the tower answered " + std::to_string(rows.size()) + " floats for a " + std::to_string(p.width) +
                  " x " + std::to_string(p.height) + " picture of " + std::to_string(out_dim) + "-wide rows";
            ok = false;
            break;
        }
        const int64_t n_tokens = (int64_t) rows.size() / (size_t) out_dim;
        // one SVE1 record (runtime/sched's sve1_read): the int32 header then the rows, row-major.  nx, ny are the
        // picture's block grid (informational - Hy4's rows are one block plus a newline a row of them, not a flat
        // nx x ny, and the host splices by n_tokens at the picture's start)
        const int32_t nx = p.width / factor, ny = p.height / factor;
        const int32_t head[5] = {kSve1Magic, (int32_t) n_tokens, nx, ny, (int32_t) out_dim};
        if (std::fwrite(head, 4, 5, f) != 5 || std::fwrite(rows.data(), 4, rows.size(), f) != rows.size()) {
            err = "hy4: the embeddings file's write failed";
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

}  // namespace saguaro::model::hy4fam