// models/ds4/ds4_tower.cpp - DeepSeek-V4.1's seat adapter over the engine's own tower (ds4_tower.hpp).
//
// The encode reads the request's IMG1 blob itself (the family's reader in ds4_tower.hpp - the host's img1.hpp
// skips the pixels; the tower's encode reads them, as every in-engine tower's does) and hands each picture's
// pixels to the seated encoder: the engine's Model::encode_image, which builds the picture's span (the three
// image marks and the aligner's rows between them, BF16) on the engine's card and gives the room back.  The
// answer is one SVE1 record per picture (runtime/sched's sve1_read reads it back and splices the rows at each
// picture's `start`).  The engine's own mutex is the seated callback's (host_loop.cpp runs the encode on its
// own thread beside every other row's reads and steps; the engine is single-threaded by origin), so this file
// names no engine and holds no lock.
#include "ds4/ds4_tower.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

namespace saguaro::model::ds4 {

bool Ds4Tower::encode(const std::string& blob, const std::string& out, std::string& err,
                      const std::atomic<bool>* abandon) {
    if (abandon && abandon->load()) {
        err = "ds4: the encode was abandoned";
        return false;
    }
    if (!span_of_) {
        err = "ds4: the tower has no encoder seated";
        return false;
    }
    std::vector<Ds4Pic> pics;
    if (!ds4_img1_read(blob, pics, err)) return false;
    if (pics.empty()) {
        err = "ds4: the picture blob carries no pictures";
        return false;
    }
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        err = "ds4: the embeddings file cannot be opened: " + out;
        return false;
    }
    bool ok = true;
    std::vector<uint16_t> span;
    std::vector<float> rows;
    for (const Ds4Pic& p : pics) {
        if (abandon && abandon->load()) {
            err = "ds4: the encode was abandoned";
            ok = false;
            break;
        }
        span.clear();
        if (!span_of_(p.rgb.data(), p.width, p.height, span, err)) {
            ok = false;
            break;
        }
        // the span is whole rows of the engine's width: n_tokens = span / dim_, and the engine indexes its
        // image rows flat (start + r), so the record's grid is one row of n_tokens (nx = n_tokens, ny = 1).
        if (dim_ <= 0 || span.empty() || span.size() % (size_t) dim_ != 0) {
            err = "ds4: the tower answered " + std::to_string(span.size()) + " half words for a " +
                  std::to_string(p.width) + " x " + std::to_string(p.height) + " picture of " +
                  std::to_string(dim_) + "-wide rows";
            ok = false;
            break;
        }
        const int64_t n_tokens = (int64_t) (span.size() / (size_t) dim_);
        if (n_tokens > (int64_t) std::numeric_limits<int32_t>::max()) {
            err = "ds4: the tower answered a span of " + std::to_string(n_tokens) + " tokens";
            ok = false;
            break;
        }
        rows.resize(span.size());
        for (size_t i = 0; i < span.size(); ++i) rows[i] = ds4_bf16_to_f32(span[i]);
        // one SVE1 record (runtime/sched's sve1_read): the int32 header then the rows, row-major
        const int32_t head[5] = {kDs4Sve1Magic, (int32_t) n_tokens, (int32_t) n_tokens, 1, dim_};
        if (std::fwrite(head, 4, 5, f) != 5 || std::fwrite(rows.data(), 4, rows.size(), f) != rows.size()) {
            err = "ds4: the embeddings file's write failed";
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

}  // namespace saguaro::model::ds4