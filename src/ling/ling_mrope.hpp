// The M-RoPE positions of a prompt piece with pictures: three rows (time, height, width), equal for text.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ling {

struct MropeSpan {
    int64_t start = 0;   // the picture's first token in the conversation
    int gh = 0, gw = 0;  // its rows and columns of tokens
};

// Fills out[3][n] for the tokens pos0 .. pos0 + n - 1.  delta: the next token's index less its position; inside a
// picture every token has the picture's time index, so a piece may begin and end anywhere in one.
inline void mrope_table(const std::vector<MropeSpan>& spans, int64_t pos0, int n, int delta, std::vector<int>& out) {
    out.assign((size_t) 3 * (size_t) n, 0);
    int idx = (int) pos0 + delta;
    for (int i = 0; i < n;) {
        const int64_t g = pos0 + i;
        const MropeSpan* hit = nullptr;
        for (const MropeSpan& s : spans)
            if (g >= s.start && g < s.start + (int64_t) s.gh * s.gw) hit = &s;
        if (!hit) {
            out[(size_t) i] = out[(size_t) n + (size_t) i] = out[(size_t) 2 * n + (size_t) i] = idx++;
            ++i;
            continue;
        }
        for (int64_t k = g - hit->start; k < (int64_t) hit->gh * hit->gw && i < n; ++k, ++i) {
            out[(size_t) i] = idx;
            out[(size_t) n + (size_t) i] = (int) (k / hit->gw) - (hit->gh - 1) / 2 + idx;
            out[(size_t) 2 * n + (size_t) i] = (int) (k % hit->gw) - (hit->gw - 1) / 2 + idx;
        }
        if (pos0 + i == hit->start + (int64_t) hit->gh * hit->gw) ++idx;
    }
}

// The delta after the first `done` tokens of that piece (a read may stop early).
inline int mrope_delta(const std::vector<MropeSpan>& spans, int64_t pos0, int n, int done, const std::vector<int>& table) {
    if (done < n) return table[(size_t) done] - (int) (pos0 + done);
    const int64_t end = pos0 + n;
    int next = table[(size_t) n - 1] + 1;
    for (const MropeSpan& s : spans)
        if (end > s.start && end < s.start + (int64_t) s.gh * s.gw) next = table[(size_t) n - 1];   // (still inside)
    return next - (int) end;
}

}  // namespace ling
