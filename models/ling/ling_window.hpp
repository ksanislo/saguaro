// models/ling/ling_window.hpp - a decode window's bookkeeping, no device (ling-draft-144 step 2).  The engine's
// step_window() runs the tokens of a step of more than one a row and commit_window() puts the accepted prefix back;
// between the two the host picks, so the family must remember what a step ran.  This header is that memory and the
// three rules around it, where a card is not needed to read them:
//
//   * a row keeps 1 .. its width cells (the host's pick; a row it dropped keeps none);
//   * a partly accepted window leaves the recurrence past what was kept, so the KDA states roll back to the last
//     kept token before the window's rows are committed - src/ling/ling_model.cu's commit_window does exactly that
//     (kda_conv_rollback when n_accept < W, then kda_commit_window); a window every draft of which held needs none;
//   * the drafter's catch-up over its ring of hidden rows starts at the least of the position its K/V stands at and
//     the ring's reach back from the anchor (src/ling/ling_model.cu's mtp_draft).
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace saguaro::model::ling {

// One row of a window step: where it stood and what the host kept of it.
struct WindowRow {
    int64_t pos = 0;
    int width = 1;
    int cells = 1;   // 1 .. width
};

// The cells a row keeps after the host's pick: 1 .. its width (0: the host dropped the row).
inline int cells_kept(int width, int cells) { return cells < 1 ? 0 : std::min(cells, width); }

// A partly accepted window rolls the KDA states back before its rows are committed (see the header's note).
inline bool kda_rolls_back(const WindowRow& r) { return r.cells > 0 && r.cells < r.width; }

// Where the drafter's catch-up over its ring of hidden rows starts: the later of the position its K/V stands at
// (`done`) and the ring's reach back from the anchor (`pos`), never before 0 - the rows from there to the anchor's
// are the ones it recomputes before it proposes (src/ling/ling_model.cu's mtp_draft).
inline int64_t ring_catch_up(int64_t done, int64_t pos, int64_t ring) {
    return std::max<int64_t>(0, std::max(done, pos - ring + 1));
}

// The loop's record of the window steps it ran, one a lane: what keep() commits, and the tokens the engine's
// commit_window() needs.  A step of width 1 is remembered as such and commits nothing.  Every row of a step keeps
// its own position (the host's rows are at different places).
class WindowLog {
public:
    explicit WindowLog(int lanes) : lanes_((size_t) std::max(1, lanes)) {}

    // A step began: `width` its width, `pos` each row's first cell, `tokens` [rows x width] row major.
    void began(int lane, int width, std::span<const int64_t> pos, const int32_t* tokens) {
        Lane& l = at(lane);
        l.width = std::max(1, width);
        l.rows.clear();
        for (const int64_t p : pos) {
            WindowRow r;
            r.pos = p;
            r.width = l.width;
            l.rows.push_back(r);
        }
        l.tokens.assign(tokens, tokens + l.rows.size() * (size_t) l.width);
    }

    // The host has chosen: `cells` each row keeps, in the step's order.  The rows to commit, in that order.
    std::vector<WindowRow> keep(int lane, const int* cells, int n) const {
        const Lane& l = lanes_[(size_t) clamp(lane)];
        std::vector<WindowRow> out;
        if (l.width <= 1) return out;
        for (size_t r = 0; r < std::min<size_t>((size_t) std::max(0, n), l.rows.size()); ++r) {
            WindowRow w = l.rows[r];
            w.cells = cells_kept(l.width, cells[r]);
            out.push_back(w);
        }
        return out;
    }

    // The tokens a lane's last step ran (what commit_window() writes back into the drafter's history).
    const std::vector<int32_t>& tokens(int lane) const { return lanes_[(size_t) clamp(lane)].tokens; }

    bool any() const {
        for (const Lane& l : lanes_)
            if (l.width > 1) return true;
        return false;
    }

private:
    struct Lane {
        int width = 1;
        std::vector<WindowRow> rows;
        std::vector<int32_t> tokens;
    };
    int clamp(int lane) const { return std::clamp(lane, 0, (int) lanes_.size() - 1); }
    Lane& at(int lane) { return lanes_[(size_t) clamp(lane)]; }
    std::vector<Lane> lanes_;
};

}  // namespace saguaro::model::ling
