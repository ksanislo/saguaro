// open_windows.hpp - the batch windows that wait for their verdict (Window::run_rows ... commit_rows).
//
// What a window's commit reads - the recurrences' inputs of its rows, the PLE norms - stands in buffers that every window
// writes (the "live" ones).  A window that starts while another still waits copies those rows to an area of their own first,
// and the commit, then the fold behind it, read them there.  A window that is committed before the next one starts copies
// nothing: the usual case.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace strata::metal_engine {

constexpr int kLiveRows = -1;   // (the area of rows no other window has pushed aside)

// Group: a slot's consecutive rows in a window, with `s` the slot.
template <class Group> class OpenWindows {
public:
    struct Win {
        std::vector<Group> groups;   // empty: nothing waits (committed, or its chats are gone)
        std::vector<int32_t> tokens;
        int area = kLiveRows;
    };
    // Before a window writes the live rows, and after every committed fold has run (they read the areas too).
    // `copy(area, rows)`: the live rows to it; an area past the ones there were is new.
    template <class Copy> void put_aside(const Copy& copy) {
        for (auto& [key, w] : wins_) {
            if (w.groups.empty() || w.area != kLiveRows) continue;
            int a = 0;
            while (std::any_of(wins_.begin(), wins_.end(), [&](const auto& x) { return !x.second.groups.empty() && x.second.area == a; })) ++a;
            copy(a, (int) w.tokens.size());
            w.area = a;
        }
    }
    void ran(int key, std::vector<Group> groups, const int32_t* tokens, int rows) {
        for (const Group& g : groups) drop(g.s);   // (a window of the slot that never had its verdict: none of its rows stays)
        wins_[key] = Win{std::move(groups), std::vector<int32_t>(tokens, tokens + rows), kLiveRows};
    }
    Win* waiting(int key) {
        const auto it = wins_.find(key);
        return it == wins_.end() || it->second.groups.empty() ? nullptr : &it->second;
    }
    template <class Slot> bool holds(const Slot* s) const {
        for (const auto& [key, w] : wins_)
            for (const Group& g : w.groups)
                if (g.s == s) return true;
        return false;
    }
    // The slot's rows wait for nothing any more; its window's other chats go on.
    template <class Slot> void drop(const Slot* s) {
        for (auto& [key, w] : wins_) std::erase_if(w.groups, [&](const Group& g) { return g.s == s; });
    }

private:
    std::map<int, Win> wins_;   // by the host's number of the window (hbase)
};

// `rows` rows of every layer, a layer's rows `per_layer` rows apart in both.
inline void copy_layer_rows(void* to, const void* from, size_t layers, size_t per_layer, size_t rows, size_t row_bytes) {
    for (size_t l = 0; l < layers; ++l)
        std::memcpy((uint8_t*) to + l * per_layer * row_bytes, (const uint8_t*) from + l * per_layer * row_bytes, rows * row_bytes);
}

}  // namespace strata::metal_engine
