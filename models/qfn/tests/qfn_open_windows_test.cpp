// models/qfn/tests/qfn_open_windows_test.cpp - Metal's batch windows that wait for their verdict beside each other
// (engines/qfn/metal/src/engine/open_windows.hpp), without a GPU: a toy window writes its rows into the shared buffer as the
// kernels do, a commit's fold runs at the start of a later window as Window::flush_fold does.  Whatever the order of the
// windows and their verdicts, every slot's state must be the one its kept tokens alone give.
#include "../../../engines/qfn/metal/src/engine/open_windows.hpp"

#include <cstdio>
#include <random>
#include <string>

namespace me = strata::metal_engine;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok && ++failures < 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr int kMax = 8, kLayers = 3, kWide = 5;

struct Slot {
    std::vector<int64_t> state = std::vector<int64_t>(kLayers, 1), plain = state;
    int64_t norms = 0, plain_norms = 0;
    int pend = 0, row0 = 0, area = me::kLiveRows;
};
struct Group { Slot* s; int row0, n; };

struct Toy {
    using Rows = std::vector<float>;   // [layer][kMax][kWide]
    std::vector<Slot> slots = std::vector<Slot>(6);
    me::OpenWindows<Group> open;
    Rows live = Rows((size_t) kLayers * kMax * kWide, -1);
    std::vector<Rows> aside;
    int copies = 0;
    static float value(int32_t token, int layer, int d) { return (float) ((token * 13 + layer * 101 + d) % 7919); }
    static void step(int64_t& state, float v) { state = (state * 31 + (int64_t) v) % 1000003; }
    const Rows& rows(int area) const { return area == me::kLiveRows ? live : aside[(size_t) area]; }
    void flush() {
        for (Slot& s : slots) {
            for (int l = 0; l < kLayers; ++l)
                for (int r = 0; r < s.pend; ++r) step(s.state[(size_t) l], rows(s.area)[(size_t) ((l * kMax + s.row0 + r) * kWide + 2)]);
            s.pend = 0;
        }
    }
    void run(int key, const std::vector<Group>& gs, const std::vector<int32_t>& tokens) {
        flush();
        open.put_aside([&](int a, int n) {
            if ((size_t) a >= aside.size()) aside.emplace_back(live.size(), -2.0f);
            me::copy_layer_rows(aside[(size_t) a].data(), live.data(), kLayers, kMax, (size_t) n, kWide * sizeof(float));
            ++copies;
        });
        for (float& x : live) x = -3;
        for (int l = 0; l < kLayers; ++l)
            for (size_t r = 0; r < tokens.size(); ++r)
                for (int d = 0; d < kWide; ++d) live[((size_t) l * kMax + r) * kWide + (size_t) d] = value(tokens[r], l, d);
        open.ran(key, gs, tokens.data(), (int) tokens.size());
    }
    void commit(int key, const std::vector<int>& keep) {   // [group]
        auto* const w = open.waiting(key);
        if (w == nullptr) return;
        for (const Group& g : w->groups) {
            const int n = keep[(size_t) (g.s - slots.data())];
            for (int r = 0; r < n; ++r) {
                g.s->norms += (int64_t) rows(w->area)[(size_t) ((g.row0 + r) * kWide + 1)];
                const int32_t t = w->tokens[(size_t) (g.row0 + r)];
                g.s->plain_norms += (int64_t) value(t, 0, 1);
                for (int l = 0; l < kLayers; ++l) step(g.s->plain[(size_t) l], value(t, l, 2));
            }
            g.s->pend = n, g.s->row0 = g.row0, g.s->area = w->area;
        }
        w->groups.clear();
    }
    void compare(const std::string& what) {
        flush();
        for (const Slot& s : slots) check(s.state == s.plain && s.norms == s.plain_norms, what + ": a slot's state");
    }
};

int main() {
    std::mt19937 rng(11);
    {   // one window at a time: no copy at all
        Toy t;
        for (int n = 0; n < 50; ++n) {
            t.run(0, {{&t.slots[0], 0, 3}, {&t.slots[1], 3, 2}}, {n, n + 1, n + 2, n + 3, n + 4});
            t.commit(0, {2, 1, 0, 0, 0, 0});
        }
        t.compare("one at a time");
        check(t.copies == 0 && t.aside.empty(), "a window committed before the next copies nothing");
    }
    {   // three windows of two chats, verdicts in any order, some twice, a chat gone in between, other windows after a verdict
        Toy t;
        int gone = 0, twice = 0;
        for (int n = 0; n < 3000; ++n) {
            const std::string what = "round " + std::to_string(n);
            std::vector<int> order{0, 1, 2, 3, 4, 5}, keys{0, 8, 16}, keep(6);
            std::shuffle(order.begin(), order.end(), rng);
            const int windows = 1 + (int) (rng() % 3);
            keys.resize((size_t) windows);
            for (int w = 0; w < windows; ++w) {
                const int a = 1 + (int) (rng() % 4), b = 1 + (int) (rng() % 4);
                Slot &x = t.slots[(size_t) order[(size_t) w * 2]], &y = t.slots[(size_t) order[(size_t) w * 2 + 1]];
                keep[(size_t) order[(size_t) w * 2]] = 1 + (int) (rng() % (unsigned) a);
                keep[(size_t) order[(size_t) w * 2 + 1]] = 1 + (int) (rng() % (unsigned) b);
                std::vector<int32_t> tok((size_t) (a + b));
                for (int32_t& v : tok) v = (int32_t) (rng() % 100000);
                t.run(keys[(size_t) w], {{&x, 0, a}, {&y, a, b}}, tok);
                if (w > 0 && rng() % 4 == 0) t.commit(keys[0], keep);   // (a verdict between two windows: its fold is still to run)
            }
            if (rng() % 8 == 0) {
                Slot& s = t.slots[(size_t) (rng() % 6)];
                const bool held = t.open.holds(&s);
                t.open.drop(&s), gone += held;
                check(!t.open.holds(&s), what + ": a chat that is gone waits for nothing");
            }
            std::shuffle(keys.begin(), keys.end(), rng);
            for (const int k : keys) t.commit(k, keep);
            if (rng() % 4 == 0) t.commit(keys[0], keep), ++twice;
            for (const Slot& s : t.slots) check(!t.open.holds(&s), what + ": every verdict is in");
            if (rng() % 3 == 0) t.compare(what);
        }
        t.compare("the end");
        check(t.aside.size() <= 3, "areas are used again: " + std::to_string(t.aside.size()));
        check(t.copies > 1000 && gone > 50 && twice > 300, "every case came up");
        std::printf("qfn_open_windows_test: %d windows put aside in %zu areas, %d chats gone, %d verdicts twice: %s\n", t.copies,
                    t.aside.size(), gone, twice, failures ? "FAILED" : "OK");
    }
    return failures != 0;
}
