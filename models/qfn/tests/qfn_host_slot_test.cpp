// models/qfn/tests/qfn_host_slot_test.cpp - Metal's window on the model host's memory (engines/qfn/metal/src/engine/
// host_slot.hpp), without a GPU: a toy window writes what the kernels write where they write it (the recurrence in place, the
// next conv history beside the committed one, a window's raw keys behind the tail's ring, a completed block's pooled key
// from the ring), over the parts of a real conv::Store.  Whatever happens between two windows - a settle, another seat, a
// park, a restore point put back - every value must be the one a plain run over the same tokens has.
#include "../../../engines/qfn/metal/src/engine/host_slot.hpp"

#include "qfn/qfn_spec.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro_qfn/core/geometry.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace me = strata::metal_engine;
using namespace saguaro::model::qfn;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok && ++failures < 20) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr int kRows = 8, kDim = me::kTailDim, kFew = 3;   // kFew: values looked at in a recurrence and a history
enum Part { kGdn = 3, kTail = 5, kPooled = 2 };

struct Layers {
    int gdn = 0, qsa = 0;
    me::HostSlotSizes z;
};
static float raw_key(int32_t token, int64_t cell, int layer, int d) { return (float) ((token * 31 + cell * 7 + layer * 3 + d) % 1009); }

// What a plain run holds after `fed`.
struct Plain {
    std::vector<float> gst, hist, pooled;
    Plain(const Layers& L, const std::vector<int32_t>& fed)
        : gst((size_t) L.gdn, 0), hist((size_t) L.gdn * kFew, 0), pooled(fed.size() / 4 * (size_t) L.qsa, 0) {
        for (int l = 0; l < L.gdn; ++l)
            for (const int32_t t : fed) step(gst[(size_t) l], &hist[(size_t) l * kFew], &hist[(size_t) l * kFew], t, l);
        for (int j = 0; j < L.qsa; ++j)
            for (size_t b = 0; b < fed.size() / 4; ++b)
                for (size_t c = 4 * b; c < 4 * b + 4; ++c) pooled[(size_t) j * (fed.size() / 4) + b] += raw_key(fed[c], (int64_t) c, j, 5);
    }
    static void step(float& g, const float* in, float* out, int32_t t, int l) {
        g = (float) (((int64_t) g * 5 + (int64_t) in[0] * 3 + t + l) % 4093);
        const float a = in[1], b = in[2];
        out[0] = a, out[1] = b, out[2] = (float) (t % 997);
    }
};

// A slot of the window: its own copies, and views on a record's parts.
struct Slot {
    const Layers& L;
    std::vector<std::vector<uint8_t>> hist[2];
    std::vector<std::vector<float>> tail, dead;
    int hp = 0;
    uint8_t *gdn = nullptr, *tails = nullptr, *pooled = nullptr;
    int64_t stride = 0;
    explicit Slot(const Layers& l) : L(l) {
        for (auto& h : hist) h.assign((size_t) L.gdn, std::vector<uint8_t>(L.z.hist, 0xAB));
        tail.assign((size_t) L.qsa, std::vector<float>(me::tail_bytes(kRows) / 4, -7.0f));
        dead.assign((size_t) L.qsa, std::vector<float>(kDim, -7.0f));
    }
    uint8_t* tail_at(int j) const { return tails + (size_t) j * 4 * me::HostSlotSizes::kTailRow; }   // (qfn_state.cpp: idx_tail)
    uint8_t* dead_at(int j) const { return tail_at(j) + me::HostSlotSizes::kTailKept; }              // (idx_dead)
    void point(saguaro::conv::Record& r) {
        gdn = (uint8_t*) r.views[kGdn].vram.base, tails = (uint8_t*) r.views[kTail].vram.base;
        pooled = (uint8_t*) r.views[kPooled].vram.base, stride = r.views[kPooled].vram.stride();
    }
    void adopt(saguaro::conv::Record& r) {
        point(r);
        hp = 0;
        for (int i = 0; i < L.gdn; ++i) me::host_slot_load_hist(L.z, gdn, (size_t) i, hist[0][(size_t) i].data());
        for (int j = 0; j < L.qsa; ++j) me::host_slot_load_tail(tail_at(j), dead_at(j), tail[(size_t) j].data(), dead[(size_t) j].data());
    }
    void settle() {
        for (int i = 0; i < L.gdn; ++i) me::host_slot_store_hist(L.z, gdn, (size_t) i, hist[hp][(size_t) i].data());
        for (int j = 0; j < L.qsa; ++j) me::host_slot_store_tail(tail_at(j), dead_at(j), tail[(size_t) j].data(), dead[(size_t) j].data());
    }
    float* pool(int j, int64_t b) const { return (float*) (pooled + ((size_t) j * (size_t) stride / 4 + (size_t) b) * me::HostSlotSizes::kTailRow); }
    // `n` rows, `keep` of them accepted
    void window(const std::vector<int32_t>& t, int64_t pos, int keep) {
        const int n = (int) t.size();
        for (int j = 0; j < L.qsa; ++j) {
            float* const ring = tail[(size_t) j].data();
            for (int r = 0; r < n; ++r) {
                float* const row = n > 1 ? ring + (me::kTailCells + r) * kDim : ring + (pos % 4) * kDim;
                for (int d = 0; d < kDim; ++d) row[d] = raw_key(t[(size_t) r], pos + r, j, d);
                if ((pos + r) % 4 != 3) continue;
                float sum = 0;   // (the block's cells: this window's own rows, the ring's before them)
                for (int64_t c = pos + r - 3; c <= pos + r; ++c)
                    sum += c >= pos && n > 1 ? ring[(me::kTailCells + (c - pos)) * kDim + 5] : ring[(c % 4) * kDim + 5];
                *pool(j, (pos + r) / 4) = sum;
            }
            if (n > 1) me::tail_commit(ring, pos, keep);
        }
        for (int i = 0; i < L.gdn; ++i) {
            const float* in = (const float*) hist[hp][(size_t) i].data();
            float h[kFew] = {in[0], in[1], in[2]};
            for (int r = 0; r < keep; ++r) Plain::step(*(float*) (gdn + L.z.gst_at((size_t) i)), h, h, t[(size_t) r], i);
            std::memcpy(hist[1 - hp][(size_t) i].data(), h, sizeof h);
        }
        hp = 1 - hp;
    }
    void compare(const std::vector<int32_t>& fed, const std::string& what) const {
        const Plain p(L, fed);
        bool g = true, h = true, k = true;
        for (int i = 0; i < L.gdn; ++i) {
            g = g && *(const float*) (gdn + L.z.gst_at((size_t) i)) == p.gst[(size_t) i];
            h = h && std::memcmp(hist[hp][(size_t) i].data(), &p.hist[(size_t) i * kFew], sizeof(float) * kFew) == 0;
        }
        const size_t nb = fed.size() / 4;
        for (int j = 0; j < L.qsa; ++j)
            for (size_t b = 0; b < nb; ++b) k = k && *pool(j, (int64_t) b) == p.pooled[(size_t) j * nb + b];
        check(g, what + ": the recurrence"), check(h, what + ": the conv history"), check(k, what + ": the pooled keys");
    }
};

int main() {
    Geometry geo;
    geo.g = strata::core::qwen4_35b_a3b();
    geo.architecture = "qwen4exp", geo.name = "toy";
    const sm::ModelSpec spec = describe(geo, {}, false);
    const auto& g = geo.g;
    Layers L;
    L.qsa = (int) g.n_qsa_layers(), L.gdn = (int) (g.n_layers - g.n_qsa_layers());
    L.z.gst = 4 * (size_t) (g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size);
    L.z.hist = 4 * (size_t) (g.ssm_conv_channels * (g.ssm_d_conv - 1));

    // ---- the parts are as long as the slot takes them for
    check(spec.state[kGdn].name == "gdn" && spec.state[kTail].name == "indexer_tail" && spec.state[kPooled].name == "pooled", "the parts' order");
    check(L.z.gst_at((size_t) L.gdn) == spec.state[kGdn].fixed_bytes, "the recurrences and histories fill their part");
    check((size_t) L.qsa * 4 * me::HostSlotSizes::kTailRow == spec.state[kTail].fixed_bytes, "the tails and dead keys fill theirs");
    check(g.idx_block == me::kTailCells && g.idx_key_dim == me::kTailDim, "the indexer's block and key");
    check(L.z.gst == me::gst_bytes((int) g.ssm_v_heads) && L.z.hist == me::hist_bytes((int) g.ssm_conv_channels), "the window's own sizes are the parts'");
    {   // a model of another shape is refused at the load, whichever figure differs
        const int H = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        check(me::state_shape_fits(g, H, C) && !me::state_shape_fits(g, H + 16, C) && !me::state_shape_fits(g, H, C + 2048), "this shape fits, by heads and channels");
        auto a = g, b = g, c = g, d = g;
        a.ssm_state_size *= 2, b.ssm_d_conv += 1, c.idx_block *= 2, d.idx_key_dim *= 2;
        for (const auto& x : {a, b, c, d}) check(!me::state_shape_fits(x, H, C), "another state, history, block or key does not");
    }
    check((size_t) L.qsa * me::HostSlotSizes::kTailRow / 4 == spec.state[kPooled].bytes_per_cell, "a pooled row a block");

    // ---- a save names the values' order, and only where a build has its own
    sm::ModelSpec mac = spec;
    mac.state_order = "cell-head-dim";
    const std::string usual = saguaro::conv::spec_identity(spec, "none"), other = saguaro::conv::spec_identity(mac, "none");
    check(usual.find("order:") == std::string::npos && other == usual + "|order:cell-head-dim", "the order in the saves' identity");

    // ---- windows, with everything that can happen between two of them
    auto mem = saguaro::mem::make_host_part_memory();
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = 4096, sc.resident = 3;
    saguaro::conv::Store store(spec, *mem, sc);
    std::mt19937 rng(7);
    struct Chat {
        saguaro::conv::Record* r = nullptr;
        std::vector<int32_t> point;   // (its restore point's tokens)
        int seat = -1;
    };
    std::vector<Chat> chats(3);
    std::vector<std::unique_ptr<Slot>> seats;
    std::vector<int> holds(2, -1);
    for (int i = 0; i < 2; ++i) seats.push_back(std::make_unique<Slot>(L));
    std::string err;
    for (Chat& c : chats) {
        c.r = store.create(0, err);
        if (c.r == nullptr) return std::fprintf(stderr, "FAIL: create: %s\n", err.c_str()), 1;
    }
    const auto leave = [&](Chat& c) {   // (settle, then the seat forgets it)
        if (c.seat < 0) return;
        seats[(size_t) c.seat]->settle();
        holds[(size_t) c.seat] = -1, c.seat = -1;
    };
    int parks = 0, backs = 0, moves = 0, cuts = 0;
    for (int n = 0; n < 1500; ++n) {
        const int who = (int) (rng() % chats.size());
        Chat& c = chats[(size_t) who];
        std::vector<int32_t>& fed = c.r->fed;
        const std::string what = "step " + std::to_string(n);
        switch (rng() % 12) {
            case 0:   // parked and back, elsewhere in memory
                if (fed.empty()) break;
                leave(c);
                check(store.park(*c.r, err), what + ": park " + err);
                check(store.make_resident(*c.r, err), what + ": back " + err);
                ++parks;
                break;
            case 1:   // a restore point
                if (fed.empty()) break;
                if (c.seat >= 0) seats[(size_t) c.seat]->settle();
                check(store.checkpoint(*c.r, fed, err), what + ": point " + err);
                c.point = fed;
                break;
            case 2:   // ... put back: what the slot holds beside the parts is another state's now
                if (c.point.empty() || c.point.size() > fed.size()) break;
                check(store.restore_checkpoint(*c.r, err), what + ": put back " + err);
                check(fed == c.point, what + ": the tokens of the point");
                if (c.seat >= 0) seats[(size_t) c.seat]->adopt(*c.r);
                ++backs;
                break;
            case 3: leave(c); break;
            default: break;
        }
        const bool fresh = c.seat < 0;
        if (fresh) {
            const int s = holds[0] < 0 ? 0 : holds[1] < 0 ? 1 : (int) (rng() % 2);
            if (holds[(size_t) s] >= 0) leave(chats[(size_t) holds[(size_t) s]]);
            c.seat = s, holds[(size_t) s] = who;
        }
        Slot& s = *seats[(size_t) c.seat];
        const int64_t pos = (int64_t) fed.size();
        const int rows = 1 + (int) (rng() % kRows), keep = 1 + (int) (rng() % (unsigned) rows);
        const int64_t before = c.r->cells;
        if (!fresh) s.settle();   // (Store::before_move)
        if (!store.ensure_cells(*c.r, pos + rows + 1, err)) return std::fprintf(stderr, "FAIL: cells: %s\n", err.c_str()), 1;
        moves += c.r->cells != before;
        if (pos == 0) {
            std::memset(c.r->views[kGdn].vram.base, 0, spec.state[kGdn].fixed_bytes);
            std::memset(c.r->views[kTail].vram.base, 0, spec.state[kTail].fixed_bytes);
        }
        if (fresh || c.r->cells != before || rng() % 4 == 0) s.adopt(*c.r);
        std::vector<int32_t> t((size_t) rows);
        for (int32_t& x : t) x = (int32_t) (rng() % 50000);
        s.window(t, pos, keep);
        cuts += keep < rows;
        fed.insert(fed.end(), t.begin(), t.begin() + keep);
        s.compare(fed, what);
    }
    check(parks > 20 && backs > 20 && moves > 5 && cuts > 200, "every case came up");
    std::printf("qfn_host_slot_test: %d parks, %d points put back, %d growths, %d windows cut: %s\n", parks, backs, moves, cuts,
                failures ? "FAILED" : "OK");
    return failures != 0;
}
