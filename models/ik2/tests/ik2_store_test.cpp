// models/ik2/tests/ik2_store_test.cpp - save and restore of an Inkling 2 conversation in host memory: values written where
// the engine writes them (visit_states: each visit's K and V rows, rings and conv histories) are found there again after
// the conversation grew, was rolled back to its checkpoint, parked, saved and loaded by a new store. No GPU.
#include "../../../tests/ik2_synth_model.hpp"
#include "ik2/ik2_model.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;
namespace fs = std::filesystem;
using saguaro::conv::Record;
using saguaro::conv::Store;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what.c_str());
}

static constexpr int64_t kCtx = 4096;

// position p's rows of every full visit, the rows of every ring a conversation of `used` positions reads, the histories: written with, or compared to, `seed`'s values
static bool touch(const fam::Geometry& g, int tp, const Record& r, int64_t used, int seed, bool write, bool fixed_only = false) {
    std::string err;
    const auto st = fam::visit_states(g, tp, kCtx, KvView{r.views}, used, err);
    if (st.empty()) return expect(false, err), false;
    const size_t KD = (size_t) (g.c.KV / tp) * g.c.D, row = KD * (size_t) fam::kv_value_bytes();
    const size_t cc[4] = {KD, KD, (size_t) g.c.C, (size_t) g.c.C};
    bool same = true;
    auto piece = [&](void* p, size_t n, size_t key) {
        uint8_t* b = (uint8_t*) p;
        for (size_t i = 0; i < n; ++i) {
            const uint8_t v = (uint8_t) ((key * 1000003u + i * 131u + (size_t) seed * 17u) >> 3);
            if (write) b[i] = v;
            else same = same && b[i] == v;
        }
    };
    for (size_t i = 0; i < st.size(); ++i) {
        const auto& x = st[i];
        const bool slide = g.sliding((int) (i % (size_t) g.c.n_visit));
        if (slide || !fixed_only)
            for (int64_t at = slide ? std::max<int64_t>(0, used - g.c.window) : 0; at < used; ++at) {
                const int64_t p = slide ? at % x.cap : at;
                // (ik2-kvstream-144) the window: the host tier's rows [0, split) ride through hk / hv, the card's
                // through k / v - the visit's pointers are placed at position 0, so below the split they are not
                // behind k / v (the engine's stage_visit reads the two tiers apart too)
                const bool host = x.split > 0 && p < x.split;
                piece((uint8_t*) (host ? x.hk : x.k) + (size_t) p * row, row, i * 100000 + (size_t) p * 2);
                piece((uint8_t*) (host ? x.hv : x.v) + (size_t) p * row, row, i * 100000 + (size_t) p * 2 + 1);
            }
        size_t h = 0;
        for (float* q : {x.h_k, x.h_v}) piece(q, 12 * KD, 777 + i * 10 + h++);
        for (float* q : {x.h_attn, x.h_mlp}) piece(q, 12 * (size_t) g.c.C, 777 + i * 10 + h++);
        // the verify window's records (ik2_host.hpp's VisitState): they follow the conversation through a park or a
        // save (docs/design/IK2-ON-HOST.md unit 2), so they are written and compared like the histories
        for (int ci = 0; ci < 4; ++ci) {
            piece(x.rec_old[ci], fam::kDraftRecOld * cc[ci] * 4, 555000 + i * 1000 + (size_t) ci * 10);
            piece(x.rec_x[ci], fam::kDraftRecX * cc[ci] * 4, 555000 + i * 1000 + (size_t) ci * 10 + 5);
        }
    }
    return same;
}

static void round_trip(const fam::Geometry& g, const ModelSpec& spec, int tp, const std::string& name, int64_t n) {
    const fs::path dir = fs::temp_directory_path() / ("ik2_store_test_" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = kCtx, sc.dir = dir.string();
    sc.identity = saguaro::conv::spec_identity(spec, "pack");
    std::string err;
    // the window's position (the draft_meta part) is written with a mark and looked for again after the park and the
    // save: a chat parked in mid-answer comes back to its window (docs/design/IK2-ON-HOST.md unit 2)
    auto meta = [](const Record& rr) { return (fam::DraftMeta*) rr.views[fam::kPartsPerMember - 1].host.base; };
    const int64_t kMarkBase = 4242, kMarkN = 5;
    {
        auto mem = saguaro::mem::make_host_part_memory();
        Store store(spec, *mem, sc);
        Record* r = store.create(0, err);
        expect(r && store.ensure_cells(*r, 16, err), name + "a conversation of 16 positions " + err);
        if (!r) return;
        touch(g, tp, *r, 16, 1, true);
        r->fed.assign(16, 7);
        const int64_t before = r->views[0].vram.cells;
        expect(store.ensure_cells(*r, n, err) && r->views[0].vram.cells > before, name + "grown " + err);
        expect(touch(g, tp, *r, 16, 1, false), name + "the growth keeps every visit's rows");
        meta(*r)->win_base = kMarkBase, meta(*r)->win_n = kMarkN;
        touch(g, tp, *r, n, 2, true);
        r->fed.assign((size_t) n, 7);
        expect(store.checkpoint(*r, std::vector<int32_t>((size_t) n, 7), err), name + "checkpoint " + err);
        expect(r->ckpt_fixed[1].size() == spec.state[1].fixed_bytes / (uint64_t) spec.state[1].ring * (uint64_t) std::min(n, spec.state[1].ring_live),
               name + "the checkpoint keeps the ring's live rows alone");
        touch(g, tp, *r, n, 3, true, true);
        expect(!touch(g, tp, *r, n, 2, false), name + "the rings and histories were changed");
        expect(store.restore_checkpoint(*r, err) && touch(g, tp, *r, n, 2, false), name + "back at the checkpoint " + err);
        expect(store.park(*r, err), name + "parked " + err);
        expect(store.make_resident(*r, err) && touch(g, tp, *r, n, 2, false), name + "back from host memory " + err);
        // (park frees the views until make_resident: the window's position is looked for once it is back)
        expect(meta(*r)->win_base == kMarkBase && meta(*r)->win_n == kMarkN, name + "the window's position survived the park");
        expect(store.save(*r, err), name + "saved " + err);
    }
    auto mem = saguaro::mem::make_host_part_memory();
    Store again(spec, *mem, sc);
    expect(again.load_dir() == 1, name + "a new store finds the file");
    for (Record* r : again.records()) {
        expect(again.make_resident(*r, err) && r->fed.size() == (size_t) n, name + "loaded " + err);
        expect(touch(g, tp, *r, n, 2, false), name + "every visit's state is the saved one");
        expect(meta(*r)->win_base == kMarkBase && meta(*r)->win_n == kMarkN, name + "the window's position is the saved one");
    }
    fs::remove_all(dir);
}

// (ik2-kvstream-144, docs/design/IK2-ON-HOST.md unit 5) the K/V window through the store: kv_global is Tier::both,
// the store keeps its newest cells on the card and slides its oldest to the pinned host tier (StoreConfig::
// window_cells).  The conversation grows past the window, the slide puts the oldest cells in the host tier, and the
// values written through visit_states - the host tier's rows through the visit's hk / hv, the card's through its k /
// v - are found there again after a park and a restore, a checkpoint and a restore, and a save read back by a new
// store.  This is the test that fails without the change: before ik2-kvstream-144 visit_states refused a split.
static void round_trip_window(const fam::Geometry& g, const ModelSpec& spec, int tp, const std::string& name) {
    const int64_t win = 32, used = 96;
    const fs::path dir = fs::temp_directory_path() / ("ik2_store_win_test_" + std::to_string((long) ::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    saguaro::conv::StoreConfig sc;
    sc.initial_cells = 16, sc.max_cells = kCtx, sc.dir = dir.string(), sc.window_cells = win;
    sc.identity = saguaro::conv::spec_identity(spec, "pack");
    std::string err;
    {
        auto mem = saguaro::mem::make_host_part_memory();
        Store store(spec, *mem, sc);
        Record* r = store.create(0, err);
        expect(r && store.ensure_cells(*r, used, err), name + "a conversation of " + std::to_string(used) + " positions " + err);
        if (!r) return;
        // the slide: the window's cells on the card, the older ones in the host tier
        const PartView& kg = r->views[0];
        expect(kg.split > 0 && kg.split + kg.vram.cells >= used,
               name + "the window slid: " + std::to_string(kg.split) + " in the host tier, " +
                   std::to_string(kg.vram.cells) + " on the card");
        r->fed.assign(used, 7);
        touch(g, tp, *r, used, 2, true);
        expect(store.checkpoint(*r, std::vector<int32_t>(used, 7), err), name + "checkpoint " + err);
        touch(g, tp, *r, used, 3, true, true);
        expect(!touch(g, tp, *r, used, 2, false), name + "the rings and histories were changed");
        expect(store.restore_checkpoint(*r, err) && touch(g, tp, *r, used, 2, false), name + "back at the checkpoint " + err);
        expect(store.park(*r, err), name + "parked " + err);
        expect(store.make_resident(*r, err), name + "back from host memory " + err);
        expect(touch(g, tp, *r, used, 2, false), name + "every visit's state survived the park");
        expect(store.save(*r, err), name + "saved " + err);
    }
    auto mem = saguaro::mem::make_host_part_memory();
    Store again(spec, *mem, sc);
    expect(again.load_dir() == 1, name + "a new store finds the file");
    for (Record* r : again.records()) {
        expect(again.make_resident(*r, err) && r->fed.size() == (size_t) used, name + "loaded " + err);
        expect(touch(g, tp, *r, used, 2, false), name + "every visit's state is the saved one");
    }
    fs::remove_all(dir);
}

int main() {
    ::unsetenv("SAGUARO_IK2_KV");
    std::string err;
    const std::string path = (fs::temp_directory_path() / ("ik2_store_test_" + std::to_string((long) ::getpid()) + ".gguf")).string();
    ik2_synth::write_model(path, err);
    fam::Geometry g;
    const bool ok = err.empty() && fam::read_geometry(path, g, err);
    expect(ok, "the synthetic model " + err);
    if (ok) {
        ModelConfig cfg;
        cfg.pack = path, cfg.max_context = kCtx, cfg.devices = {0};
        const int64_t ring = fam::ring_rows(g, kCtx);
        expect(ring < 3000 && ring > 100, "3000 positions pass the ring's end");
        for (int64_t n : {(int64_t) 100, ring + 5, (int64_t) 3000}) round_trip(g, fam::describe(g, cfg), 1, "f16, " + std::to_string(n) + ": ", n);
        ::setenv("SAGUARO_IK2_KV", "fp8", 1);
        round_trip(g, fam::describe(g, cfg), 1, "fp8: ", 3000);
        ::unsetenv("SAGUARO_IK2_KV");
        // (ik2-kvstream-144: the K/V window through the store - the test that fails without the change)
        ModelConfig wc = cfg;
        wc.kv_window = 32;
        round_trip_window(g, fam::describe(g, wc), 1, "window f16: ");
        ::setenv("SAGUARO_IK2_KV", "fp8", 1);
        round_trip_window(g, fam::describe(g, wc), 1, "window fp8: ");
        ::unsetenv("SAGUARO_IK2_KV");
    }
    fs::remove(path);
    std::printf("ik2_store_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
