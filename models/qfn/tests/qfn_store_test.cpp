// models/qfn/tests/qfn_store_test.cpp - the QFN family's declared state (qfn_spec.hpp) through runtime/conv's Store:
//
//   create -> ensure_cells -> feed -> write every part -> checkpoint -> (modify) -> restore_checkpoint
//          -> park -> make_resident -> save -> (a NEW store, a restart) load_dir -> make_resident
//          -> every part byte-identical (G4), on a seat whose regions move and on one where they grow in place
//             (StatePart::in_place), with the K/V on the card and streamed from pinned RAM;
//   in place: no address changes when a chat grows, parks and comes back, and the next chat meets the same ones.
//
// CPU only, host seat (mem::make_host_part_memory): the store's mechanism is seat-independent, and the host seat
// is the CPU build's (part_memory.hpp).  No device, no engine, no pack file - the synthetic Qwen4-35B-A3B
// geometry (the qfn_spec_test pattern for a pure declaration).
//
// Build (standalone, the house pattern for a pure-declaration unit + the store's two self-contained seats):
//   g++ -std=c++20 -O2 -I models -I include -I engines/qfn/include -I runtime/mem -I runtime/mem/include
//       -I runtime/exec/include -I runtime/sample/include -I runtime/conv/include
//       models/qfn/tests/qfn_store_test.cpp runtime/conv/src/store.cpp
//       runtime/mem/src/part_memory_host.cpp -o qfn_store_test
// (registered as a ctest target too - models/qfn/CMakeLists.txt's MAYA_BUILD_TESTS block, qfn_store_test.)
#include "qfn/qfn_spec.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/model/model.hpp"

#include "saguaro_qfn/core/conversation_file.hpp"    // qfn-saves-145: the identity hash's inline bodies (the session digest's wire cut)
#include "saguaro_qfn/core/conversation_memory.hpp"  // qfn-saves-145: the header-only RAM sampler (the test seats' wire cut)
#include "saguaro_qfn/core/geometry.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace fs = std::filesystem;
using saguaro::model::qfn::describe;
using saguaro::model::qfn::Geometry;
using saguaro::model::qfn::kFamily;

static int failures = 0;
static std::string g_err;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s%s\n", what, g_err.empty() ? "" : (" - " + g_err).c_str());
        ++failures;
    }
}
static void check_eq(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s (got %llu, want %llu)\n", what, (unsigned long long) got,
                     (unsigned long long) want);
        ++failures;
    }
}

// The family's spec at the synthetic Qwen4-35B-A3B geometry (no pack file: the engine's own compiled shape).
static sm::ModelSpec qfn_spec(bool streamed = false) {
    Geometry geo;
    geo.g = strata::core::qwen4_35b_a3b();
    geo.architecture = "qwen4exp";
    geo.name = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf";
    return describe(geo, {}, streamed);
}

static bool per_cell(const sm::StatePart& p) { return p.bytes_per_cell > 0; }

// The store's run layout (store.cpp's runs/run_bytes, model.hpp's PartView rule): a per-cell region is
// `blocks` position-major runs, position p's run b bytes at (b x region's cells + p) x bytes_per_cell / blocks - so
// a region that grew between write and read re-strides the runs, and the live prefix must be read run by run.
static int64_t runs_of(const sm::StatePart& p) { return std::max<int64_t>(1, p.blocks); }
static size_t run_bytes_of(const sm::StatePart& p) { return (size_t) (p.bytes_per_cell / (uint64_t) runs_of(p)); }

// A deterministic pattern over `n` bytes, distinct per part (so a swapped part fails) and per offset.
static void fill_pattern(uint8_t* p, size_t n, int part) {
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)((i * 131u + (uint32_t) part * 13u + 1u) & 0xFFu);
}

// The part's live bytes the way the store lays them out: a per-cell part's cells [0, used) of every run
// concatenated (run b at b x used x run_bytes), a fixed part's fixed_bytes - read from the region the store put it
// in (the vram region for QFN's vram/both parts).  Layout-independent of how big the region grew (the reader takes
// the region's current stride), so it matches across a park/restore or a save/load that re-strides the runs.
static std::vector<uint8_t> live_bytes(const sm::StatePart& p, const sm::PartView& v, int64_t used) {
    const sm::PartRegion& reg = p.tiers == sm::Tier::host ? v.host : v.vram;
    std::vector<uint8_t> out;
    if (!per_cell(p)) {
        out.resize(p.fixed_bytes);
        if (p.fixed_bytes && reg.base) std::memcpy(out.data(), reg.base, p.fixed_bytes);
        return out;
    }
    const size_t rb = run_bytes_of(p);
    out.resize((size_t) used * p.bytes_per_cell);
    if (reg.base)
        for (int64_t b = 0; b < runs_of(p); ++b)
            std::memcpy(out.data() + (size_t) b * used * rb, (const char*) reg.base + (size_t) (b * reg.stride()) * rb,
                        (size_t) used * rb);
    return out;
}

// Write a pattern over the part's live bytes - a per-cell part's cells [0, used) of every run, a fixed part's
// fixed_bytes - in the store's layout (so every run's live cells carry data, not just the region's first bytes).
static void write_pattern(const sm::StatePart& p, sm::PartView& v, int64_t used, int part) {
    sm::PartRegion& reg = p.tiers == sm::Tier::host ? v.host : v.vram;
    if (!reg.base) return;
    if (!per_cell(p)) {
        if (p.fixed_bytes) fill_pattern((uint8_t*) reg.base, p.fixed_bytes, part);
        return;
    }
    const size_t rb = run_bytes_of(p);
    for (int64_t b = 0; b < runs_of(p); ++b)
        fill_pattern((uint8_t*) reg.base + (size_t) (b * reg.stride()) * rb, (size_t) used * rb, part);
}

// ---- qfn-kv-145: the window cases' position pattern ----------------------------------------------
// The bytes of one cell of one run: a pure function of the part, the ABSOLUTE position and the byte's index in
// the cell - so a cell's bytes are its own wherever the store puts them (the host tier, the VRAM window, a region
// re-strided by a growth), and a case can check every position after a slide, a window move or a reallocation.
static uint8_t cell_byte(int part, int64_t cell, size_t i) {
    uint64_t h = (uint64_t) part * 0x9E3779B97F4A7C15ull ^ ((uint64_t) cell + 1u) * 0xC2B2AE3D27D4EB4Full;
    h = (h + i + 1u) * 0x165667B19E3779F9ull;
    return (uint8_t) ((h >> 33) ^ h);
}

// The region holding absolute position `c` (the window rule, model.hpp's PartView: [0, split) in the host
// region, [split, ...) in the VRAM one; a host-only part's all in its host region).
static const sm::PartRegion* region_of(const sm::StatePart& p, const sm::PartView& v, int64_t c) {
    return (p.tiers == sm::Tier::host || c < v.split) ? &v.host : &v.vram;
}

// Write the position pattern over a per-cell part's positions [from, to): every run's cell at its position
// (the region's own stride), so the bytes survive a growth that re-strides the runs or a slide that moves the
// window.  Fixed parts carry no cells; the caller leaves them to write_pattern/live_bytes.
static void write_positions(const sm::StatePart& p, sm::PartView& v, int64_t from, int64_t to, int part) {
    if (!per_cell(p)) return;
    const size_t rb = run_bytes_of(p);
    for (int64_t b = 0; b < runs_of(p); ++b)
        for (int64_t c = from; c < to; ++c) {
            const sm::PartRegion& reg = *region_of(p, v, c);
            const int64_t at = (p.tiers != sm::Tier::host && c >= v.split) ? c - v.split : c;
            if (reg.base == nullptr || at >= reg.cells) continue;
            uint8_t* q = (uint8_t*) reg.base + ((size_t) b * (size_t) reg.stride() + (size_t) at) * rb;
            for (size_t i = 0; i < rb; ++i) q[i] = cell_byte(part, c, i);
        }
}

// The same, compared: false when any of the positions [from, to) of any run differs from the pattern (or has
// no memory where the layout rule puts it).
static bool positions_match(const sm::StatePart& p, const sm::PartView& v, int64_t from, int64_t to, int part) {
    if (!per_cell(p)) return true;
    const size_t rb = run_bytes_of(p);
    for (int64_t b = 0; b < runs_of(p); ++b)
        for (int64_t c = from; c < to; ++c) {
            const sm::PartRegion& reg = *region_of(p, v, c);
            const int64_t at = (p.tiers != sm::Tier::host && c >= v.split) ? c - v.split : c;
            if (reg.base == nullptr || at >= reg.cells) return false;
            const uint8_t* q = (const uint8_t*) reg.base + ((size_t) b * (size_t) reg.stride() + (size_t) at) * rb;
            for (size_t i = 0; i < rb; ++i)
                if (q[i] != cell_byte(part, c, i)) return false;
        }
    return true;
}

// A file's first `n` bytes (the save formats' magic: qfn-saves-145's old-format cases).
static std::string head_bytes(const std::string& path, size_t n) {
    std::ifstream f(path, std::ios::binary);
    std::string out(n, '\0');
    f.read(out.data(), (std::streamsize) n);
    out.resize((size_t) f.gcount());
    return out;
}

// The host seat with regions that grow in place; what lies past a run's fitted bytes is poisoned.
struct InPlace final : saguaro::mem::PartMemory {
    std::unique_ptr<saguaro::mem::PartMemory> m = saguaro::mem::make_host_part_memory();
    struct Range { std::vector<uint8_t> b; int64_t runs; size_t stride, want = 0; };
    std::map<void*, Range> ranges;
    void* alloc(int dev, size_t n) override { return m->alloc(dev, n); }
    void release(void* p, int dev) override { m->release(p, dev); }
    bool copy(void* d, int dd, const void* s, int sd, size_t n) override { return m->copy(d, dd, s, sd, n); }
    bool device_backed() const override { return m->device_backed(); }
    void mem_info(int dev, size_t* f, size_t* t) override { m->mem_info(dev, f, t); }
    const char* name() const override { return "in place"; }
    void* range_open(int, int64_t runs, size_t stride) override {
        Range r{std::vector<uint8_t>((size_t) runs * stride, 0xEE), runs, stride};
        void* const p = r.b.data();
        ranges.emplace(p, std::move(r));
        return p;
    }
    bool range_fit(void* p, size_t want) override {
        const auto it = ranges.find(p);
        if (it == ranges.end()) return false;
        Range& r = it->second;
        for (int64_t k = 0; k < r.runs; ++k) {
            uint8_t* const at = r.b.data() + (size_t) k * r.stride;
            if (want == 0) std::memset(at, 0xEE, r.stride);
            else if (want > r.want) std::memset(at + r.want, 0, want - r.want);
        }
        r.want = want == 0 ? 0 : std::max(r.want, want);
        return true;
    }
    size_t range_more(void* p, size_t want) override { return want > ranges.at(p).want ? (want - ranges.at(p).want) * (size_t) ranges.at(p).runs : 0; }
    void range_close(void* p) override { ranges.erase(p); }
};

struct Rig {
    std::unique_ptr<saguaro::mem::PartMemory> mem;
    sm::ModelSpec spec;
    std::string dir;
    std::string identity;
    std::unique_ptr<saguaro::conv::Store> store;
    int loaded_ = 0;   // the files the constructor's load_dir indexed
    std::error_code ec_;
    static int seq_;

    // `fresh`: make the dir empty first (a new session folder), and remove it at the end.  `dir`: reopen an
    // existing one (the restart's second store over the first's saves) - empty names a fresh unique one.
    // `set`: the store config's extras (chat-restore-direct-145: keep_bytes / host_free / restore_direct).
    // `flip`: the spec's extras before the store is built (qfn-kv-145: the family's K/V pair as the Store's
    // windowed Tier::both parts - qfn_spec.hpp:110's shape for the window).
    explicit Rig(bool in_place = false, bool streamed = false, int64_t max_cells = 4096, int64_t initial_cells = 16, bool fresh = true,
                 std::string dir = "", std::function<void(saguaro::conv::StoreConfig&)> set = {},
                 std::function<void(sm::ModelSpec&)> flip = {})
        : mem(in_place ? std::make_unique<InPlace>() : saguaro::mem::make_host_part_memory()), spec(qfn_spec(streamed)), fresh_(fresh) {
        if (flip) flip(spec);
        if (dir.empty())
            dir = (fs::temp_directory_path() /
                   ("qfn_store_test_" + std::to_string((long) ::getpid()) + "_" + std::to_string(seq_++)))
                      .string();
        this->dir = dir;
        if (fresh_) {
            fs::remove_all(dir, ec_);
            fs::create_directories(dir);
        }
        identity = saguaro::conv::spec_identity(spec, "pack/" + spec.info.name);
        saguaro::conv::StoreConfig sc;
        sc.initial_cells = initial_cells;
        sc.max_cells = max_cells;
        sc.dir = dir;
        sc.resident = 2;
        sc.take_over = true;
        sc.identity = identity;
        if (set) set(sc);
        store = std::make_unique<saguaro::conv::Store>(spec, *mem, sc);
        loaded_ = store->load_dir();
    }
    ~Rig() {
        if (fresh_) fs::remove_all(dir, ec_);
    }
    bool fresh_;
};
int Rig::seq_ = 0;

int main() {
    const sm::ModelSpec spec = qfn_spec();

    // ---- the store's file identity for the family: the family + every part's name and shape ---------------
    {
        Rig r;
        const std::string id = r.identity;
        check(id.rfind(std::string(kFamily) + "|", 0) == 0, "the identity carries the family");
        for (const sm::StatePart& p : spec.state) {
            const std::string frag = "|" + p.name + ":" + std::to_string(p.bytes_per_cell) + ":" +
                                     std::to_string(p.fixed_bytes) + ":";
            check(id.find(frag) != std::string::npos, "the identity carries every part's name and shape");
        }
        // a part of another layout drops: the identity differs, so a file written under it is not this store's
        sm::ModelSpec other = spec;
        other.state[2].bytes_per_cell += 1;   // pooled, one byte off
        check(saguaro::conv::spec_identity(other, "pack/" + other.info.name) != id,
              "a part's shape is in the identity (another layout's file drops)");
    }

    // ---- the round trip: every part survives checkpoint, park/restore and save/load ------------------------
    for (const int seat : {0, 1, 2, 3}) {
        const bool in_place = seat & 1, streamed = seat & 2;
        const sm::ModelSpec spec = qfn_spec(streamed);
        Rig r(in_place, streamed);
        const int64_t used = 64;
        std::string err;
        auto step = [&](bool (saguaro::conv::Store::*fn)(saguaro::conv::Record&, std::string&),
                        saguaro::conv::Record& rec, const char* what) {
            err.clear();
            const bool ok = (r.store.get()->*fn)(rec, err);
            g_err = err;
            check(ok, what);
            g_err.clear();
        };
        saguaro::conv::Record* rec = r.store->create(0, err);
        check(rec != nullptr, "the conversation is created");
        if (!rec) return 1;
        err.clear();
        check(r.store->ensure_cells(*rec, used, err), "the parts grow to the conversation's length");
        check(rec->cells >= used + 8, "the record holds the used cells and two units more");
        for (size_t i = 0; i < spec.state.size(); ++i) {
            const sm::PartRegion& g = spec.state[i].tiers == sm::Tier::host ? rec->views[i].host : rec->views[i].vram;
            check((g.run_cells > 0) == (in_place && spec.state[i].in_place), "a part grows in place where the seat can");
        }
        rec->fed.assign((size_t) used, 7);   // the tokens the state holds (used = fed.size())

        // write every part's live bytes, and snapshot them
        std::vector<std::vector<uint8_t>> want(spec.state.size());
        for (size_t i = 0; i < spec.state.size(); ++i) {
            write_pattern(spec.state[i], rec->views[i], used, (int) i);
            want[i] = live_bytes(spec.state[i], rec->views[i], used);
            check(want[i].size() > 0, "every part has live bytes");
        }

        // checkpoint: the fixed parts' bytes at the prompt (one entry per part, the per-cell ones empty);
        // modify the fixed parts; restore rolls them back
        const std::vector<int32_t> prompt((size_t) used, 7);
        err.clear();
        check(r.store->checkpoint(*rec, prompt, err), "the reply-start checkpoint is taken");
        check_eq((uint64_t) rec->ckpt_fixed.size(), (uint64_t) spec.state.size(),
                 "the checkpoint carries one entry per part");
        int n_fixed = 0;
        for (size_t i = 0; i < spec.state.size(); ++i) {
            if (per_cell(spec.state[i])) {
                check(rec->ckpt_fixed[i].empty(), "the checkpoint's per-cell entry is empty");
            } else {
                ++n_fixed;
                check(rec->ckpt_fixed[i] == want[i], "the checkpoint's fixed bytes are that part's");
            }
        }
        check_eq((uint64_t) n_fixed, 4, "the four fixed parts (seq among them) are in the checkpoint");
        // overwrite the fixed parts, then roll back
        for (size_t i = 0; i < spec.state.size(); ++i)
            if (!per_cell(spec.state[i])) write_pattern(spec.state[i], rec->views[i], used, (int) i + 100);
        check(r.store->restore_checkpoint(*rec, err), "the checkpoint restores");
        for (size_t i = 0; i < spec.state.size(); ++i)
            if (!per_cell(spec.state[i]))
                check(live_bytes(spec.state[i], rec->views[i], used) == want[i],
                      "the fixed parts roll back to the checkpoint");
        // the per-cell parts were never touched by the checkpoint round
        for (size_t i = 0; i < spec.state.size(); ++i)
            if (per_cell(spec.state[i]))
                check(live_bytes(spec.state[i], rec->views[i], used) == want[i],
                      "the per-cell parts are untouched by the checkpoint");

        // park (device -> host) and back (host -> device): every part survives
        step(&saguaro::conv::Store::park, *rec, "the conversation parks");
        check(rec->tier == saguaro::conv::Tier::host, "the record is on the host tier");
        step(&saguaro::conv::Store::make_resident, *rec, "the conversation comes back");
        check(rec->tier == saguaro::conv::Tier::device, "the record is on the device tier");
        for (size_t i = 0; i < spec.state.size(); ++i)
            check(live_bytes(spec.state[i], rec->views[i], used) == want[i],
                  "every part survives the park/restore round trip");

        // save, then a NEW store (a restart) loads the file and the record comes back whole: G4
        err.clear();
        check(r.store->save(*rec, err), "the conversation saves");
        check(!rec->file.empty(), "the save names a file");
        check(!rec->dirty, "the record is clean after the save");

        Rig r2(in_place, streamed, 4096, 16, false, r.dir);   // a fresh memory + a fresh store over the same dir: the restart
        check_eq((uint64_t) r2.loaded_, (uint64_t) 1, "the restart loads the one saved conversation");
        std::vector<saguaro::conv::Record*> recs = r2.store->records();
        check_eq((uint64_t) recs.size(), (uint64_t) 1, "the restart holds the one record");
        if (recs.size() == 1) {
            saguaro::conv::Record& loaded = *recs[0];
            check(loaded.tier == saguaro::conv::Tier::file, "the loaded record is on the file tier");
            err.clear();
            const bool back = r2.store->make_resident(loaded, err);
            g_err = err;
            check(back, "the loaded conversation comes back");
            g_err.clear();
            check(loaded.tier == saguaro::conv::Tier::device, "the loaded record is on the device tier");
            check_eq((uint64_t) loaded.fed.size(), (uint64_t) used, "the loaded record holds its tokens");
            check_eq((uint64_t) loaded.views.size(), (uint64_t) spec.state.size(),
                     "the loaded record holds a view per part");
            for (size_t i = 0; i < spec.state.size() && i < loaded.views.size(); ++i)
                check(live_bytes(spec.state[i], loaded.views[i], used) == want[i],
                      "every part round-trips through the session file (G4)");
        }
    }

    // ---- in place: the addresses stay through growth, a park and the next chat -----------------------------
    for (const bool streamed : {false, true}) {
        Rig r(true, streamed);
        std::string err;
        const auto where = [&](const saguaro::conv::Record& x) {
            std::vector<const void*> at;
            for (size_t i = 0; i < r.spec.state.size(); ++i)
                if (r.spec.state[i].in_place) at.push_back(r.spec.state[i].tiers == sm::Tier::host ? x.views[i].host.base : x.views[i].vram.base);
            return at;
        };
        saguaro::conv::Record* a = r.store->create(0, err);
        saguaro::conv::Record* b = r.store->create(0, err);
        check(a != nullptr && b != nullptr, "two conversations");
        if (a == nullptr || b == nullptr) return 1;
        const auto at = where(*a), bt = where(*b);
        for (size_t i = 0; i < at.size(); ++i) check(at[i] != bt[i], "each has its own");
        int moves = 0;
        r.store->before_move = [&](uint64_t) { ++moves; };
        check(r.store->ensure_cells(*a, 1000, err) && where(*a) == at && moves == 0, "growth moves nothing");
        a->fed.assign(1000, 7);
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], a->views[i], 1000, (int) i);
            want.push_back(live_bytes(r.spec.state[i], a->views[i], 1000));
        }
        check(r.store->park(*a, err) && r.store->make_resident(*a, err) && where(*a) == at, "a park and the way back move nothing");
        for (size_t i = 0; i < want.size(); ++i) check(live_bytes(r.spec.state[i], a->views[i], 1000) == want[i], "... and lose nothing");
        r.store->drop(*a);
        saguaro::conv::Record* c = r.store->create(0, err);
        check(c != nullptr && where(*c) == at, "the next conversation meets the same addresses");
        b->busy = true;
        r.store->drop_unsafe();
        check(r.store->records().size() == 1 && b->tainted, "non-finite logits: the idle ones leave, one at work is marked");
    }

    // ---- a new chat in a short idle one's memory -----------------------------------------------------------
    for (const bool streamed : {false, true}) {
        Rig r(true, streamed);
        std::string err;
        const auto where = [&](const saguaro::conv::Record& x) {
            std::vector<const void*> at;
            for (size_t i = 0; i < r.spec.state.size(); ++i)
                if (r.spec.state[i].in_place) at.push_back(r.spec.state[i].tiers == sm::Tier::host ? x.views[i].host.base : x.views[i].vram.base);
            return at;
        };
        saguaro::conv::Record* a = r.store->create(0, err);
        if (a == nullptr) return 1;
        a->fed.assign(8, 7);
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], a->views[i], 8, (int) i);
            want.push_back(live_bytes(r.spec.state[i], a->views[i], 8));
        }
        const auto at = where(*a);
        check(r.store->take_over(1) == nullptr, "room on the cards: nothing is taken over");
        saguaro::conv::Record* b = r.store->create(0, err);
        if (b == nullptr) return 1;
        b->busy = a->busy = true;
        check(r.store->take_over(1) == nullptr, "... nor from one at work");
        a->busy = false;
        saguaro::conv::Record* c = r.store->take_over(5);
        check(c != nullptr && where(*c) == at && c->hint == 5 && c->fed.empty() && c->cells > 0, "the new one has the idle one's memory");
        if (c == nullptr) return 1;
        check(a->tier == saguaro::conv::Tier::host && a->views.empty(), "... whose state is in RAM");
        for (size_t i = 0; i < r.spec.state.size(); ++i) write_pattern(r.spec.state[i], c->views[i], 8, (int) i + 50);
        c->busy = true;
        check(r.store->make_resident(*a, err) && where(*a) != at, "it comes back beside the new one");
        for (size_t i = 0; i < want.size(); ++i) check(live_bytes(r.spec.state[i], a->views[i], 8) == want[i], "... whole");
        b->busy = false;
        check(r.store->ensure_cells(*b, 1000, err), "a chat grows");
        b->fed.assign(1000, 7);
        a->busy = true;
        check(r.store->take_over(1) == nullptr, "a long one keeps its memory");
    }

    // ---- chat-restore-direct-145: a saved chat comes back without existing twice in RAM -------------------
    // The measured failure (1.4.4-rc1 gate, Paul's P40, 32 GB): a 330K-token chat after a restart - read_file
    // puts the whole file (5.0 GB) into Record::parked, then alloc_views wants the pinned part's place
    // (kv_q8, 3.39 GB) beside it: 8.4 GB where the chats' room is 7.8 GB - "no memory for part kv_q8", and
    // every next try the same.  Here the same shape at a test's size: a store whose keep_bytes / host_free
    // let one copy of the chat fit and two not.  With the switch off the restart's make_resident fails (the
    // chat would exist twice); with it on the chat is read straight into its places and comes back whole.
    {
        // a saved chat in a folder of its own (the rig keeps it: the restart's store reads the same folder)
        struct Saved {
            std::string dir, file;
            int64_t used = 0;
            int64_t hint = 0;
            std::vector<std::vector<uint8_t>> want;
        };
        struct DirGuard {
            std::string dir;
            ~DirGuard() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
        };
        static int seq2 = 0;
        auto save_chat = [](int64_t used, int seed, int64_t hint, Saved& s) {
            s.used = used, s.hint = hint;
            s.dir = (fs::temp_directory_path() /
                     ("qfn_store_test_direct_" + std::to_string((long) ::getpid()) + "_" + std::to_string(seq2++)))
                        .string();
            std::error_code ec;
            fs::remove_all(s.dir, ec);
            fs::create_directories(s.dir, ec);
            Rig r(true, true, 4096, 16, false, s.dir);   // in place, streamed: the K/V parts are pinned host parts
            std::string err;
            saguaro::conv::Record* rec = r.store->create(hint, err);
            if (!rec) return;
            r.store->ensure_cells(*rec, used, err);
            rec->fed.assign((size_t) used, (int32_t) seed);
            s.want.resize(r.spec.state.size());
            for (size_t i = 0; i < r.spec.state.size(); ++i) {
                write_pattern(r.spec.state[i], rec->views[i], used, (int) (i + seed));
                s.want[i] = live_bytes(r.spec.state[i], rec->views[i], used);
            }
            const std::vector<int32_t> prompt((size_t) used, (int32_t) seed);
            r.store->checkpoint(*rec, prompt, err);
            r.store->save(*rec, err);
            s.file = rec->file;
        };
        auto direct_rig = [](const Saved& s, bool direct, uint64_t limit) {
            // (limit 0: no bound; host_free is the RAM that is really there - what the store holds comes off
            // it, as on the machine.  The rig is returned whole: its folder is the caller's to remove.)
            struct Rig2 {
                std::unique_ptr<saguaro::mem::PartMemory> mem;
                std::unique_ptr<saguaro::conv::Store> store;
                uint64_t limit = 0;
            };
            auto r2 = std::make_unique<Rig2>();
            r2->mem = saguaro::mem::make_host_part_memory();
            r2->limit = limit;
            const sm::ModelSpec spec = qfn_spec(true);
            saguaro::conv::StoreConfig sc;
            sc.initial_cells = 16;
            sc.max_cells = 4096;
            sc.dir = s.dir;
            sc.resident = 2;
            sc.take_over = true;
            sc.identity = saguaro::conv::spec_identity(spec, "pack/" + spec.info.name);
            sc.restore_direct = direct;
            if (limit) {
                sc.keep_bytes = limit;
                sc.host_free = [r2 = r2.get()] {
                    return r2->store && r2->store->host_bytes() < r2->limit ? r2->limit - r2->store->host_bytes() : 0;
                };
            }
            r2->store = std::make_unique<saguaro::conv::Store>(spec, *r2->mem, sc);
            return r2;
        };
        const sm::ModelSpec kspec = qfn_spec(true);
        auto g4 = [&](const Saved& s, const saguaro::conv::Record& loaded, const char* what) {
            check(loaded.tier == saguaro::conv::Tier::device, what);
            check_eq(loaded.fed.size(), (uint64_t) s.used, "the loaded record holds its tokens");
            for (size_t i = 0; i < s.want.size() && i < loaded.views.size(); ++i)
                check(live_bytes(kspec.state[i], loaded.views[i], s.used) == s.want[i], what);
        };

        // the bound: one copy of the chat fits and two do not.  First, without any bound, what it holds.
        uint64_t held = 0, one = 0;
        {
            Saved s;
            save_chat(512, 7, 0, s);
            DirGuard g{s.dir};
            for (const auto& w : s.want) one += w.size();
            auto r = direct_rig(s, true, 0);
            check_eq(r->store->load_dir(), 1, "direct: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            loaded.busy = true;   // (a row holds it, as in the loop)
            std::string err;
            err.clear();
            const bool back = r->store->make_resident(loaded, err);
            g_err = err;
            check(back, "direct: the chat comes back");
            g_err.clear();
            loaded.busy = false;
            g4(s, loaded, "direct: every part round-trips straight into its place (G4)");
            held = r->store->host_bytes();
            check(held > 0 && held <= one + one, "direct: the chat holds about one copy of itself");
            // (step 4) a rollback below the end: the checkpoint restores the fixed parts after the direct read
            for (size_t i = 0; i < kspec.state.size(); ++i)
                if (!per_cell(kspec.state[i])) write_pattern(kspec.state[i], loaded.views[i], s.used, (int) i + 100);
            err.clear();
            check(r->store->restore_checkpoint(loaded, err), "direct: the checkpoint rolls the fixed parts back");
            for (size_t i = 0; i < kspec.state.size(); ++i)
                if (!per_cell(kspec.state[i]))
                    check(live_bytes(kspec.state[i], loaded.views[i], s.used) == s.want[i],
                          "direct: the fixed parts roll back to the checkpoint");
        }
        const uint64_t limit = held + held / 4;
        check(limit >= held && 2 * held > limit, "direct: the bound lets one copy fit and two not");

        // with the switch off the same tight store fails: the whole file would be parked first and the
        // pinned part's place asked beside it - the chat would exist twice (the measured failure)
        {
            Saved s;
            save_chat(512, 7, 0, s);
            DirGuard g{s.dir};
            auto r = direct_rig(s, false, limit);
            check_eq(r->store->load_dir(), 1, "off: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            loaded.busy = true;   // (a row holds it: its own clean copy is no give-way)
            std::string err;
            err.clear();
            const bool back = r->store->make_resident(loaded, err);
            g_err = err;
            check(!back, "off: the chat would exist twice - no memory for its pinned part");
            check(r->store->short_of_memory(), "off: the refusal is the memory's");
            loaded.busy = false;
        }

        // with it on the same tight store comes back whole, holding no more than the bound
        {
            Saved s;
            save_chat(512, 7, 0, s);
            DirGuard g{s.dir};
            auto r = direct_rig(s, true, limit);
            check_eq(r->store->load_dir(), 1, "direct: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            loaded.busy = true;
            std::string err;
            err.clear();
            const bool back = r->store->make_resident(loaded, err);
            g_err = err;
            check(back, "direct: the chat comes back within the bound");
            g_err.clear();
            loaded.busy = false;
            g4(s, loaded, "direct: every part round-trips within the bound (G4)");
            check(r->store->host_bytes() <= limit, "direct: the chat holds no more than the bound");
        }

        // (step 2) the same on a seat whose regions grow in place: the places are the record's own addresses
        {
            Saved s;
            save_chat(512, 7, 0, s);
            DirGuard g{s.dir};
            Rig r(true, true, 4096, 16, false, s.dir, [&](saguaro::conv::StoreConfig& sc) {
                sc.restore_direct = true;
                sc.keep_bytes = limit;
                sc.host_free = [&r, limit] { return r.store && r.store->host_bytes() < limit ? limit - r.store->host_bytes() : 0; };
            });
            check_eq(r.loaded_, 1, "in place: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r.store->records()[0];
            loaded.busy = true;
            std::string err;
            err.clear();
            check(r.store->make_resident(loaded, err), "in place: the chat comes back within the bound");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            g4(s, loaded, "in place: every part round-trips straight into its place (G4)");
            check(r.store->host_bytes() <= limit, "in place: the chat holds no more than the bound");
        }
        std::printf("chat-restore-direct: one copy %llu B, the chat holds %llu B, the bound %llu B\n",
                    (unsigned long long) one, (unsigned long long) held, (unsigned long long) limit);

        // (step 4) two chats coming back at once: both read at the same time, both whole
        {
            Saved a, b;
            save_chat(300, 1, 1, a);
            save_chat(500, 2, 2, b);
            // one folder, two files: the second chat's folder is the first's, added to
            std::error_code ec;
            for (const auto& e : fs::directory_iterator(b.dir, ec))
                if (e.path().extension() == ".sgcv") fs::copy(e.path(), fs::path(a.dir) / e.path().filename(), ec);
            fs::remove_all(b.dir, ec);
            DirGuard g{a.dir};
            auto r = direct_rig(a, true, 0);
            check_eq(r->store->load_dir(), 2, "two: the restart loads both saved conversations");
            for (saguaro::conv::Record* rec : r->store->records()) {
                rec->busy = true;
                check(r->store->fetch(*rec) == saguaro::conv::IoState::running, "two: the read is under way");
            }
            r->store->wait_io();
            for (saguaro::conv::Record* rec : r->store->records()) {
                std::string err;
                err.clear();
                check(r->store->make_resident(*rec, err), "two: both come back");
                g_err = err;
                g_err.clear();
                rec->busy = false;
                if (rec->hint == 1)
                    g4(a, *rec, "two: the first chat comes back whole");
                else
                    g4(b, *rec, "two: the second chat comes back whole");
            }
        }

        // (step 4) a cancelled request while the read runs: the read goes on into its place and the chat
        // comes back whole afterwards
        {
            Saved s;
            save_chat(400, 3, 0, s);
            DirGuard g{s.dir};
            auto r = direct_rig(s, true, 0);
            check_eq(r->store->load_dir(), 1, "cancel: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            loaded.busy = true;
            check(r->store->fetch(loaded) == saguaro::conv::IoState::running, "cancel: the read is under way");
            loaded.busy = false;   // (the request is cancelled while the read runs)
            r->store->wait_io();
            loaded.busy = true;
            std::string err;
            err.clear();
            check(r->store->make_resident(loaded, err), "cancel: the chat comes back whole");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            g4(s, loaded, "cancel: every part is whole");
        }

        // (step 4) a damaged file: the read fails, the place goes back, the record stays on its file - and
        // the next ask drops it (D-013), as without the switch
        {
            Saved s;
            save_chat(400, 4, 0, s);
            DirGuard g{s.dir};
            {   // (a byte of the first data chunk flipped)
                std::fstream f(s.file, std::ios::in | std::ios::out | std::ios::binary);
                char c = 0;
                f.seekp((std::streamoff) saguaro::conv::kLogData);
                f.read(&c, 1);
                f.seekp((std::streamoff) saguaro::conv::kLogData);
                f.put((char) (c ^ 1));
            }
            auto r = direct_rig(s, true, 0);
            check_eq(r->store->load_dir(), 1, "checksum: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            loaded.busy = true;
            std::string err;
            err.clear();
            check(!r->store->make_resident(loaded, err), "checksum: the damaged file does not come back");
            check(!err.empty(), "checksum: the refusal says why");
            check(loaded.tier == saguaro::conv::Tier::file && loaded.views.empty() && !loaded.fetch_err.empty(),
                  "checksum: the read failed and the place went back");
            loaded.busy = false;
            err.clear();
            check(!r->store->make_resident(loaded, err), "checksum: the next ask refuses it too");
            check(r->store->records().empty(), "checksum: a file that does not read is gone for good (D-013)");
        }

        // (step 4) older saves against the mechanism: a chat saved twice, the newest commit's first new byte
        // flipped - its record and the first commit stand, so the index still knows the newest while the read
        // falls back to the one before: its smaller image fills the places sized for the newer, and the chat
        // comes back as that one's (the off path's meaning - store_test's older case - with the switch on)
        {
            Saved s;
            save_chat(300, 6, 0, s);
            std::error_code ec;
            const uint64_t f1 = fs::file_size(s.file, ec);
            check(f1 > saguaro::conv::kLogData, "older: the first commit is in the file");
            {   // (the chat goes on and saves again: a second commit, 330 tokens)
                Rig r(true, true, 4096, 16, false, s.dir);
                check_eq(r.loaded_, 1, "older: the restart loads the one saved conversation");
                saguaro::conv::Record& rec = *r.store->records()[0];
                rec.busy = true;
                std::string err;
                err.clear();
                check(r.store->make_resident(rec, err), "older: the conversation comes back");
                g_err = err;
                g_err.clear();
                rec.busy = false;
                err.clear();
                check(r.store->ensure_cells(rec, 330, err), "older: the parts grow");
                rec.fed.assign(330, 6);
                for (size_t i = 0; i < r.spec.state.size(); ++i) write_pattern(r.spec.state[i], rec.views[i], 330, (int) (i + 6));
                rec.dirty = true;   // (the state changed since the file: a save writes it on - as the loop marks a fed turn)
                err.clear();
                check(r.store->save(rec, err), "older: the chat saves again");
            }
            std::error_code ec2;
            check(fs::file_size(s.file, ec2) > f1, "older: the second save went onto the file");
            {   // (a byte of the second commit's first new chunk flipped - its record, and the first commit, stand)
                std::fstream f(s.file, std::ios::in | std::ios::out | std::ios::binary);
                char c = 0;
                f.seekp((std::streamoff) (f1 + 8));
                f.read(&c, 1);
                f.seekp((std::streamoff) (f1 + 8));
                f.put((char) (c ^ 1));
            }
            auto r = direct_rig(s, true, 0);
            check_eq(r->store->load_dir(), 1, "older: the restart loads the one saved conversation");
            saguaro::conv::Record& loaded = *r->store->records()[0];
            check_eq(loaded.fed.size(), 330, "older: the index knows the newest");
            loaded.busy = true;
            check(r->store->fetch(loaded) == saguaro::conv::IoState::running, "older: the read is under way");
            r->store->wait_io();
            check(loaded.older, "older: the one before came back");
            check_eq(loaded.fed.size(), 300, "older: its tokens are the one before's");
            std::string err;
            err.clear();
            check(r->store->make_resident(loaded, err), "older: the chat comes back");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            g4(s, loaded, "older: every part is the one before's, whole in the places sized for the newer");
            check(fs::exists(loaded.file), "older: the file stays - it read, it was not refused");
            std::printf("chat-restore-direct: the older save came back - %zu tokens of the %zu the index knew\n",
                        loaded.fed.size(), (size_t) 330);
        }

        // (step 4) the file's identity: a file of another layout is not this store's - the index reads the
        // header, and the check stands where it stood
        {
            Saved s;
            save_chat(300, 5, 0, s);
            DirGuard g{s.dir};
            const std::string other = s.dir + "-other";
            std::error_code ec;
            fs::copy(fs::path(s.dir), fs::path(other), fs::copy_options::recursive, ec);
            Rig r2(true, false, 4096, 16, false, other);   // not streamed: another identity
            check_eq(r2.loaded_, 0, "identity: a file of another layout is not indexed");
            fs::remove_all(other, ec);
        }
    }

    // ---- a chat leaves beside a step, the next one takes its place without a byte more, then the quiet moment comes
    for (const bool streamed : {false, true}) {
        Rig r(true, streamed);
        std::string err;
        bool step = true;
        r.store->memory().under_way = [&] { return step; };
        saguaro::conv::Record* a = r.store->create(0, err);
        if (a == nullptr) return 1;
        const auto base = [&](const saguaro::conv::Record& x, size_t i) { return r.spec.state[i].tiers == sm::Tier::host ? x.views[i].host.base : x.views[i].vram.base; };
        std::vector<const void*> at;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], a->views[i], 8, (int) i);
            at.push_back(base(*a, i));
        }
        r.store->drop(*a);
        saguaro::conv::Record* b = r.store->create(1, err);
        if (b == nullptr) return 1;
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            if (r.spec.state[i].in_place) check(base(*b, i) == at[i], "the next chat has the place");
            for (const uint8_t x : live_bytes(r.spec.state[i], b->views[i], 8))
                if (x != 0) { check(false, "... cleared of the one before"); break; }
            write_pattern(r.spec.state[i], b->views[i], 8, (int) i + 50);
            want.push_back(live_bytes(r.spec.state[i], b->views[i], 8));
        }
        step = false;
        r.store->memory().let_go();
        for (size_t i = 0; i < want.size(); ++i) check(live_bytes(r.spec.state[i], b->views[i], 8) == want[i], "... and keeps it at the quiet moment");
    }

    // ---- qfn-saves-145: one case for each wire the host's wires to the engine's session files were cut onto
    //      the Store's calls (plan item 1's "naming the Store call that does it", review finding 5), and one
    //      for each old save format (plan item 3, review finding 3) -------------------------------------------
    //      The wires, each with the case that proves its Store call:
    //        conversation_memory (the RAM sampler, header-only since step 1) -> the give-way it fed is
    //        Store::give_saved_copies() / StoreConfig::host_free (host_free's proof is the chat-restore-direct
    //        section above); the sampler itself reads through the header in the test-seats case below.
    //        step_cuda's window_checkpoint seat (refused as the file's other seats) -> the host's checkpoints
    //        are Store::checkpoint() / restore_checkpoint() / keep_point(): the points case below.
    //        SessionHasher / SessionIdentityBuilder (inline in conversation_file.hpp since step 1) -> the
    //        session digest's value is pinned from the base revision's own code: the digest case below.
    //        qfn_engine.cpp's seven session includes (dropped, never called) -> the host's saves are the
    //        Store's only: the folder case below (the folder holds the Store's files and nothing else).
    //        the test seats (the sampler read through the header) -> the sampler case below (this TU compiles
    //        no conversation_memory.cpp and reads the sampler through the header).
    //        read_run.cpp's checkpoint path (step 2: the five read-beat accessors moved to read_beats.cpp, so
    //        the host's link no longer carries the checkpoint machinery) -> the host's read-path checkpoints
    //        are the Store's: the shared-opening case below (save_root / find_root / mount_root - the root
    //        checkpoint the read pipeline used to save, as the host loop takes it).
    //      The old save formats (plan item 3): the host's earlier whole-file saves are read once and carried
    //      over (the whole-format case below, as store_test's old_format case pins the mechanism), and the
    //      older program's .sessionlog / .session files are not this store's to read - the older program
    //      reads them once and carries them over, as today (it keeps the engine's session files to S10;
    //      session_log_test / conversation_file_test pin the reading, unchanged) - the old-files case below
    //      pins the host's side: they are not indexed, they leave a save alone, and the folder's disk
    //      management counts them, leaves them first for room and drops them by age.

    // the give-way the RAM sampler fed is the Store's: a saved-and-parked chat's RAM copy leaves for its
    // file (coldest first), and the copy that left reads back whole - its file was complete
    {
        Rig r;
        std::string err;
        saguaro::conv::Record* a = r.store->create(1, err);
        saguaro::conv::Record* b = r.store->create(2, err);
        check(a != nullptr && b != nullptr, "give-way: two conversations");
        if (a == nullptr || b == nullptr) return 1;
        const int64_t used = 64;
        a->fed.assign((size_t) used, 7);
        b->fed.assign((size_t) used, 8);
        check(r.store->ensure_cells(*a, used, err) && r.store->ensure_cells(*b, used, err), "give-way: the parts grow");
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], a->views[i], used, (int) i);
            want.push_back(live_bytes(r.spec.state[i], a->views[i], used));
        }
        for (size_t i = 0; i < r.spec.state.size(); ++i) write_pattern(r.spec.state[i], b->views[i], used, (int) i);
        g_err.clear();
        check(r.store->save(*a, err) && r.store->save(*b, err), "give-way: both save (their files current)");
        g_err.clear();
        check(r.store->park(*a, err) && r.store->park(*b, err), "give-way: both park (clean RAM copies)");
        g_err.clear();
        check(a->tier == saguaro::conv::Tier::host && b->tier == saguaro::conv::Tier::host, "give-way: both on the host tier");
        const uint64_t held = r.store->host_bytes();
        check(held > 0, "give-way: the RAM holds the two copies");
        const size_t got = r.store->give_saved_copies(1);   // (any positive want: the loop frees at least the coldest one's copy)
        check(got > 0, "give-way: the saved copies give RAM");
        check(a->tier == saguaro::conv::Tier::file, "give-way: the coldest one's copy left for its file");
        check(b->tier == saguaro::conv::Tier::host, "give-way: the newer one stays in RAM");
        check(r.store->host_bytes() < held, "give-way: the RAM came back");
        a->busy = true;
        err.clear();
        check(r.store->make_resident(*a, err), "give-way: the chat reads back from its file");
        g_err = err;
        g_err.clear();
        a->busy = false;
        check(a->tier == saguaro::conv::Tier::device, "give-way: it is on the cards again");
        check_eq(a->fed.size(), (uint64_t) used, "give-way: it holds its tokens");
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(live_bytes(r.spec.state[i], a->views[i], used) == want[i], "give-way: every part whole after the give-way");
    }

    // the host's checkpoints are the Store's (step_cuda's window-checkpoint seat refused as the file's other
    // seats): the state at a length is kept as a point, and a rollback to it stands the chat there
    {
        Rig r(true, false, 4096, 16, true, "", [](saguaro::conv::StoreConfig& sc) { sc.point_every = 64; });
        std::string err;
        saguaro::conv::Record* rec = r.store->create(0, err);
        check(rec != nullptr, "points: the conversation is created");
        if (rec == nullptr) return 1;
        check(r.store->ensure_cells(*rec, 64, err), "points: the parts grow");
        rec->fed.assign(64, 7);
        const std::vector<int32_t> prompt(64, 7);
        g_err.clear();
        check(r.store->checkpoint(*rec, prompt, err), "points: the reply-start checkpoint is taken");
        g_err.clear();
        // the chat goes on: the fixed parts take new bytes, the parts grow, and the state at the new length
        // is kept as a point (the engine's CheckpointPool's storage of dropped checkpoints is the Store's points)
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i])) write_pattern(r.spec.state[i], rec->views[i], 64, (int) i + 100);
        check(r.store->ensure_cells(*rec, 128, err), "points: the chat grows");
        rec->fed.assign(128, 7);
        std::vector<std::vector<uint8_t>> want(r.spec.state.size());
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i])) want[i] = live_bytes(r.spec.state[i], rec->views[i], 128);
        g_err.clear();
        check(r.store->keep_point(*rec, err), "points: the state at the new length is kept");
        g_err.clear();
        // ... and overwritten again: the rollback to the point brings the kept bytes back
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i])) write_pattern(r.spec.state[i], rec->views[i], 64, (int) i + 200);
        err.clear();
        check(r.store->restore_checkpoint(*rec, err, 128), "points: the chat rolls back to the point");
        g_err = err;
        g_err.clear();
        check_eq(rec->fed.size(), 128, "points: it stands at the point's tokens");
        int n_fixed = 0;
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i])) {
                ++n_fixed;
                check(live_bytes(r.spec.state[i], rec->views[i], 128) == want[i], "points: the fixed parts are the point's");
            }
        check_eq((uint64_t) n_fixed, 4, "points: the four fixed parts rolled back");
        // the point became the checkpoint: a rollback with no position stands there too
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i])) write_pattern(r.spec.state[i], rec->views[i], 64, (int) i + 300);
        err.clear();
        check(r.store->restore_checkpoint(*rec, err), "points: the checkpoint stands at the point");
        g_err = err;
        g_err.clear();
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (!per_cell(r.spec.state[i]))
                check(live_bytes(r.spec.state[i], rec->views[i], 128) == want[i], "points: the rollback is the point's again");
    }

    // the session digest's value: the identity hash's constants and rounds and the SessionHasher /
    // SessionIdentityBuilder bodies moved to conversation_file.hpp as inline in step 1 (the control-vector
    // loader's TU is on the host's build, which no longer compiles conversation_file.cpp) - the digest is
    // pinned from the base revision's own code (scratch/identity_pin.cpp computed both halves: equal)
    {
        const std::vector<float> dir = {0.25f, -0.5f, 1.0f, 0.125f};
        const std::vector<float> scale = {1.0f, 0.5f, 2.0f};
        strata::core::SessionIdentityBuilder b(0x43564543ull);   // "CVEC", as control_vectors.cpp's session digest
        b.str("tag", "qfn-saves-145");
        b.i64("mode", 1);
        b.i64("first", 2);
        b.i64("last", 5);
        b.i64("single", -1);
        b.u64("ctx", 262144);
        b.f64("freq", 10000.0);
        b.bytes("dir", dir.data(), dir.size() * sizeof(float));
        b.bytes("scale", scale.data(), scale.size() * sizeof(float));
        check_eq(b.digest(), 0xef3ca4ca841f69c9ull, "the session digest's value is the base's (the header move kept it)");
    }

    // the host's saves are the Store's only (qfn_engine.cpp dropped the seven session includes it never
    // called): the folder holds the Store's files and nothing else - no engine session artifact appears
    {
        Rig r;
        std::string err;
        saguaro::conv::Record* rec = r.store->create(0, err);
        check(rec != nullptr, "folder: the conversation is created");
        if (rec == nullptr) return 1;
        check(r.store->ensure_cells(*rec, 64, err), "folder: the parts grow");
        rec->fed.assign(64, 7);
        for (size_t i = 0; i < r.spec.state.size(); ++i) write_pattern(r.spec.state[i], rec->views[i], 64, (int) i);
        g_err.clear();
        check(r.store->save(*rec, err), "folder: the chat saves");
        g_err.clear();
        r.store->wait_io();
        Rig r2(false, false, 4096, 16, false, r.dir);
        check_eq(r2.loaded_, 1, "folder: the restart loads the one saved conversation");
        if (r2.loaded_ == 1) {
            saguaro::conv::Record& loaded = *r2.store->records()[0];
            loaded.busy = true;
            err.clear();
            check(r2.store->make_resident(loaded, err), "folder: it comes back");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            loaded.fed.assign(80, 7);
            check(r2.store->ensure_cells(loaded, 80, err), "folder: it grows");
            for (size_t i = 0; i < r2.spec.state.size(); ++i) write_pattern(r2.spec.state[i], loaded.views[i], 80, (int) i + 9);
            loaded.dirty = true;
            err.clear();
            check(r2.store->save(loaded, err), "folder: it saves again");
            g_err = err;
            g_err.clear();
            r2.store->wait_io();
        }
        int sgcv = 0, other = 0;
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(r.dir, ec)) {
            if (ec) break;
            if (e.path().extension() == ".sgcv") ++sgcv;
            else {
                ++other;
                std::fprintf(stderr, "folder: a file that is not the Store's: %s\n", e.path().c_str());
            }
        }
        check(sgcv >= 1, "folder: the Store's file is there");
        check(other == 0, "folder: nothing but the Store's files - no engine session artifact (.session, .sessionlog, a tmp)");
    }

    // the test seats read the sampler through the header (conversation_memory.cpp left every build's
    // inputs): this TU - which compiles no conversation_memory.cpp - reads the sampler here, and the cap is
    // one inline variable for the program (the old file-scope atomic's one instance)
    {
        static int seq5 = 0;
        const std::string d =
            (fs::temp_directory_path() / ("qfn_store_test_mem_" + std::to_string((long) ::getpid()) + "_" + std::to_string(seq5++))).string();
        std::error_code ec;
        fs::remove_all(d, ec);
        fs::create_directories(d + "/cgroup", ec);
        struct Guard {
            std::string d;
            ~Guard() { std::error_code e; fs::remove_all(d, e); }
        } g{d};
        {   // a fixture /proc/meminfo and a cgroup that holds no memory controller files
            std::ofstream f(d + "/meminfo");
            f << "MemTotal:       16384000 kB\nMemAvailable:  8192000 kB\n";
            std::ofstream g2(d + "/self_cgroup");
            g2 << "0::/\n";
        }
        strata::core::MemoryProbePaths paths;
        paths.meminfo = d + "/meminfo";
        paths.self_cgroup = d + "/self_cgroup";
        paths.cgroup_root = d + "/cgroup";
        auto reading = strata::core::sample_host_memory(paths, 0);
        check(reading.has_value(), "sampler: the fixture's meminfo reads");
        if (reading) {
            check_eq(reading->available, 8192000ull * 1024, "sampler: MemAvailable is the sample");
            check_eq(reading->limit, 16384000ull * 1024, "sampler: the limit is MemTotal");
            check_eq(reading->current, 8192000ull * 1024, "sampler: current is total less available");
            check(reading->source == strata::core::MemorySource::meminfo, "sampler: the term that was the smallest");
        }
        // the operator's cap: the flag's term is the smallest - the cap less what is used
        auto capped = strata::core::sample_host_memory(paths, 10ull << 30);
        check(capped.has_value() && capped->source == strata::core::MemorySource::flag, "sampler: the cap is the sample");
        if (capped) {
            check_eq(capped->available, (10ull << 30) - 8192000ull * 1024, "sampler: the cap less the usage");
            check_eq(capped->limit, 10ull << 30, "sampler: the cap is the limit");
        }
        // the cap is set once at load and read from every thread: one inline variable, set here, read back
        const uint64_t saved_limit = strata::core::memory_limit_bytes();
        strata::core::set_memory_limit_bytes(256ull << 20);
        check_eq(strata::core::memory_limit_bytes(), 256ull << 20, "sampler: the cap is one for the program");
        strata::core::set_memory_limit_bytes(saved_limit);
        // the machine's own files: the host's telemetry and give-way read them through the header
        auto real = strata::core::sample_host_memory();
        check(real.has_value() && real->available > 0, "sampler: the machine's own RAM samples");
        auto avail = strata::core::available_host_bytes();
        check(avail.has_value() && *avail > 0, "sampler: available_host_bytes reads");
    }

    // the host's read-path checkpoints are the Store's (step 2 cut read_run.cpp's checkpoint path - the five
    // read-beat accessors moved to read_beats.cpp, so the host's link no longer carries the checkpoint
    // machinery): the root checkpoint the read pipeline used to save (#26's) is the Store's shared opening -
    // saved at the prompt's root, found by a continuation, mounted into a new record whole
    {
        Rig r;
        std::string err;
        saguaro::conv::Record* a = r.store->create(1, err);
        check(a != nullptr, "roots: the conversation is created");
        if (a == nullptr) return 1;
        const int64_t used = 64;
        check(r.store->ensure_cells(*a, used, err), "roots: the parts grow");
        a->fed.assign((size_t) used, 7);
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], a->views[i], used, (int) i);
            want.push_back(live_bytes(r.spec.state[i], a->views[i], used));
        }
        g_err.clear();
        check(r.store->save_root(*a, err), "roots: the state at the prompt's root is kept");
        g_err.clear();
        std::vector<int32_t> prompt((size_t) used + 8, 7);   // the root's tokens, then eight more
        saguaro::conv::Record* root = r.store->find_root(prompt);
        check(root != nullptr && root->root, "roots: the continuation finds the root");
        if (root == nullptr) return 1;
        saguaro::conv::Record* b = r.store->create(2, err);
        check(b != nullptr, "roots: the new conversation is created");
        if (b == nullptr) return 1;
        err.clear();
        check(r.store->mount_root(*b, *root, err), "roots: the opening mounts");
        g_err = err;
        g_err.clear();
        check_eq(b->fed.size(), (uint64_t) used, "roots: it stands at the root's tokens");
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(live_bytes(r.spec.state[i], b->views[i], used) == want[i], "roots: every part is the root's, whole");
    }

    // plan item 3, the host's own earlier format: a whole file (SGCV00, append off) is read once by a
    // store whose setting is the appending format - the chat comes back whole - and written new at the
    // next save: carried over into the current format (as store_test's old_format case pins the mechanism,
    // on the family's parts here)
    {
        Rig r(true, true, 4096, 16, true, "", [](saguaro::conv::StoreConfig& sc) { sc.append = false; });
        std::string err;
        saguaro::conv::Record* rec = r.store->create(1, err);
        check(rec != nullptr, "whole: the conversation is created");
        if (rec == nullptr) return 1;
        const int64_t used = 64;
        check(r.store->ensure_cells(*rec, used, err), "whole: the parts grow");
        rec->fed.assign((size_t) used, 7);
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_pattern(r.spec.state[i], rec->views[i], used, 3);
            want.push_back(live_bytes(r.spec.state[i], rec->views[i], used));
        }
        g_err.clear();
        check(r.store->save(*rec, err), "whole: the chat saves");
        g_err.clear();
        r.store->wait_io();
        check(head_bytes(rec->file, 6) == "SGCV00", "whole: the save is a whole file of the earlier format");
        // a new store - the appending format's setting - reads it once: the chat comes back whole
        std::vector<std::vector<uint8_t>> want2;
        {   // (ended before the next start: the replaced file goes only when the new one is on the disk)
            Rig r2(true, true, 4096, 16, false, r.dir);
            check_eq(r2.loaded_, 1, "whole: the restart loads the one saved conversation");
            if (r2.loaded_ == 1) {
                saguaro::conv::Record& loaded = *r2.store->records()[0];
                loaded.busy = true;
                err.clear();
                check(r2.store->make_resident(loaded, err), "whole: the chat is read once and comes back");
                g_err = err;
                g_err.clear();
                loaded.busy = false;
                check_eq(loaded.fed.size(), (uint64_t) used, "whole: it holds its tokens");
                for (size_t i = 0; i < r2.spec.state.size(); ++i)
                    check(live_bytes(r2.spec.state[i], loaded.views[i], used) == want[i], "whole: every part is whole (G4)");
                // ... and the next save writes the current format: the chat is carried over
                loaded.fed.assign((size_t) used + 8, 7);
                check(r2.store->ensure_cells(loaded, used + 8, err), "whole: the chat grows");
                for (size_t i = 0; i < r2.spec.state.size(); ++i) {
                    write_pattern(r2.spec.state[i], loaded.views[i], used + 8, 4);
                    want2.push_back(live_bytes(r2.spec.state[i], loaded.views[i], used + 8));
                }
                loaded.dirty = true;
                err.clear();
                check(r2.store->save(loaded, err), "whole: it saves again");
                g_err = err;
                g_err.clear();
                r2.store->wait_io();
                check(head_bytes(loaded.file, 8) == "SGCVLOG1", "whole: the new save is the appending format - carried over");
            }
        }
        // and the carried-over chat reads back whole from the new format
        Rig r3(true, true, 4096, 16, false, r.dir);
        check_eq(r3.loaded_, 1, "whole: the restart loads it again");
        if (r3.loaded_ == 1) {
            saguaro::conv::Record& loaded = *r3.store->records()[0];
            loaded.busy = true;
            err.clear();
            check(r3.store->make_resident(loaded, err), "whole: the carried-over chat comes back");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            check_eq(loaded.fed.size(), (uint64_t) used + 8, "whole: it holds the grown tokens");
            for (size_t i = 0; i < r3.spec.state.size(); ++i)
                check(live_bytes(r3.spec.state[i], loaded.views[i], used + 8) == want2[i], "whole: every part is whole after the carry-over");
        }
    }

    // plan item 3, the older program's files (saguaro-qfn's .sessionlog / .session): not this store's to
    // read - the older program reads them once and carries them over, as today (it keeps the engine's
    // session files to S10; session_log_test and conversation_file_test pin that reading, unchanged) - the
    // host's side: they are not indexed, a save leaves them alone, and the folder's disk management counts
    // them, drops them by age and leaves them first for room
    {
        static int seq6 = 0;
        const std::string dir =
            (fs::temp_directory_path() / ("qfn_store_test_old_" + std::to_string((long) ::getpid()) + "_" + std::to_string(seq6++))).string();
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
        struct Guard {
            std::string d;
            ~Guard() { std::error_code e; fs::remove_all(d, e); }
        } g{dir};
        // the older program's chat, saved in its own format (the bytes are nobody's to read here)
        Rig a(true, true, 4096, 16, false, dir);
        std::string err;
        saguaro::conv::Record* rec = a.store->create(1, err);
        check(rec != nullptr, "old files: the conversation is created");
        if (rec == nullptr) return 1;
        const int64_t used = 64;
        check(a.store->ensure_cells(*rec, used, err), "old files: the parts grow");
        rec->fed.assign((size_t) used, 7);
        std::vector<std::vector<uint8_t>> want;
        for (size_t i = 0; i < a.spec.state.size(); ++i) {
            write_pattern(a.spec.state[i], rec->views[i], used, (int) i);
            want.push_back(live_bytes(a.spec.state[i], rec->views[i], used));
        }
        g_err.clear();
        check(a.store->save(*rec, err), "old files: the chat saves");
        g_err.clear();
        a.store->wait_io();
        const std::string sgv = rec->file;
        const uint64_t sgv_size = fs::file_size(sgv, ec);
        check(sgv_size > 0, "old files: the Store's file is there");
        // the older program's two files beside it: one recent, one aged past old_days
        const std::string log_file = dir + "/chat.sessionlog", whole_file = dir + "/old.session";
        { std::ofstream f(log_file, std::ios::binary); f << "not a store file"; }
        { std::ofstream f(whole_file, std::ios::binary); f << "nor this"; }
        fs::last_write_time(whole_file, fs::file_time_type::clock::now() - std::chrono::hours(24 * 30), ec);
        // a second store: the older folder named, a cap the Store's file plus the recent old file exceeds
        Rig b(true, true, 4096, 16, false, dir, [&](saguaro::conv::StoreConfig& sc) {
            sc.old_dir = dir;
            sc.old_days = 7;
            sc.dir_cap = sgv_size + 1;
            sc.dir_keep_free = 0;
            sc.disk_free = [] { return 1ull << 40; };
        });
        check_eq(b.loaded_, 1, "old files: the Store indexes its own file and none of theirs");
        check(!fs::exists(whole_file, ec), "old files: the aged one left at the folder's open (old_days)");
        // the folder makes room: the recent old file leaves first (the Store's own file stays)
        err.clear();
        check(b.store->start_room(err), "old files: the folder makes room");
        g_err = err;
        g_err.clear();
        check(!fs::exists(log_file, ec), "old files: the recent one left first for room");
        check(fs::exists(sgv, ec), "old files: the Store's own file stays");
        check_eq(b.store->records().size(), 1, "old files: the chat is still the store's");
        if (b.store->records().size() == 1) {
            saguaro::conv::Record& loaded = *b.store->records()[0];
            loaded.busy = true;
            err.clear();
            check(b.store->make_resident(loaded, err), "old files: the chat still comes back");
            g_err = err;
            g_err.clear();
            loaded.busy = false;
            for (size_t i = 0; i < b.spec.state.size(); ++i)
                check(live_bytes(b.spec.state[i], loaded.views[i], used) == want[i], "old files: every part whole - the disk management touched nothing of the chat's");
        }
    }

    // ---- qfn-kv-145: the engine's K/V growth driver is gone from the host; the Store's window carries the chat ----
    // The wire cut (step 2): models/qfn/qfn_kv_room.cpp - KvRoom, --kv-grow's driver, the engine's own K/V
    // growth (the K/V pools hold physical memory only for the cells the requests reach, the expert cache's
    // slots giving the room) - left saguaro-model's inputs: its only caller was generate.cpp's main()
    // (generate.cpp:997), which the host does not compile.  The host's K/V is runtime/conv's Store's, and these
    // cases pin the same behaviour through it on the family's own parts: a chat grows past the window and its
    // older cells stream to the host tier (a chat that does not fit on the card), growth crosses the regions'
    // segment borders byte-whole, the window moves and holds every position, and a context not in use costs
    // nothing.  The parts the window slides are the family's K/V pair in the shape qfn_spec.hpp:110 names for
    // it (Tier::both); the family's bind() declares them Tier::host today (describe_config: "ours is the
    // streaming one, not the store's") - the flip makes the shape the design names; the store's window is
    // seat-independent (store.cpp's window rule over whatever per-cell Tier::both parts it is given).
    {
        const auto flip = [](sm::ModelSpec& s) {
            for (sm::StatePart& p : s.state)
                if (p.name == "kv_q8" || p.name == "kv_scale") p.tiers = sm::Tier::both;
        };
        constexpr int64_t kWindow = 64;
        Rig r(false, true, 4096, 16, true, "",
              [&](saguaro::conv::StoreConfig& sc) {
                  sc.window_cells = kWindow;
                  sc.host_step_cells = 32;
              },
              flip);
        std::string err;
        saguaro::conv::Record* rec = r.store->create(0, err);
        check(rec != nullptr, "window: the conversation is created");
        if (!rec) return 1;
        // the fixed parts are written once (they never grow); the per-cell ones grow cell by cell below
        std::vector<std::pair<size_t, std::vector<uint8_t>>> want_fixed;
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            if (per_cell(r.spec.state[i])) continue;
            write_pattern(r.spec.state[i], rec->views[i], 0, (int) i);
            want_fixed.emplace_back(i, live_bytes(r.spec.state[i], rec->views[i], 0));
        }
        int64_t written = 0;
        const int64_t sizes[] = {20, 40, 100, 200, 500, 1000};
        for (const int64_t n : sizes) {
            err.clear();
            const bool grew = r.store->ensure_cells(*rec, n, err);
            g_err = err;
            check(grew, "window: the parts grow");
            g_err.clear();
            // the new cells only: the ones already written must have survived the growth's reallocations
            // (the host seat moves regions when they grow - part_memory.hpp's range rule: null, so every
            // growth is a fresh region and a copy - a segment border)
            for (size_t i = 0; i < r.spec.state.size(); ++i)
                write_positions(r.spec.state[i], rec->views[i], written, n, (int) i);
            for (size_t i = 0; i < r.spec.state.size(); ++i) {
                const bool whole = positions_match(r.spec.state[i], rec->views[i], 0, n, (int) i);
                check(whole, "window: every position whole after the growth");
                if (!per_cell(r.spec.state[i])) {
                    for (const auto& [fi, wb] : want_fixed)
                        if (fi == i) check(live_bytes(r.spec.state[i], rec->views[i], 0) == wb, "window: the fixed parts never moved");
                }
                if (r.spec.state[i].tiers == sm::Tier::both)
                    check(rec->views[i].vram.cells <= kWindow, "window: the K/V's VRAM region stays at the window");
            }
            written = n;
        }
        check(rec->cells >= 1000, "window: the chat grew to the context's cells");
        // the older cells streamed to the host tier: the chat that does not fit on the card
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (r.spec.state[i].tiers == sm::Tier::both)
                check(rec->views[i].split > 0 && rec->views[i].host.cells > 0, "window: the K/V's older cells left the card for RAM");
    }

    // ---- qfn-kv-145: the window moves - up and down at the quiet point, and back to a rewind ----------------
    {
        const auto flip = [](sm::ModelSpec& s) {
            for (sm::StatePart& p : s.state)
                if (p.name == "kv_q8" || p.name == "kv_scale") p.tiers = sm::Tier::both;
        };
        Rig r(false, true, 4096, 16, true, "",
              [&](saguaro::conv::StoreConfig& sc) {
                  sc.window_cells = 64;
                  sc.host_step_cells = 32;
              },
              flip);
        std::string err;
        saguaro::conv::Record* rec = r.store->create(0, err);
        check(rec != nullptr, "moving window: the conversation is created");
        if (!rec) return 1;
        size_t kv = 0;
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            if (r.spec.state[i].name == "kv_q8") kv = i;
        err.clear();
        check(r.store->ensure_cells(*rec, 500, err), "moving window: the chat grows past the window");
        g_err = err;
        g_err.clear();
        rec->fed.assign(500, 7);
        for (size_t i = 0; i < r.spec.state.size(); ++i) {
            write_positions(r.spec.state[i], rec->views[i], 0, 500, (int) i);
            check(positions_match(r.spec.state[i], rec->views[i], 0, 500, (int) i), "moving window: every position whole at 500");
        }
        const int64_t split0 = rec->views[kv].split, cells0 = rec->views[kv].vram.cells;
        check(split0 > 0, "moving window: the K/V's older cells left the card for RAM");
        // the window grows (the host's quiet point, SAGUARO_HOST_WINDOW_GROWS): cells come back from the host
        // tier into the larger VRAM region, the record's held positions conserved
        err.clear();
        check(r.store->resize_window(256, err), "moving window: the window grows");
        g_err = err;
        g_err.clear();
        check(rec->views[kv].split < split0 && rec->views[kv].vram.cells > cells0, "moving window: the split came down and the VRAM region up");
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(positions_match(r.spec.state[i], rec->views[i], 0, 500, (int) i), "moving window: every position held through the grow");
        // the window shrinks: the oldest cells go back to the host tier, the VRAM given back
        const int64_t split1 = rec->views[kv].split, cells1 = rec->views[kv].vram.cells;
        err.clear();
        check(r.store->resize_window(32, err), "moving window: the window shrinks");
        g_err = err;
        g_err.clear();
        check(rec->views[kv].split > split1 && rec->views[kv].vram.cells < cells1, "moving window: the split went up and the VRAM region down");
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(positions_match(r.spec.state[i], rec->views[i], 0, 500, (int) i), "moving window: every position held through the shrink");
        // a rewind (a shorter match or a checkpoint restore): the next write at `pos` lands in VRAM again -
        // the window's cells before it come back from the host tier; the cells at or past `pos` are stale
        // (the chat goes on from there), as unslide's rule says
        const int64_t split2 = rec->views[kv].split;
        err.clear();
        check(r.store->unslide(*rec, 300, err), "moving window: the unslide to the rewind");
        g_err = err;
        g_err.clear();
        check(rec->views[kv].split < split2, "moving window: the window came back down to the rewind");
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(positions_match(r.spec.state[i], rec->views[i], 0, 300, (int) i), "moving window: every position whole to the rewind");
    }

    // ---- qfn-kv-145: a context not in use costs nothing ------------------------------------------------------
    {
        Rig r(false, false, 4096, 16, true, "", [](saguaro::conv::StoreConfig& sc) { sc.resident = 1; });
        std::string err;
        saguaro::conv::Record* a = r.store->create(0, err);
        saguaro::conv::Record* b = r.store->create(0, err);
        check(a != nullptr && b != nullptr, "idle: two conversations");
        if (!a || !b) return 1;
        for (saguaro::conv::Record* x : {a, b}) {
            err.clear();
            check(r.store->ensure_cells(*x, 200, err), "idle: the parts grow");
            g_err = err;
            g_err.clear();
            x->fed.assign(200, 7);
            for (size_t i = 0; i < r.spec.state.size(); ++i) write_positions(r.spec.state[i], x->views[i], 0, 200, (int) i);
        }
        std::vector<std::vector<uint8_t>> want_b;
        for (size_t i = 0; i < r.spec.state.size(); ++i) want_b.push_back(live_bytes(r.spec.state[i], b->views[i], 200));
        r.store->touch(*a);   // a is the recent one; b is the least recently used
        r.store->settle();
        check(b->tier == saguaro::conv::Tier::host, "idle: the one not in use leaves the card");
        check_eq(r.store->device_bytes(*b), 0, "idle: a context not in use costs nothing");
        check(a->tier == saguaro::conv::Tier::device, "idle: the one in use stays on the card");
        // its bytes stay in RAM: it comes back whole
        err.clear();
        check(r.store->make_resident(*b, err), "idle: it comes back");
        g_err = err;
        g_err.clear();
        for (size_t i = 0; i < r.spec.state.size(); ++i)
            check(live_bytes(r.spec.state[i], b->views[i], 200) == want_b[i], "idle: every part whole after the park");
    }

    if (failures != 0) {
        std::fprintf(stderr, "qfn_store_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qfn_store_test: OK\n");
    return 0;
}