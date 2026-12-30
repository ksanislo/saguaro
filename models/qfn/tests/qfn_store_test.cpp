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
//   g++ -std=c++20 -O2 -I models -I include -I engines/qfn/include -I runtime/mem/include
//       -I runtime/exec/include -I runtime/sample/include -I runtime/conv/include
//       models/qfn/tests/qfn_store_test.cpp runtime/conv/src/store.cpp
//       runtime/mem/src/part_memory_host.cpp -o qfn_store_test
// (registered as a ctest target too - models/qfn/CMakeLists.txt's MAYA_BUILD_TESTS block, qfn_store_test.)
#include "qfn/qfn_spec.hpp"

#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"
#include "saguaro/model/model.hpp"

#include "saguaro_qfn/core/geometry.hpp"

#include <unistd.h>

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
    explicit Rig(bool in_place = false, bool streamed = false, int64_t max_cells = 4096, int64_t initial_cells = 16, bool fresh = true,
                 std::string dir = "", std::function<void(saguaro::conv::StoreConfig&)> set = {})
        : mem(in_place ? std::make_unique<InPlace>() : saguaro::mem::make_host_part_memory()), spec(qfn_spec(streamed)), fresh_(fresh) {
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

    if (failures != 0) {
        std::fprintf(stderr, "qfn_store_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qfn_store_test: OK\n");
    return 0;
}