// src/qwen35/q36_session_test.cpp - the q36 engine's saved-conversation log (strata/qwen35/session_log.hpp) on the CPU:
// a base record and turns appended (one that truncates to a restore point first), read back = the state the engine
// would hold; a torn append is ignored; another model / layout is refused; the folder index; the identity rule a
// prompt continues a held conversation by; a payload cut to a restore point.  No GPU, no model.  Writes under
// scratch/q36_session_test/ (or $TMPDIR).
#include "strata/qwen35/session_cache.hpp"
#include "strata/qwen35/session_folder.hpp"
#include "strata/qwen35/session_log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <random>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace S = strata::qwen35::sess;

static int g_fail = 0, g_checks = 0;
#define EXPECT(cond, msg)                                                          \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);   \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

// A toy engine state with the q36 shapes in small: a GDN layer (conv + recurrent: fixed), an attention layer laid out
// per KV head (2 rows of K cells), an indexer's raw keys (1 row), its pooled blocks (one unit per 4 cells), a split's
// second card (part 1) holding a fixed block and a K run, the MTP seed (fixed).
static std::vector<S::Seg> toy_segs() {
    std::vector<S::Seg> v;
    v.push_back({0, 0, 0, 1, 24, 1});    // conv
    v.push_back({0, 0, 1, 1, 64, 1});    // S
    v.push_back({1, 0, 10, 2, 8, 1});    // K, 2 heads
    v.push_back({1, 0, 11, 2, 8, 1});    // V
    v.push_back({1, 0, 12, 1, 4, 1});    // indexer raw keys
    v.push_back({1, 0, 13, 1, 4, 4});    // pooled blocks
    v.push_back({0, 1, 20, 1, 16, 1});   // part 1: a GDN block
    v.push_back({1, 1, 21, 2, 8, 1});    // part 1: K run
    v.push_back({0, 0, 1000, 1, 12, 1}); // hlast
    return v;
}

// The "device" the test writes to: per segment and row, a byte per cell-unit derived from (seg, row, unit, version)
struct Toy {
    std::vector<S::Seg> segs = toy_segs();
    std::vector<std::vector<std::vector<uint8_t>>> run;   // [seg][row] bytes over units
    std::vector<std::vector<uint8_t>> fixed;
    std::vector<int32_t> tokens;
    int64_t pos = 0;
    Toy() {
        run.resize(segs.size());
        fixed.resize(segs.size());
        for (size_t i = 0; i < segs.size(); ++i) {
            run[i].resize(segs[i].rows);
            if (segs[i].kind == 0) fixed[i].assign((size_t) (segs[i].rows * segs[i].unit), 0);
        }
    }
    void feed(const std::vector<int32_t>& t, uint8_t salt) {   // cells [pos, pos + n) written, the fixed blocks changed
        for (int32_t x : t) tokens.push_back(x);
        const int64_t np = pos + (int64_t) t.size();
        for (size_t i = 0; i < segs.size(); ++i) {
            const S::Seg& g = segs[i];
            if (g.kind == 0) {
                for (auto& b : fixed[i]) b = (uint8_t) (b * 31 + salt + i);
                continue;
            }
            const uint64_t u0 = S::seg_units(g, pos), u1 = S::seg_units(g, np);
            for (uint32_t r = 0; r < g.rows; ++r) {
                run[i][r].resize((size_t) (u0 * g.unit));
                for (uint64_t u = u0; u < u1; ++u)
                    for (uint64_t k = 0; k < g.unit; ++k)
                        run[i][r].push_back((uint8_t) (u * 7 + k + r * 3 + i * 11 + salt));
            }
        }
        pos = np;
    }
    void cut(int64_t p, const std::vector<uint8_t>& small) {   // back to restore point p
        tokens.resize((size_t) p);
        size_t off = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            const S::Seg& g = segs[i];
            if (g.kind == 0) {
                fixed[i].assign(small.begin() + (long) off, small.begin() + (long) (off + g.rows * g.unit));
                off += (size_t) (g.rows * g.unit);
            } else {
                for (auto& v : run[i]) v.resize((size_t) (S::seg_units(g, p) * g.unit));
            }
        }
        pos = p;
    }
    std::vector<uint8_t> payload(int64_t lo, int64_t hi) const {
        std::vector<uint8_t> o;
        for (size_t i = 0; i < segs.size(); ++i) {
            const S::Seg& g = segs[i];
            if (g.kind == 0) { o.insert(o.end(), fixed[i].begin(), fixed[i].end()); continue; }
            const uint64_t u0 = S::seg_units(g, lo), u1 = S::seg_units(g, hi);
            for (uint32_t r = 0; r < g.rows; ++r)
                o.insert(o.end(), run[i][r].begin() + (long) (u0 * g.unit), run[i][r].begin() + (long) (u1 * g.unit));
        }
        return o;
    }
    std::vector<uint8_t> small() const {
        std::vector<uint8_t> o;
        for (size_t i = 0; i < segs.size(); ++i)
            if (segs[i].kind == 0) o.insert(o.end(), fixed[i].begin(), fixed[i].end());
        return o;
    }
    S::Point point() const {
        S::Point p;
        p.pos = pos;
        p.rdelta = 3;
        p.ple = {tokens.empty() ? 0 : tokens.back()};
        p.small = small();
        return p;
    }
    S::Snap snap(const std::vector<S::Point>& pts) const {
        S::Snap s;
        s.tokens = tokens;
        s.pos = pos;
        s.rdelta = 5;
        s.ple = {1, 2};
        { const auto pl = payload(0, pos); s.data.assign(pl.begin(), pl.end()); }
        s.points = pts;
        return s;
    }
};

template <class A, class B>
static bool same(const A& a, const B& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

static std::vector<int32_t> seq(int n, int start) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(start + i);
    return v;
}

static std::string scratch() {
    std::string d = "scratch/q36_session_test";
#if !defined(_WIN32)
    ::mkdir("scratch", 0755);
    if (::mkdir(d.c_str(), 0755) != 0) {
        struct stat st {};
        if (::stat(d.c_str(), &st) != 0) {
            const char* t = std::getenv("TMPDIR");
            d = std::string(t ? t : "/tmp") + "/q36_session_test";
            ::mkdir(d.c_str(), 0755);
        }
    }
#endif
    return d;
}

static S::Record turn_of(const Toy& t, int64_t base, const std::vector<S::Point>& pts, std::vector<uint8_t>& keep) {
    S::Record r;
    r.kind = S::kTurn;
    r.pos = t.pos;
    r.base_pos = base;
    r.rdelta = 5;
    r.ple = {1, 2};
    r.tokens.assign(t.tokens.begin() + base, t.tokens.end());
    r.points = pts;
    keep = t.payload(base, t.pos);
    r.data = keep.data();
    r.data_bytes = keep.size();
    return r;
}

static void test_layout() {
    const auto segs = toy_segs();
    EXPECT(S::seg_units(segs[5], 11) == 2, "a pooled block run counts whole blocks only");
    EXPECT(S::seg_bytes(segs[2], 3, 7) == 2 * 4 * 8, "a run over [lo, hi): rows x units x unit");
    EXPECT(S::seg_bytes(segs[0], 3, 7) == 24, "a fixed block whole in any range");
    EXPECT(S::payload_bytes(segs, 0, 0) == S::fixed_bytes(segs), "an empty range is the fixed blocks");
    Toy t;
    t.feed(seq(13, 100), 1);
    const auto full = t.payload(0, 13);
    EXPECT(full.size() == S::payload_bytes(segs, 0, 13), "the toy payload matches the layout");
    const auto cut = S::cut_payload(segs, full, 13, 8);
    Toy u;
    u.feed(seq(13, 100), 1);
    u.cut(8, u.small());
    EXPECT(cut == u.payload(0, 8), "a payload cut to a restore point = the runs' first units, the fixed blocks kept");
    EXPECT(S::seg_offset(segs, 3, 0, 13, 1, 2) == S::seg_bytes(segs[0], 0, 13) + S::seg_bytes(segs[1], 0, 13) +
                                                      S::seg_bytes(segs[2], 0, 13) + 13 * 8 + 2 * 8,
           "segment offsets: earlier segments, then rows, then units");
}

static void test_log_roundtrip(const std::string& dir) {
    const S::Identity id{0x1111, 0x2222};
    const auto segs = toy_segs();
    const std::string path = dir + "/conv.q36log";
    std::remove(path.c_str());
    Toy t;
    t.feed(seq(20, 1000), 1);                 // turn 1's prompt up to its boundary
    const S::Point p20 = t.point();
    t.feed(seq(9, 2000), 2);                  // the rest of the prompt and the answer
    uint64_t bytes = 0;
    std::string err;
    EXPECT(S::write_base(path, id, segs, t.snap({p20}), bytes, err), "a base record writes");
    S::Index ix;
    EXPECT(S::scan(path, id, segs, ix, err), "the base scans");
    EXPECT(ix.pos == 29 && ix.tokens == t.tokens && ix.points == std::vector<int64_t>{20} && ix.end == bytes,
           "the index: tokens, position, points, the end");
    // turn 2 goes on from the end
    t.feed(seq(7, 3000), 3);
    std::vector<uint8_t> keep;
    uint64_t end = ix.end;
    EXPECT(S::append_turn(path, id, segs, turn_of(t, 29, {}, keep), end, err), "a turn appends");
    // turn 3 goes on from restore point 20 (the reply was rendered otherwise): truncate, a new point at 30
    t.cut(20, p20.small);
    t.feed(seq(10, 4000), 4);
    const S::Point p30 = t.point();
    t.feed(seq(6, 5000), 5);
    EXPECT(S::append_turn(path, id, segs, turn_of(t, 20, {p30}, keep), end, err), "a truncating turn appends");
    S::Snap back;
    uint64_t e2 = 0;
    int nrec = 0;
    EXPECT(S::read(path, id, segs, back, err, {}, &e2, &nrec), "the log reads back");
    EXPECT(nrec == 3 && e2 == end, "three records, the end where the writer left it");
    EXPECT(back.pos == t.pos && back.tokens == t.tokens, "replayed tokens and position");
    EXPECT(same(back.data, t.payload(0, t.pos)), "replayed state = the state the engine held");
    EXPECT(back.points.size() == 2 && back.points[0].pos == 20 && back.points[1].pos == 30, "points: kept 20, new 30");
    EXPECT(back.points[0].small == p20.small && back.points[1].small == p30.small, "the points' fixed blocks");
    // a torn append: half a record past the end is ignored, the state is the last whole one
    {
        Toy t2 = t;
        t2.feed(seq(4, 6000), 6);
        std::vector<uint8_t> k2;
        uint64_t e3 = end;
        const std::string torn = dir + "/torn.q36log";
        std::remove(torn.c_str());
        uint64_t b0 = 0;
        S::write_base(torn, id, segs, t.snap(back.points), b0, err);
        e3 = b0;
        S::append_turn(torn, id, segs, turn_of(t2, t.pos, {}, k2), e3, err);
        std::FILE* f = std::fopen(torn.c_str(), "r+b");
        if (f) {
            Q36L_TRUNC(f, b0 + (e3 - b0) / 2);
            std::fclose(f);
        }
        S::Snap tb;
        int nr = 0;
        EXPECT(S::read(torn, id, segs, tb, err, {}, nullptr, &nr), "a torn log still reads");
        EXPECT(nr == 1 && tb.pos == t.pos && same(tb.data, t.payload(0, t.pos)), "the torn record ignored");
        S::Index ti;
        EXPECT(S::scan(torn, id, segs, ti, err) && ti.end == b0, "the index ends at the last whole record");
        uint64_t e4 = ti.end;
        EXPECT(S::append_turn(torn, id, segs, turn_of(t2, t.pos, {}, k2), e4, err), "an append after a tear cuts it first");
        S::Snap tc;
        EXPECT(S::read(torn, id, segs, tc, err) && tc.pos == t2.pos && same(tc.data, t2.payload(0, t2.pos)),
               "and reads back whole");
    }
    // refusals
    {
        S::Snap x;
        std::string e;
        bool foreign = false;
        S::Index xi;
        EXPECT(!S::read(path, S::Identity{0x1111, 0x3333}, segs, x, e), "another engine's file is refused");
        EXPECT(!S::scan(path, S::Identity{0x9999, 0x2222}, segs, xi, e, {}, &foreign) && foreign,
               "another model's file is foreign");
        auto segs2 = segs;
        segs2[2].unit = 4;   // (int8 K instead of fp32: another layout)
        EXPECT(!S::read(path, id, segs2, x, e), "another layout (K / V format) is refused");
        auto segs3 = segs;
        segs3.pop_back();
        EXPECT(!S::read(path, id, segs3, x, e), "another segment count (a split's parts) is refused");
        S::Limits lim;
        lim.max_tokens = 10;
        EXPECT(!S::read(path, id, segs, x, e, lim), "a conversation longer than the context is refused");
        const std::string junk = dir + "/junk.q36log";
        std::FILE* f = std::fopen(junk.c_str(), "wb");
        if (f) { std::fputs("not a log at all, not at all", f); std::fclose(f); }
        EXPECT(!S::read(junk, id, segs, x, e), "junk is refused");
    }
    // a base record whose payload does not match the layout is not written
    {
        S::Snap bad = t.snap({});
        bad.data.pop_back();
        uint64_t b = 0;
        std::string e;
        EXPECT(!S::write_base(dir + "/bad.q36log", id, segs, bad, b, e), "a wrong-sized state is not written");
    }
}

static void test_match() {
    const std::vector<int32_t> held = seq(30, 10);
    std::vector<S::Img> none;
    std::vector<int32_t> ids = seq(40, 10);
    EXPECT(S::best_place(held, none, 30, {12, 20}, ids, none) == 30, "the end when the prompt extends it");
    std::vector<int32_t> div = ids;
    div[25] = 9999;   // the reply was rendered otherwise from cell 25
    EXPECT(S::best_place(held, none, 30, {12, 20}, div, none) == 20, "else the highest point below the divergence");
    div[15] = 9999;
    EXPECT(S::best_place(held, none, 30, {12, 20}, div, none) == 12, "a lower point when that diverges too");
    div[3] = 9999;
    EXPECT(S::best_place(held, none, 30, {12, 20}, div, none) == 0, "nothing when the start diverges");
    std::vector<int32_t> same = seq(30, 10);
    EXPECT(S::best_place(held, none, 30, {12, 20}, same, none) == 20, "a prompt equal to the held run: a point (a token to read)");
    std::vector<S::Img> pic{{5, 10, 0xabc}};
    EXPECT(S::best_place(held, pic, 30, {}, ids, pic) == 30, "the same picture: continued");
    std::vector<S::Img> pic2{{5, 10, 0xabd}};
    EXPECT(S::best_place(held, pic, 30, {}, ids, pic2) == 0, "another picture: not continued");
    EXPECT(S::best_place(held, pic, 30, {12}, ids, pic) == 30 && !S::prefix_ok(held, pic, 12, ids, pic),
           "a point inside a picture is never a place");
    std::vector<S::Point> have(2);
    have[0].pos = 5; have[1].pos = 9;
    std::vector<S::Point> fresh(1);
    fresh[0].pos = 12;
    S::merge_points(have, 6, fresh);
    EXPECT(have.size() == 2 && have[0].pos == 5 && have[1].pos == 12, "points above a truncation go, new ones join");
    std::vector<S::Point> many(6);
    for (int i = 0; i < 6; ++i) many[(size_t) i].pos = 10 + i;
    std::vector<S::Point> none_p;
    S::merge_points(none_p, 0, many);
    EXPECT(none_p.size() == S::kMaxPoints && none_p.front().pos == 12, "the highest kMaxPoints points are kept");
}

static void test_folder(const std::string& root) {
    const std::string dir = root + "/folder";
#if !defined(_WIN32)
    ::mkdir(dir.c_str(), 0755);
    for (const char* n : {"/a.q36log", "/b.q36log", "/c.q36log"}) std::remove((dir + n).c_str());
#endif
    const S::Identity id{0x77, 0x88};
    auto make = [&](size_t files) {
        auto f = std::make_unique<S::Folder>();
        f->dir = dir;
        f->id = id;
        f->segs = toy_segs();
        f->max_files = files;
        return f;
    };
    // a conversation saved whole, then two turns appended (the second from its restore point)
    Toy t;
    t.feed(seq(20, 1000), 1);
    const S::Point p20 = t.point();
    t.feed(seq(9, 2000), 2);
    {
        auto f = make(8);
        f->open();
        S::Folder::Job j;
        j.kind = S::kBase;
        j.name = "a.q36log";
        j.snap = t.snap({p20});
        f->push(std::move(j));
        EXPECT(f->has("a.q36log", 29), "the index takes a queued save at once");
        t.cut(20, p20.small);
        t.feed(seq(12, 3000), 3);
        S::Folder::Job k;
        k.kind = S::kTurn;
        k.name = "a.q36log";
        k.rec = turn_of(t, 20, {}, k.data);
        k.rec.data = k.data.data();
        f->push(std::move(k));
        EXPECT(f->has("a.q36log", 32) && !f->has("a.q36log", 29), "a turn moves the index to its end");
        EXPECT(f->flush(30.0), "the writer lands every save");
        std::vector<int32_t> next = t.tokens;
        next.push_back(77);
        int64_t at = 0;
        EXPECT(f->best(next, {}, at) == "a.q36log" && at == 32, "a prompt that extends it finds its end");
        std::vector<int32_t> other = t.tokens;
        other[25] = 1;
        EXPECT(f->best(other, {}, at) == "a.q36log" && at == 20, "one that diverges later finds its restore point");
        f->stop(10.0);
    }
    // a restart: the folder's index from the files; the conversation read back whole
    {
        auto f = make(1);
        f->open();
        EXPECT(f->has("a.q36log", 32), "a restart indexes the saved conversation");
        S::Snap back;
        EXPECT(f->fetch("a.q36log", back) && same(back.data, t.payload(0, t.pos)) && back.tokens == t.tokens,
               "and reads it back as it was");
        // over its bounds (one file): a new conversation pushes the least recently used one out
        Toy u;
        u.feed(seq(5, 9000), 9);
        S::Folder::Job j;
        j.kind = S::kBase;
        j.name = "b.q36log";
        j.snap = u.snap({});
        f->push(std::move(j));
        f->flush(30.0);
        EXPECT(f->has("b.q36log", 5) && !f->has("a.q36log", 32), "the folder keeps its bounds (least recently used out)");
        // a turn of a file the folder let go: nothing to append to, nothing indexed
        S::Folder::Job k;
        k.kind = S::kTurn;
        k.name = "a.q36log";
        k.rec = turn_of(t, 20, {}, k.data);
        k.rec.data = k.data.data();
        f->push(std::move(k));
        f->flush(30.0);
        EXPECT(!f->has("a.q36log", 32), "a turn of a dropped file is not indexed");
        f->stop(10.0);
    }
}

// --conversation-cache-mib auto: the 251 GB box after the model loaded (159 GB available, 8 slots of 128K-token growth at
// ~16 KB a token), a small host, a host that does not say
static void test_park_budget() {
    const long long GiBm = 1024;
    const S::ParkBudget b = S::park_budget_auto(151634, 257000, 2560, 16300);
    EXPECT(b.floor_mib == 257000 / 16, "the floor is 1/16 of the RAM on a big host");
    EXPECT(b.mib > 70 * GiBm && b.mib < 85 * GiBm, "the 251 GB box parks ~78 GiB (was 8 GiB: two long conversations)");
    EXPECT(b.mib >= 18 * 4200, "eighteen 250K-token conversations (4.2 GB each) fit");
    EXPECT(b.mib + b.floor_mib + b.live_mib <= 151634, "the budget leaves the floor and the live growth free");
    const S::ParkBudget s = S::park_budget_auto(20000, 32000, 2560, 4000);
    EXPECT(s.floor_mib == 4096 && s.mib == (20000 - 4096 - 4000) / 3 * 2, "a 32 GB host: 4 GiB floor, 2/3 of the rest");
    const S::ParkBudget t = S::park_budget_auto(5000, 8000, 2560, 4000);
    EXPECT(t.mib == 512, "a host with no room to spare still keeps the cache on (512 MiB): the floor decides at a park");
    const S::ParkBudget o = S::park_budget_auto(80000, 100000, 20000, 0);
    EXPECT(o.floor_mib == 20000, "the operator's floor wins when larger");
    const S::ParkBudget u = S::park_budget_auto(-1, -1, 2560, 0);
    EXPECT(u.mib == 4096 && u.floor_mib == 4096, "a host that does not say its RAM: 4 GiB");
    EXPECT(!b.why().empty() && b.why().find("MiB available") != std::string::npos, "the log says what it came from");
}

// the folder's cap from the disk: auto, a fixed one under the disk, space freed while running
static void test_dir_cap() {
    const uint64_t G = 1000000000ull, GiB = 1ull << 30;
    // live 12-04: 1.9 TB disk, 185 GB free, 75 GB in the folder
    const S::DirCap a = S::dir_cap(0, true, 185 * G, 1900 * G, 75 * G);
    EXPECT(a.keep == 1900 * G / 20 && a.bytes == 185 * G + 75 * G - 1900 * G / 20, "auto: folder + free - 5 % of the disk");
    EXPECT(a.bytes > 64 * GiB * 2, "auto on the live box: well over the old fixed 64 GiB");
    const S::DirCap f = S::dir_cap(64 * GiB, true, 185 * G, 1900 * G, 75 * G);
    EXPECT(f.bytes == 64 * GiB, "--session-dir-gib under what the disk allows: as set");
    const S::DirCap g = S::dir_cap(500 * GiB, true, 185 * G, 1900 * G, 75 * G);
    EXPECT(g.keep == 19 * G && g.bytes == 185 * G + 75 * G - 19 * G, "--session-dir-gib over what the disk allows: the disk's, keeping only 1 % (at most 25 GB)");
    const S::DirCap big = S::dir_cap(9000 * GiB, true, 500 * G, 10000 * G, 0);
    EXPECT(big.keep == 25 * G, "a set size on a 10 TB disk keeps 25 GB free, not 1 %");
    const S::DirCap full = S::dir_cap(0, true, 2 * G, 100 * G, 0);
    EXPECT(full.bytes == 1ull << 30, "a full disk: 1 GiB at least");
    const S::DirCap nd = S::dir_cap(0, false, 0, 0, 0);
    EXPECT(nd.bytes == 64 * GiB && !nd.why().empty(), "no disk figures: the old default");
    EXPECT(a.why().find("free on disk") != std::string::npos, "the log says what it came from");
}

// the folder re-evaluates its cap at each eviction: a disk that frees space mid-run keeps more conversations
static void test_dir_cap_reeval(const std::string& root) {
    const std::string dir = root + "/capfolder";
#if !defined(_WIN32)
    ::mkdir(dir.c_str(), 0755);
    for (const char* n : {"/x1.q36log", "/x2.q36log", "/x3.q36log"}) std::remove((dir + n).c_str());
#endif
    std::atomic<uint64_t> free_b{0};
    auto f = std::make_unique<S::Folder>();
    f->dir = dir;
    f->id = {0x99, 0xaa};
    f->segs = toy_segs();
    f->cap_from_disk = true;
    f->max_files = 64;
    // a tiny "disk": the folder's own bytes count as room, so the room is free + folder; keep = 16 GiB
    f->disk_space = [&](uint64_t& fr, uint64_t& tot) {
        fr = free_b.load();
        tot = 100ull << 30;
        return true;
    };
    free_b = (16ull << 30) + (1ull << 30);   // room just over keep + the 1 GiB floor: cap = 1 GiB
    f->open();
    EXPECT(f->max_bytes == (1ull << 30), "the cap at open comes from the disk");
    free_b = 200ull << 30;                   // space freed while running
    Toy t;
    t.feed(seq(20, 1000), 1);
    S::Folder::Job j;
    j.kind = S::kBase;
    j.name = "x1.q36log";
    j.snap = t.snap({});
    f->push(std::move(j));
    f->flush(30.0);
    EXPECT(f->max_bytes > (150ull << 30), "the cap is re-evaluated at the next save: the freed space is used");
    f->stop(10.0);
}

// a restore read on a thread of its own: the windows go on while it reads; the bytes are the same as a read in line
static void test_beside(const std::string& root) {
    // a fake slow disk: 300 ms for the read
    std::atomic<int> windows{0};
    S::Beside<std::vector<int>> job([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return std::vector<int>{1, 2, 3};
    });
    const long long n = S::run_beside(job, [&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));   // a decode window
        ++windows;
        return true;
    });
    const std::vector<int> got = job.get();
    EXPECT(got == std::vector<int>({1, 2, 3}), "the result comes back whole");
    EXPECT(n == windows.load() && n >= 50, "the decode windows ran while the slow read went on (only its request waited)");
    // nothing to run (no slot decoding): it waits, and returns at once when the job is quick
    S::Beside<int> quick([] { return 7; });
    const long long m = S::run_beside(quick, [] { return false; });
    EXPECT(m == 0 && quick.get() == 7, "no windows to run: it just waits");
    // a real file read on the thread = the same Snap as on this one
    const std::string dir = root + "/beside";
#if !defined(_WIN32)
    ::mkdir(dir.c_str(), 0755);
#endif
    const S::Identity id{0x31, 0x32};
    Toy t;
    t.feed(seq(40, 500), 1);
    const S::Snap sn = t.snap({});
    uint64_t bytes = 0;
    std::string err;
    EXPECT(S::write_base(dir + "/b.q36log", id, t.segs, sn, bytes, err), "the file is written");
    S::Snap a, b;
    EXPECT(S::read(dir + "/b.q36log", id, t.segs, a, err), "read in line");
    S::Beside<bool> rd([&] { return S::read(dir + "/b.q36log", id, t.segs, b, err); });
    S::run_beside(rd, [] { return false; });
    EXPECT(rd.get() && a.data == b.data && a.tokens == b.tokens && a.pos == b.pos, "read beside = read in line, byte for byte");
}

// the payload buffer (no zeroing, its own huge-page mapping when large) and the copy on several threads: the same bytes
static void test_payload_copy() {
    const size_t n = ((size_t) 96 << 20) + 12345;   // over par_copy's 64 MiB and PayloadAlloc's 32 MiB
    std::vector<uint8_t> src(n);
    std::mt19937_64 r(7);
    for (size_t i = 0; i < n; i += 8) {
        const uint64_t v = r();
        std::memcpy(src.data() + i, &v, std::min<size_t>(8, n - i));
    }
    S::Payload dst;
    dst.resize(n);
    // two jobs of uneven size, the second one starting mid-way (the chunks of a spilled K/V copy)
    const size_t cut = ((size_t) 40 << 20) + 3;
    S::par_copy({{dst.data(), src.data(), cut}, {dst.data() + cut, src.data() + cut, n - cut}});
    EXPECT(same(dst, src), "par_copy: the same bytes as one memcpy");
    S::Payload small;
    small.resize(1000);
    S::par_copy({{small.data(), src.data(), 1000}});
    EXPECT(std::equal(small.begin(), small.end(), src.begin()), "par_copy under its threshold: one thread, the same bytes");
    S::Payload moved = std::move(dst);
    EXPECT(moved.size() == n && moved[n - 1] == src[n - 1], "a payload moves (a parked conversation) without a copy");
}

int main() {
    const std::string dir = scratch();
    test_layout();
    test_log_roundtrip(dir);
    test_match();
    test_folder(dir);
    test_park_budget();
    test_dir_cap();
    test_dir_cap_reeval(dir);
    test_beside(dir);
    test_payload_copy();
    if (g_fail) {
        std::printf("q36_session_test: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("q36_session_test: all %d checks passed\n", g_checks);
    return 0;
}
