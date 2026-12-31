// runtime/conv/tests/store_test.cpp - Store::settle's three limits (runtime/conv/src/store.cpp): the
// resident (device) count, the keep count / keep_bytes, and the saved-files count (four times keep).
// Each names the limit it hit, with its value and the present figure; what goes and when is unchanged.
// CPU only: a malloc-backed PartMemory and a fixed part, no GPU, no engine.
#include "saguaro/conv/file_hash.hpp"
#include "saguaro/conv/slot_grid.hpp"
#include "saguaro/conv/store.hpp"
#include "saguaro/mem/part_memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace saguaro;

static int fails = 0;
#define CHECK(c, ...)                                                          \
    do {                                                                       \
        if (!(c)) {                                                            \
            ++fails;                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c);  \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

namespace {

struct FakeMemory : mem::PartMemory {
    std::atomic<bool> fail_copy{false};   // (conv-crash-144: a seat whose copies fail on demand)
    void* alloc(int /*dev*/, size_t bytes) override { return std::calloc(bytes ? bytes : 1, 1); }
    void release(void* p, int /*dev*/) override { std::free(p); }
    bool copy(void* dst, int /*dst_dev*/, const void* src, int /*src_dev*/, size_t bytes) override {
        if (fail_copy.load()) return false;
        std::memcpy(dst, src, bytes);
        return true;
    }
    bool device_backed() const override { return false; }
    void mem_info(int /*dev*/, size_t* free_bytes, size_t* total_bytes) override { *free_bytes = 0; *total_bytes = 0; }
    const char* name() const override { return "fake"; }
};

model::ModelSpec spec() {
    model::ModelSpec s;
    s.info.family = "test";
    s.info.name = "store_test";
    model::StatePart p;
    p.name = "fixed";
    p.tiers = model::Tier::vram;
    p.fixed_bytes = 64;
    s.state.push_back(p);
    return s;
}

conv::StoreConfig cfg(const fs::path& dir, int resident, int keep) {
    conv::StoreConfig c;
    c.initial_cells = 16;
    c.max_cells = 64;
    c.resident = resident;
    c.keep = keep;
    c.identity = "store_test";
    if (!dir.empty()) c.dir = dir.string();
    return c;
}

std::vector<conv::Record*> make_records(conv::Store& st, int n) {
    std::vector<conv::Record*> out;
    for (int i = 0; i < n; ++i) {
        std::string err;
        conv::Record* r = st.create(i + 1, err);
        CHECK(r != nullptr, "create");
        if (!r) break;
        r->fed = {i + 1, 100 + i};   // (a distinct history: save() names the file by it)
        out.push_back(r);
    }
    return out;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Run `f` with stderr redirected to a file under `dir`, then hand back what was said.
template <class F>
std::string capture_stderr(const fs::path& dir, F f) {
#ifndef _WIN32
    const fs::path log = dir / "stderr.log";
    const int saved = ::dup(STDERR_FILENO);
    std::FILE* cap = std::fopen(log.string().c_str(), "w");
    if (saved < 0 || !cap) return "";
    ::dup2(::fileno(cap), STDERR_FILENO);
    f();
    std::fflush(stderr);
    ::dup2(saved, STDERR_FILENO);
    ::close(saved);
    std::fclose(cap);
    return read_file(log);
#else
    f();
    return "";
#endif
}

// The files are written beside the chats: a pass, its files, and the pass that sees them.
void settled(conv::Store& st) {
    st.settle();
    st.wait_io();
    st.settle();
}

bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// The recent split's stamped turn-ends: a fixed "now" (StoreConfig::clock), ages in seconds from it, and the
// compiled recent_s (120 s) named, so the exact bar is testable without a real clock moving.
using Clock = std::chrono::steady_clock;
const Clock::time_point kNow = Clock::time_point{} + std::chrono::seconds(10000);

conv::StoreConfig recent_cfg(const fs::path& dir, int resident, int keep, bool on) {
    conv::StoreConfig c = cfg(dir, resident, keep);
    c.recent_split = on;
    c.recent_s = saguaro::config::kRecentS;
    c.clock = [] { return kNow; };
    return c;
}

void stamp_age(conv::Record* r, int64_t age_s) { r->idle_at = kNow - std::chrono::seconds(age_s); }

// ---- restore points copied card by card while the first card is a chunk ahead: as with nothing under way; a half one never

void points_by_card(const fs::path& root) {
    model::ModelSpec s = spec();
    s.state.clear();
    for (int i = 0; i < 4; ++i) {
        model::StatePart p;
        p.name = "part" + std::to_string(i), p.fixed_bytes = (size_t) 200000 + (size_t) i * 64;
        p.tiers = i == 3 ? model::Tier::host : model::Tier::vram;
        s.state.push_back(p);
    }
    FakeMemory mem;
    conv::StoreConfig c = cfg(root / "cards", 4, 8);
    c.point_every = 100, c.part_dev = {0, 1, 0, -1}, c.keep_bytes = 1u << 30;
    uint64_t room = c.keep_bytes;
    c.host_free = [&] { return room; };
    conv::Store st(s, mem, c);
    std::string err;
    conv::Record *a = st.create(1, err), *b = st.create(2, err);
    CHECK(a && b && st.ensure_cells(*a, 1, err) && st.ensure_cells(*b, 1, err), "%s", err.c_str());
    const auto base = [&](conv::Record& r, size_t i) { return (uint8_t*) (i == 3 ? r.views[i].host.base : r.views[i].vram.base); };
    const auto put = [&](uint8_t* at, size_t i, int k) {
        for (size_t x = 0; x < s.state[i].fixed_bytes; ++x) at[x] = (uint8_t) ((x * 2654435761u + i * 977 + (size_t) k * 7919) >> 9);
    };
    for (int k = 1; k <= 5; ++k) {   // the pipe empty at every point
        b->fed.resize((size_t) k * 100, 1);
        for (size_t i = 0; i < 4; ++i) put(base(*b, i), i, k);
        CHECK(st.keep_point(*b, err), "%s", err.c_str());
    }
    std::list<conv::Point> ahead;
    for (int k = 1; k <= 5; ++k) ahead.push_back({k * 100, std::vector<std::vector<uint8_t>>(4)});
    std::atomic<int> first{0};
    std::thread other([&] {   // card 1, one chunk behind; it never gets to the last one
        auto q = ahead.begin();
        for (int k = 1; k <= 4; ++k, ++q) {
            while (first.load() <= k) std::this_thread::yield();
            put(base(*a, 1), 1, k);
            st.point_part(*a, 1, {}, *q);
            std::vector<uint8_t> h(s.state[3].fixed_bytes);
            put(h.data(), 3, k);
            st.point_part(*a, -1, h, *q);
        }
    });
    auto q = ahead.begin();
    for (int k = 1; k <= 5; ++k, ++q) {
        for (const size_t i : {0, 2}) put(base(*a, i), i, k);
        st.point_part(*a, 0, {}, *q);
        first.store(k);
    }
    first.store(6);
    other.join();
    a->fed.resize(600, 1);
    st.add_points(*a, ahead);
    CHECK(ahead.empty() && !a->points.empty() && a->points.back().pos == 400, "%zu points", a->points.size());
    for (const conv::Point& x : a->points) {
        const auto y = std::find_if(b->points.begin(), b->points.end(), [&](const conv::Point& p) { return p.pos == x.pos; });
        CHECK(y != b->points.end() && x.fixed == y->fixed, "the point at %d", (int) x.pos);
    }
    uint64_t one = 1;
    for (const model::StatePart& p : s.state) one += p.fixed_bytes;
    room = one * 5 / 2;
    CHECK(st.points_fit(*a) == 2, "%d", (int) st.points_fit(*a));
}

// ---- the growing file: K/V in runs over two tiers, a host-only part, a recurrent state, restore points

model::ModelSpec kv_spec() {
    model::ModelSpec s = spec();
    s.state[0].fixed_bytes = 300000;
    model::StatePart kv;
    kv.name = "kv", kv.tiers = model::Tier::both, kv.bytes_per_cell = 8192, kv.blocks = 2, kv.unit = 16;
    model::StatePart idx;
    idx.name = "idx", idx.tiers = model::Tier::host, idx.bytes_per_cell = 1024;
    s.state.push_back(kv), s.state.push_back(idx);
    return s;
}

conv::StoreConfig kv_cfg(const fs::path& dir) {
    conv::StoreConfig c = cfg(dir, 4, 8);
    c.initial_cells = 64, c.max_cells = 2048, c.window_cells = 256, c.host_step_cells = 64, c.point_every = 1, c.append_spare = 0;
    return c;
}

uint8_t mixed(uint64_t a, uint64_t b, uint64_t c) {
    uint64_t h = (a * 0x9E3779B97F4A7C15ull ^ b) * 0xC2B2AE3D27D4EB4Full ^ c;
    return (uint8_t) ((h * 0x165667B19E3779F9ull) >> 40);
}

// Every byte of the state the tokens make; `put` writes it, else it is compared.
bool state_of(const model::ModelSpec& s, conv::Record& r, int64_t from, bool put) {
    bool same = true;
    auto cell = [&](void* at, size_t n, uint64_t a, uint64_t b) {
        auto* p = static_cast<uint8_t*>(at);
        for (size_t x = 0; x < n; ++x)
            if (const uint8_t v = mixed(a, b, x); put) p[x] = v;
            else if (p[x] != v) return void(same = false);
    };
    uint64_t all = 7;
    for (const int32_t t : r.fed) all = all * 31 + (uint64_t) t;
    cell(r.views[0].vram.base, s.state[0].fixed_bytes, all, 0);
    for (size_t i = 1; i < s.state.size(); ++i) {
        const model::StatePart& p = s.state[i];
        const size_t rb = p.bytes_per_cell / (size_t) p.blocks;
        for (int k = 0; k < p.blocks; ++k)
            for (int64_t c = from; c < (int64_t) r.fed.size(); ++c) {
                const bool host = p.tiers == model::Tier::host || c < r.views[i].split;
                const model::PartRegion& reg = host ? r.views[i].host : r.views[i].vram;
                const int64_t at = host ? c : c - r.views[i].split;
                cell(static_cast<uint8_t*>(reg.base) + (size_t) (k * reg.stride() + at) * rb, rb, (uint64_t) r.fed[(size_t) c] * 4096 + (uint64_t) c, i * 16 + (size_t) k);
            }
    }
    return same;
}

void feed(const model::ModelSpec& s, conv::Store& st, conv::Record& r, int n, int32_t salt) {
    std::string err;
    for (int done = 0; done < n;) {   // (a piece at a time: no more than half the window)
        const int k = std::min(100, n - done);
        const auto from = (int64_t) r.fed.size();
        CHECK(st.ensure_cells(r, from + k, err), "%s", err.c_str());
        for (int i = 0; i < k; ++i) r.fed.push_back((int32_t) ((r.fed.size() * 7 + (size_t) salt) % 30000));
        state_of(s, r, from, true);
        done += k;
    }
    r.dirty = true;
}

// A replaced file goes only when the new one is on the disk itself, and nobody waits for that: here it is waited for.
void replaced_gone(const fs::path& dir) {
    for (int i = 0; i < 1000; ++i) {
        std::error_code ec;
        if (std::distance(fs::directory_iterator(dir, ec), fs::directory_iterator()) <= 1) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// The one chat of a folder, read by a new store: its length, or -1 when it is not what its tokens make.
int64_t back(const model::ModelSpec& s, mem::PartMemory& m, const conv::StoreConfig& c, std::vector<size_t>* points = nullptr) {
    replaced_gone(c.dir);
    conv::Store st(s, m, c);
    if (st.load_dir() != 1) return -2;
    conv::Record* r = st.records()[0];
    std::string err;
    while (r->tier == conv::Tier::file) {
        if (st.fetch(*r) == conv::IoState::failed) return -3;
        st.wait_io();
    }
    if (!st.make_resident(*r, err)) return -4;
    if (points)
        for (const conv::Point& q : r->points) points->push_back((size_t) q.pos);
    return state_of(s, *r, 0, false) ? (int64_t) r->fed.size() : -1;
}

// ---- points-gl-nc-144 step 2: no grid (point_every 0) - the checkpoint a continuation replaces stays as
// the ONE point a chat keeps: a third checkpoint replaces that one, the point survives a save, a match goes
// back to it, and a restore brings the state it was taken at.
void kept_point(const fs::path& root) {
    FakeMemory mem;
    const auto s = spec();
    conv::StoreConfig c = cfg(root / "kept_point", 4, 8);   // point_every stays 0: no grid
    fs::create_directories(c.dir);
    std::string err;
    conv::Store st(s, mem, c);
    conv::Record* r = st.create(1, err);
    CHECK(r != nullptr, "create");
    r->fed = {5, 6};
    CHECK(st.ensure_cells(*r, 16, err), "%s", err.c_str());
    state_of(s, *r, 0, true);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());   // the first request's reply start
    r->fed = {5, 6, 9, 9, 9, 9, 9, 9, 9, 9};
    state_of(s, *r, 2, true);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());   // the continuation's: the first one stays
    CHECK(r->points.size() == 1 && r->points[0].pos == 2, "%zu points", r->points.size());
    r->fed = {5, 6, 9, 9, 9, 9, 9, 9, 9, 9, 4, 4, 4, 4};
    state_of(s, *r, 10, true);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());   // a third: ONE point - the one before it
    CHECK(r->points.size() == 1 && r->points[0].pos == 10, "%zu points", r->points.size());
    CHECK(st.save(*r, err), "%s", err.c_str());
    std::vector<size_t> pts;
    CHECK(back(s, mem, c, &pts) == 14 && pts == std::vector<size_t>{10}, "the point survives the save: %zu",
          pts.size());
    const std::vector<int32_t> prompt = {5, 6, 9, 9, 9, 9, 9, 9, 9, 9, 7, 8};   // the next turn, a way on
    const conv::Match m = st.match(prompt, 0, {});
    CHECK(m.rec == r && m.reuse == 10 && m.from_ckpt, "the match goes back to the point: %lld", (long long) m.reuse);
    CHECK(st.restore_checkpoint(*r, err, 10), "%s", err.c_str());
    CHECK(r->fed.size() == 10 && r->ckpt_tokens.size() == 10 && r->points.empty(), "restored at 10");
    CHECK(state_of(s, *r, 0, false), "the state is the one the point was taken at");
}

// (points-gl-nc-144 step 2) RAM that cannot hold the point (points_fit < 1): as today - the replaced
// checkpoint goes, and the next turn reads the whole chat again.
void kept_point_ram_short(const fs::path& root) {
    FakeMemory mem;
    const auto s = spec();
    conv::StoreConfig c = cfg(root / "kept_point_short", 4, 8);
    c.keep_bytes = 1u << 30;
    c.host_free = [] { return (uint64_t) 32; };   // less than one 64 B fixed-part copy: points_fit < 1
    fs::create_directories(c.dir);
    std::string err;
    conv::Store st(s, mem, c);
    conv::Record* r = st.create(1, err);
    CHECK(r != nullptr && st.points_fit(*r) == 0, "the budget holds no point");
    r->fed = {5, 6};
    CHECK(st.ensure_cells(*r, 16, err), "%s", err.c_str());
    state_of(s, *r, 0, true);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());
    r->fed = {5, 6, 9, 9, 9, 9, 9, 9, 9, 9, 4, 4, 4, 4};
    state_of(s, *r, 2, true);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());   // the replacement: as today, the old one goes
    CHECK(r->points.empty(), "%zu points", r->points.size());
    const std::vector<int32_t> prompt = {5, 6, 9, 9, 9, 9, 9, 9, 9, 9, 7, 8};
    const conv::Match m = st.match(prompt, 0, {});
    CHECK(m.rec == nullptr && m.reuse == 0 && !m.from_ckpt, "the whole chat is read again: rec %p, reuse %lld",
          (void*) m.rec, (long long) m.reuse);
}

void write_file(const fs::path& p, const std::string& b) { std::ofstream(p, std::ios::binary | std::ios::trunc) << b; }

void growing_files(const fs::path& root) {
    FakeMemory mem;
    const auto s = kv_spec();
    std::string err;
    const fs::path d = root / "grow", cut = root / "cut";
    const conv::StoreConfig c = kv_cfg(d);
    auto one_file = [&](const fs::path& dir) {
        replaced_gone(dir);
        fs::path f;
        int n = 0;
        for (const auto& e : fs::directory_iterator(dir)) f = e.path(), ++n;
        CHECK(n == 1, "%d files", n);
        return f;
    };
    conv::Store st(s, mem, c);
    conv::Record* r = st.create(1, err);
    feed(s, st, *r, 900, 1);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());
    CHECK(st.save(*r, err), "%s", err.c_str());
    const uint64_t first = st.stats().save_bytes;
    CHECK(first > 900 * 9216 && back(s, mem, c) == 900, "the first save");
    CHECK(st.save(*r, err) && st.stats().save_bytes == first, "nothing new, nothing written");

    // a turn: what is new, and the state
    feed(s, st, *r, 30, 2);
    CHECK(st.checkpoint(*r, r->fed, err), "%s", err.c_str());
    feed(s, st, *r, 3, 3);
    const std::string one = read_file(one_file(d));
    CHECK(st.save(*r, err), "%s", err.c_str());
    const std::string two = read_file(one_file(d));
    const uint64_t turn = st.stats().save_bytes - first;
    std::vector<size_t> pts;
    CHECK(turn < first / 3, "a turn wrote %llu of %llu", (unsigned long long) turn, (unsigned long long) first);
    CHECK(back(s, mem, c, &pts) == 933 && pts == std::vector<size_t>{900}, "a turn's save");
    CHECK(two.size() > one.size() && two.compare(192, one.size() - 192, one, 192) == 0, "the first save's bytes are still there");

    // cut off at any byte: the save before it, or this one, and the chat goes on from it
    fs::create_directories(cut);
    const conv::StoreConfig cc = kv_cfg(cut);
    size_t slot = 64;
    while (slot < 192 && one[slot] == two[slot] && one.compare(slot, 64, two, slot, 64) == 0) slot += 64;
    int older = 0, newer = 0;
    auto torn = [&](const std::string& b, const char* what, size_t at) {
        write_file(cut / "conv-1.sgcv", b);
        const int64_t n = back(s, mem, cc);
        older += n == 900, newer += n == 933;
        CHECK(n == 900 || n == 933, "%s at %zu: %lld", what, at, (long long) n);
    };
    for (size_t k = 0; k <= 64; ++k) {   // the data, before its commit's slot
        const size_t at = one.size() + (two.size() - one.size()) * k / 64;
        torn(one.substr(0, 192) + two.substr(192, at - 192), "data cut", at);
    }
    CHECK(older == 65 && newer == 0, "%d older, %d newer", older, newer);
    for (size_t k = 0; k <= 64; ++k) torn(one.substr(0, slot) + two.substr(slot, k) + one.substr(slot + k, 192 - slot - k) + two.substr(192), "slot cut", k);
    CHECK(newer >= 1, "the whole slot is the new save");
    {   // a save onto such a file
        write_file(cut / "conv-1.sgcv", one.substr(0, 192) + two.substr(192, (one.size() + two.size()) / 2 - 192));
        {
            conv::Store x(s, mem, cc);
            x.load_dir();
            conv::Record* q = x.records()[0];
            while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
            CHECK(x.make_resident(*q, err), "%s", err.c_str());
            feed(s, x, *q, 40, 9);
            CHECK(x.save(*q, err) && x.stats().save_bytes < first / 3, "a chat read back goes on with what is new: %llu", (unsigned long long) x.stats().save_bytes);
        }
        CHECK(back(s, mem, cc) == 940, "the save after a torn one");
        std::string bad = read_file(cut / "conv-1.sgcv");
        bad[4000] ^= 1;
        write_file(cut / "conv-1.sgcv", bad);
        CHECK(back(s, mem, cc) == -3, "a damaged piece is found");
    }

    // back to a point, another way on, past the K/V window: the file holds the new history
    CHECK(st.restore_checkpoint(*r, err, 900) && st.unslide(*r, 900, err), "%s", err.c_str());
    feed(s, st, *r, 25, 5);
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "after a step back");
    CHECK(st.park(*r, err), "%s", err.c_str());
    r->dirty = true;
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "from RAM");
    CHECK(st.make_resident(*r, err), "%s", err.c_str());
    // other cells for the same tokens (SeqView::mark), then the same chat from its start
    uint64_t was = st.stats().save_bytes;
    r->mark = 1, r->dirty = true;
    CHECK(st.save(*r, err) && back(s, mem, c) == 925, "another mark");
    st.restart(*r);
    feed(s, st, *r, 500, 6);
    CHECK(st.save(*r, err) && back(s, mem, c) == 500, "started over");

    // many turns: the file is written whole now and then, never more than twice the chat (append_spare 0)
    int whole = 0;
    for (int i = 0; i < 40; ++i) {
        feed(s, st, *r, 5, 10 + i);
        was = st.stats().save_bytes;
        CHECK(st.save(*r, err), "%s", err.c_str());
        whole += st.stats().save_bytes - was > 500 * 9216;
        CHECK(fs::file_size(r->file) < 3 * 700 * 9216, "%llu", (unsigned long long) fs::file_size(r->file));
    }
    CHECK(whole >= 1 && whole < 15 && back(s, mem, c) == 700, "%d of 40 whole", whole);

    // the file changed behind the store: written whole
    write_file(r->file, one);
    feed(s, st, *r, 5, 77);
    const std::string said = capture_stderr(root, [&] { CHECK(st.save(*r, err), "%s", err.c_str()); st.wait_io(); });
    CHECK(has(said, "written whole") && back(s, mem, c) == 705, "%s", said.c_str());

    // the same, but its chat is taken up before the store hears of it: nothing may read the state from then on
    write_file(r->file, one);
    feed(s, st, *r, 5, 78);
    CHECK(st.begin_save(*r, err), "%s", err.c_str());
    while (r->save->state == conv::IoState::queued || r->save->state == conv::IoState::running) st.io()->feed(SIZE_MAX), st.io()->wait_change(0.01);
    CHECK(r->save->state == conv::IoState::failed, "not at its base");
    st.claim(*r);
    CHECK(!r->save && r->dirty, "a claimed chat has no save under way");
    CHECK(st.save(*r, err) && back(s, mem, c) == 710, "the next save writes it");

    {   // a save that breaks off leaves nothing behind the last commit; one file has one writer
        conv::StoreConfig bc = kv_cfg(root / "broken");
        int writes = -1;   // (that many go well)
        bc.io_tap = [&](bool write) {
            if (write && writes >= 0 && writes-- == 0) throw std::runtime_error("the disk is full");
        };
        conv::Store x(s, mem, bc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        const auto size = fs::file_size(q->file);
        feed(s, x, *q, 100, 2);
        writes = 2;
        CHECK(!x.save(*q, err) && fs::file_size(q->file) == size && back(s, mem, kv_cfg(root / "broken")) == 600, "broken off: %llu of %llu",
              (unsigned long long) fs::file_size(q->file), (unsigned long long) size);
        writes = -1;
        {
            conv::LogFile other;
            CHECK(other.open(q->file, true) && other.lock(), "another writer");
            CHECK(!x.save(*q, err) && has(err, "another engine") && fs::file_size(q->file) == size, "%s", err.c_str());
        }
        CHECK(x.save(*q, err) && back(s, mem, kv_cfg(root / "broken")) == 700, "%s", err.c_str());

        // another engine's save comes between this one's look at the folder and its read
        conv::Store y(s, mem, kv_cfg(root / "broken"));
        CHECK(y.load_dir() == 1, "one chat");
        feed(s, x, *q, 40, 3);
        CHECK(x.save(*q, err), "%s", err.c_str());
        conv::Record* z = y.records()[0];
        (void) y.fetch(*z), y.wait_io();
        CHECK(z->tier == conv::Tier::file && y.fetch(*z) == conv::IoState::failed, "not this chat's cells");
    }

    // a chat that must leave the RAM and cannot be saved stays as last saved - growing or whole files
    for (const bool on : {true, false}) {
        const fs::path l = root / (on ? "leave" : "leave_whole");
        conv::StoreConfig lc = kv_cfg(l);
        lc.append = on;
        bool full = false;
        std::atomic<bool> hold{false};
        lc.io_tap = [&](bool write) {
            if (write && full) throw std::runtime_error("the disk is full");
            while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        };
        lc.keep = 1;
        conv::Store x(s, mem, lc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 300, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        feed(s, x, *q, 40, 2);
        conv::Record* young = x.create(2, err);
        feed(s, x, *young, 20, 3);
        x.touch(*q), x.touch(*young);
        full = true;
        settled(x);
        CHECK(x.records().size() == 2 && q->tier == conv::Tier::file && q->fed.size() == 300 && fs::exists(q->file), "it stays as saved");
        full = false;
        while (q->tier == conv::Tier::file && x.fetch(*q) != conv::IoState::failed) x.wait_io();
        CHECK(x.make_resident(*q, err) && state_of(s, *q, 0, false), "%s", err.c_str());
        // the card is lost while a save is under way: the last one stays
        feed(s, x, *q, 40, 4);
        const fs::path f = q->file;
        hold = true;
        CHECK(x.begin_save(*q, err), "%s", err.c_str());
        std::thread later([&] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); hold = false; });
        x.drop(*q, true);
        later.join();
        x.drop(*young);
        CHECK(fs::exists(f) && back(s, mem, kv_cfg(l)) >= 300, "the file after a lost card");
    }
    {   // due to be written whole, and no room for that: what is new goes onto the file
        conv::StoreConfig rc = kv_cfg(root / "room");
        uint64_t room = UINT64_MAX;
        rc.disk_free = [&] { return room; };
        rc.dir_keep_free = 0;
        conv::Store x(s, mem, rc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        room = 3 << 20;   // (a turn is about 1.5 MB here, the chat 5.8)
        uint64_t most = 0;
        for (int i = 0; i < 12; ++i) {
            feed(s, x, *q, 3, 20 + i);
            const uint64_t b = x.stats().save_bytes;
            CHECK(x.save(*q, err), "%s", err.c_str());
            most = std::max(most, x.stats().save_bytes - b);
        }
        CHECK(most < room && fs::file_size(q->file) > 2 * 636 * 9216 && back(s, mem, kv_cfg(root / "room")) == 636, "%llu", (unsigned long long) most);
        room = UINT64_MAX;
        feed(s, x, *q, 3, 40);
        CHECK(x.save(*q, err) && fs::file_size(q->file) < 2 * 640 * 9216, "whole again once there is room");
    }
    {   // the newest save damaged: the one before it comes back, and the chat goes on from that
        const fs::path g = root / "older";
        fs::create_directories(g);
        std::string b = two;
        b[one.size() + 1000] ^= 1;
        write_file(g / "conv-1.sgcv", b);
        const conv::StoreConfig gc = kv_cfg(g);
        CHECK(back(s, mem, gc) == 900, "the save before");
        conv::Store x(s, mem, gc);
        x.load_dir();
        conv::Record* q = x.records()[0];
        CHECK(q->fed.size() == 933, "the index knows the newest");
        while (q->tier == conv::Tier::file && x.fetch(*q) != conv::IoState::failed) x.wait_io();
        CHECK(q->older && x.make_resident(*q, err) && q->fed.size() == 900, "%s", err.c_str());
        q->older = false;
        feed(s, x, *q, 10, 8);
        CHECK(x.save(*q, err) && back(s, mem, gc) == 910, "%s", err.c_str());
        b[5000] ^= 1;
        write_file(g / "conv-1.sgcv", b);
        CHECK(back(s, mem, gc) == -3 || back(s, mem, gc) == -2, "both damaged");
    }

    // a file of the version before is read, and written new; off: whole files
    const fs::path o = root / "old_format";
    conv::StoreConfig oc = kv_cfg(o);
    oc.append = false;
    {
        conv::Store x(s, mem, oc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 300, 1);
        CHECK(x.save(*q, err) && read_file(one_file(o)).compare(0, 6, "SGCV00") == 0, "off: a whole file");
        feed(s, x, *q, 5, 1);
        was = x.stats().save_bytes;
        CHECK(x.save(*q, err) && x.stats().save_bytes - was > 300 * 9216, "off: whole again");
    }
    for (const bool on : {true, false}) {
        oc.append = on;
        {
            conv::Store x(s, mem, oc);
            x.load_dir();
            conv::Record* q = x.records()[0];
            const int64_t n = (int64_t) q->fed.size();
            while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
            CHECK(x.make_resident(*q, err) && state_of(s, *q, 0, false), "%s", err.c_str());
            feed(s, x, *q, 5, 3);
            CHECK(x.save(*q, err), "%s", err.c_str());
            CHECK((read_file(one_file(o)).compare(0, 8, "SGCVLOG1") == 0) == on, "the other format");
            CHECK(back(s, mem, oc) == n + 5, "after the change of format");
        }
    }
    {   // a turn that goes on from the last end writes one state, not three: the point there is in the file already, and stands for the checkpoint
        const conv::StoreConfig oc = kv_cfg(root / "one");
        uint64_t two[2];
        for (const bool point : {false, true}) {
            fs::remove_all(root / "one");
            conv::Store x(s, mem, oc);
            conv::Record* q = x.create(1, err);
            feed(s, x, *q, 600, 1);
            CHECK(x.save(*q, err), "%s", err.c_str());
            const uint64_t before = x.stats().save_bytes;
            if (point) CHECK(x.keep_point(*q, err), "%s", err.c_str());
            feed(s, x, *q, 6, 2);
            CHECK(x.checkpoint(*q, q->fed, err), "%s", err.c_str());
            feed(s, x, *q, 6, 3);
            CHECK(x.save(*q, err), "%s", err.c_str());
            two[point] = x.stats().save_bytes - before;
            CHECK(q->ckpt_tokens.size() == 606, "in memory the checkpoint is the nearer one");
        }
        CHECK(two[0] - two[1] > 290000, "%llu with the checkpoint, %llu without", (unsigned long long) two[0], (unsigned long long) two[1]);
        CHECK(back(s, mem, oc) == 612, "all of it is there");
        conv::Store x(s, mem, oc);
        x.load_dir();
        conv::Record* q = x.records()[0];
        CHECK(q->ckpt_tokens.size() == 600, "%zu", q->ckpt_tokens.size());
        while (q->tier == conv::Tier::file) x.fetch(*q), x.wait_io();
        CHECK(x.make_resident(*q, err) && x.restore_checkpoint(*q, err, 600) && x.unslide(*q, 600, err) && q->fed.size() == 600 &&
                  state_of(s, *q, 0, false), "back to the point: %s", err.c_str());
        std::vector<int32_t> ids(9000, 5);
        ids[8900] = ids[8950] = 1;   // the message, the reply's opening
        CHECK(conv::message_point(ids, 8898, 8950, 1) == 8898 && conv::message_point(ids, 8800, 8950, 1) == 8900 &&
                  conv::message_point(ids, 0, 8950, 1) == 8900, "where the point stands");
    }
    {   // all of it in plain RAM copies (no K/V window: a park, Store::take_over): only what is new is written from there too
        conv::StoreConfig wc = kv_cfg(root / "ram");
        wc.window_cells = 0, wc.append_verify = true;
        conv::Store x(s, mem, wc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);
        CHECK(x.save(*q, err), "%s", err.c_str());
        feed(s, x, *q, 30, 2);
        was = x.stats().save_bytes;
        CHECK(x.park(*q, err) && x.save(*q, err) && x.stats().save_bad == 0 && x.stats().save_bytes - was < first / 3, "%s", err.c_str());
        CHECK(back(s, mem, wc) == 630, "from plain RAM copies");
    }
    // append_verify: what would be left out is as in the file - or is counted
    conv::StoreConfig vc = kv_cfg(root / "verify");
    vc.append_verify = true;
    conv::Store v(s, mem, vc);
    r = v.create(1, err);
    feed(s, v, *r, 600, 1);
    CHECK(v.save(*r, err), "%s", err.c_str());
    feed(s, v, *r, 20, 2);
    const std::string checked = capture_stderr(root, [&] { CHECK(v.save(*r, err) && v.stats().save_bad == 0, "%llu", (unsigned long long) v.stats().save_bad); });
    CHECK(has(checked, "compared, 0 differ") && !has(checked, "VERIFY: 0 pieces"), "%s", checked.c_str());
    static_cast<uint8_t*>(r->views[1].host.base)[5] ^= 1;
    r->dirty = true;
    CHECK(v.save(*r, err) && v.stats().save_bad == 1, "%llu", (unsigned long long) v.stats().save_bad);

    {   // (return-save-144 item 2) a chat that comes back with its tail gone - the client left the last answer's
        // thinking out, so its way on diverges from the file at the reply start (the checkpoint): it goes on from
        // there as a delta from the common length, the file's tail past it replaced (its cells simply stop being
        // named), and what the save leaves out is as in the file (append_verify)
        conv::StoreConfig tc = kv_cfg(root / "tail_gone");
        tc.append_verify = true;
        conv::Store x(s, mem, tc);
        conv::Record* q = x.create(1, err);
        feed(s, x, *q, 600, 1);   // the history
        CHECK(x.checkpoint(*q, q->fed, err), "%s", err.c_str());   // the reply start
        feed(s, x, *q, 30, 2);   // the answer - the thinking the client will drop
        CHECK(x.save(*q, err), "%s", err.c_str());
        const uint64_t whole = x.stats().save_bytes;
        // the chat comes back after a restart, its prompt the history plus its way on: the file holds 30 more
        conv::Store y(s, mem, tc);
        CHECK(y.load_dir() == 1, "%d", y.load_dir());
        conv::Record* w = y.records()[0];
        CHECK(w && w->fed.size() == 630, "%zu", w ? w->fed.size() : 0);
        while (w->tier == conv::Tier::file) y.fetch(*w), y.wait_io();
        CHECK(y.make_resident(*w, err) && state_of(s, *w, 0, false), "%s", err.c_str());
        std::vector<int32_t> prompt(w->fed.begin(), w->fed.begin() + 600);
        prompt.push_back(777);   // a token the file's tail does not have: the way on diverges at the checkpoint
        const conv::Match m = y.match(prompt, 0, {});
        CHECK(m.rec == w && m.reuse == 600 && m.from_ckpt, "the match goes back to the checkpoint: %lld", (long long) m.reuse);
        CHECK(y.restore_checkpoint(*w, err, 600) && y.unslide(*w, 600, err), "%s", err.c_str());
        feed(s, y, *w, 25, 9);   // the re-rendered answer and the new tokens
        const std::string said = capture_stderr(root, [&] { CHECK(y.save(*w, err), "%s", err.c_str()); });
        CHECK(y.stats().save_bytes < whole / 3, "a chat that comes back with its tail gone goes on with what is new: %llu of %llu",
              (unsigned long long) y.stats().save_bytes, (unsigned long long) whole);
        CHECK(has(said, "compared, 0 differ") && y.stats().save_bad == 0, "verify: what the save left out is as in the file: %s",
              said.c_str());
        CHECK(back(s, mem, tc) == 625, "the file holds the chat's way on, its old tail replaced");
    }
}

// ---- return-save2-144: only the same chat may write on in a saved chat's file.  A chat opened from another
// chat's record or file (an agent's helper over one opening, a step back further than the last reply) goes on
// from a copy and its own file; the record's file is written on only when the chat took it at least up to the
// start of the record's LAST reply (the reply-start checkpoint), so what it replaces is the last reply alone.
void follow_rule(const fs::path& root) {
    FakeMemory mem;
    const auto s = kv_spec();
    std::string err;
    auto count = [&](const fs::path& dir) {
        int n = 0;
        for (const auto& e : fs::directory_iterator(dir)) ++n;
        return n;
    };
    // a chat of two turns, saved to its file: 600 of history, reply 1 (1200 - past the 1024 a standing point
    // may sit below the checkpoint, file_ckpt), reply 2 (20).  The reply-start checkpoint stands at the last
    // reply's start (1800); the earlier one is kept as the point at 600.
    auto build_a = [&](const fs::path& dir, const conv::StoreConfig& c, std::string& file) {
        conv::Store x(s, mem, c);
        conv::Record* r = x.create(1, err);
        CHECK(r != nullptr, "create");
        feed(s, x, *r, 600, 1);
        CHECK(x.checkpoint(*r, r->fed, err), "%s", err.c_str());   // reply 1's start
        feed(s, x, *r, 1200, 2);
        CHECK(x.checkpoint(*r, r->fed, err), "%s", err.c_str());   // reply 2's start: the point at 600, the checkpoint at 1800
        feed(s, x, *r, 20, 3);
        CHECK(x.save(*r, err), "%s", err.c_str());
        CHECK(r->fed.size() == 1820 && r->ckpt_tokens.size() == 1800 && r->points.size() == 1 && r->points[0].pos == 600,
              "the chat of two turns: %zu %zu %zu", r->fed.size(), r->ckpt_tokens.size(), r->points.size());
        file = r->file;
        return x.stats().save_bytes;
    };
    // a record read back from its file and made resident, its state as it was saved
    auto back_resident = [&](conv::Store& y, conv::Record*& w) {
        while (w->tier == conv::Tier::file) y.fetch(*w), y.wait_io();
        CHECK(y.make_resident(*w, err) && state_of(s, *w, 0, false), "%s", err.c_str());
    };

    // (1) the hole, as the host loop left it: a chat opened from A's file that the fork does not cover (a chat
    // with no hint of its own, point_every 0, or no room for a copy) goes on in A's record - and its save
    // lands on A's file, throwing A's saved turns away.  Shown, so the rule has something to refuse.
    {
        const fs::path d = root / "follow_rule_hole";
        const conv::StoreConfig c = kv_cfg(d);
        std::string a_file;
        build_a(d, c, a_file);
        const std::string a_first = read_file(a_file);
        conv::Store y(s, mem, c);
        CHECK(y.load_dir() == 1, "%d", y.load_dir());
        conv::Record* w = y.records()[0];
        CHECK(w && w->fed.size() == 1820, "%zu", w ? w->fed.size() : 0);
        back_resident(y, w);
        std::vector<int32_t> prompt(w->fed.begin(), w->fed.begin() + 600);
        prompt.push_back(777);   // the other chat: A's history up to the point, then its own way on
        const conv::Match m = y.match(prompt, 2, {});
        CHECK(m.rec == w && m.reuse == 600 && m.from_ckpt, "the match goes back to the point: %lld", (long long) m.reuse);
        CHECK(!conv::record_followable(*w, m.reuse), "the rule: a step back to the point does not write on the file");
        // the host loop without the fork (the hole): the chat goes on in A's record ...
        CHECK(y.restore_checkpoint(*w, err, 600) && y.unslide(*w, 600, err), "%s", err.c_str());
        feed(s, y, *w, 25, 9);
        CHECK(y.save(*w, err), "%s", err.c_str());
        // ... and its save lands on A's file: A's saved turns are gone from it
        CHECK(count(d) == 1 && read_file(a_file) != a_first, "A's file was written on");
        const int64_t got = back(s, mem, c);
        CHECK(got == 625, "the file now holds the other chat: %lld", (long long) got);
    }
    // (2) the rule: two chats opened from the same file at once each take a copy (the host loop's fork) and
    // its own file; A's file stays byte for byte as before and A comes back whole after.
    {
        const fs::path d = root / "follow_rule";
        const conv::StoreConfig c = kv_cfg(d);
        std::string a_file;
        build_a(d, c, a_file);
        const std::string a_first = read_file(a_file);
        conv::Store y(s, mem, c);
        CHECK(y.load_dir() == 1, "%d", y.load_dir());
        conv::Record* w = y.records()[0];
        back_resident(y, w);
        // the rule, pinned: the whole and the last reply's start write on; less does not
        CHECK(conv::record_followable(*w, 1820) && conv::record_followable(*w, 1800), "the whole, the reply's start: yes");
        CHECK(!conv::record_followable(*w, 600) && !conv::record_followable(*w, 100), "a step back, an opening only: no");
        CHECK(!conv::record_followable(*w, 0) && !conv::record_followable(*w, 2000), "nothing, more than there: no");
        // two chats opened from the same file at once: both match at the point, each takes a copy
        std::vector<int32_t> p1(w->fed.begin(), w->fed.begin() + 600);
        p1.push_back(777);
        const conv::Match m1 = y.match(p1, 2, {});
        CHECK(m1.rec == w && m1.reuse == 600 && m1.from_ckpt, "the first chat matches at the point: %lld", (long long) m1.reuse);
        std::vector<int32_t> p2(w->fed.begin(), w->fed.begin() + 600);
        p2.push_back(778);
        const conv::Match m2 = y.match(p2, 3, {});
        CHECK(m2.rec == w && m2.reuse == 600 && m2.from_ckpt, "the second chat matches at the point too: %lld", (long long) m2.reuse);
        conv::Record* b1 = y.fork(*w, m1.reuse, 2, err);
        CHECK(b1 != nullptr, "%s", err.c_str());
        conv::Record* b2 = y.fork(*w, m2.reuse, 3, err);
        CHECK(b2 != nullptr, "%s", err.c_str());
        CHECK(w->fed.size() == 1820 && state_of(s, *w, 0, false), "A's record stands whole");
        feed(s, y, *b1, 25, 9);
        CHECK(y.save(*b1, err), "%s", err.c_str());
        feed(s, y, *b2, 30, 8);
        CHECK(y.save(*b2, err), "%s", err.c_str());
        CHECK(count(d) == 3, "%d files", count(d));
        CHECK(read_file(a_file) == a_first, "A's file is byte for byte as before");
        // A comes back whole after, and the two others read back as theirs
        conv::Store z(s, mem, c);
        CHECK(z.load_dir() == 3, "%d", z.load_dir());
        conv::Record* a = nullptr;
        for (conv::Record* q : z.records()) if (q->fed.size() == 1820) a = q;
        CHECK(a != nullptr, "A is there");
        if (a) back_resident(z, a);
        for (conv::Record* q : z.records()) {
            if (q == a) continue;
            const int64_t n = (int64_t) q->fed.size();
            back_resident(z, q);
            CHECK((int64_t) q->fed.size() == n && state_of(s, *q, 0, false), "the other chat reads whole: %s", err.c_str());
        }
    }
    // (3) the same chat with its last answer's thinking gone: it diverges at the reply's start - the rule lets
    // it write on - and one delta lands in the same file, its old tail replaced
    {
        const fs::path d = root / "follow_rule_tail";
        conv::StoreConfig tc = kv_cfg(d);
        tc.append_verify = true;
        std::string a_file;
        const uint64_t whole = build_a(d, tc, a_file);
        conv::Store y(s, mem, tc);
        CHECK(y.load_dir() == 1, "%d", y.load_dir());
        conv::Record* w = y.records()[0];
        back_resident(y, w);
        std::vector<int32_t> prompt(w->fed.begin(), w->fed.begin() + 1800);
        prompt.push_back(777);   // the thinking of the last answer left out: it diverges at the reply's start
        const conv::Match m = y.match(prompt, 1, {});
        CHECK(m.rec == w && m.reuse == 1800 && m.from_ckpt, "the match goes back to the checkpoint: %lld", (long long) m.reuse);
        CHECK(conv::record_followable(*w, m.reuse), "the rule: the reply's start writes on the file");
        CHECK(y.restore_checkpoint(*w, err, 1800) && y.unslide(*w, 1800, err), "%s", err.c_str());
        feed(s, y, *w, 25, 9);
        const std::string said = capture_stderr(root, [&] { CHECK(y.save(*w, err), "%s", err.c_str()); });
        CHECK(y.stats().save_bytes < whole / 3, "one delta in the same file: %llu of %llu",
              (unsigned long long) y.stats().save_bytes, (unsigned long long) whole);
        CHECK(has(said, "compared, 0 differ") && y.stats().save_bad == 0, "verify: what the save left out is as in the file: %s",
              said.c_str());
        CHECK(back(s, mem, tc) == 1825, "the file holds the chat's way on, its old tail replaced");
    }
}

// The exit save (save_all): it goes on while bytes are written, ends once nothing has been written for
// exit_idle_s, says the time still left (exit_say) while it runs, writes the newest used first, and ends with one
// line: chats saved / current already / left.
void exit_save_cases(const fs::path& root, const model::ModelSpec& s, mem::PartMemory& mem) {
    const auto ks = kv_spec();   // (the per-cell parts: a save goes out in several chunks, like a real disk's)
    // slow but steady: every chat is saved, and the time still left is said while it runs
    {
        const fs::path d = root / "exit_steady";
        fs::create_directories(d);
        conv::StoreConfig c = kv_cfg(d);
        c.exit_idle_s = 3.0;
        c.exit_say_s = 0.2;
        std::vector<double> said;
        c.exit_say = [&](double v) { said.push_back(v); };
        std::atomic<int> taps{0};
        c.io_tap = [&](bool write) {
            if (!write) return;
            ++taps;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        };
        conv::Store st(ks, mem, c);
        auto rs = make_records(st, 3);
        std::string err;
        for (conv::Record* r : rs) feed(ks, st, *r, 100, 1);
        const std::string out = capture_stderr(d, [&] { st.save_all(); });
        int dirty = 0;
        for (conv::Record* r : st.records())
            if (r->dirty) ++dirty;
        CHECK(dirty == 0, "slow but steady: every chat saved (%d dirty)", dirty);
        CHECK(taps > 3, "slow but steady: it wrote (%d taps)", taps.load());
        CHECK(said.size() >= 1 && said[0] >= 10.0, "slow but steady: the time said (%zu, %.1f)", said.size(),
              said.empty() ? 0.0 : said[0]);
        CHECK(has(out, "3 chats saved") && has(out, "0 left"), "slow but steady line: %s", out.c_str());
    }

    // a stuck writer: the stop ends after the limit and names the chats left
    {
        const fs::path d = root / "exit_stuck";
        fs::create_directories(d);
        conv::StoreConfig c = kv_cfg(d);
        c.exit_idle_s = 0.5;
        c.exit_say_s = 0.2;
        std::atomic<bool> stuck{true};
        c.io_start = [&] {
            for (int i = 0; i < 1000 && stuck; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        };
        conv::Store st(ks, mem, c);
        auto rs = make_records(st, 3);
        std::string err;
        for (conv::Record* r : rs) feed(ks, st, *r, 20, 1);
        const auto t0 = Clock::now();
        const std::string out = capture_stderr(d, [&] { st.save_all(); });
        const double took = std::chrono::duration<double>(Clock::now() - t0).count();
        int dirty = 0;
        for (conv::Record* r : st.records())
            if (r->dirty) ++dirty;
        CHECK(dirty == 3, "stuck writer: the chats stay as last saved (%d dirty)", dirty);
        CHECK(took >= 0.5, "stuck writer: it waited the limit (%.2f s)", took);
        CHECK(has(out, "3 left") && has(out, "nothing was written"), "stuck writer line: %s", out.c_str());
        stuck = false;
    }

    // newest used first: a cut stop loses the oldest, the newest is on the disk
    {
        const fs::path d = root / "exit_order";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 4, 8);
        c.append = false;
        c.exit_idle_s = 0.5;
        std::atomic<int> taps{0};
        std::atomic<bool> stuck{true};
        // (a plain save is three writes: its header, its card's region, and the file's tail - the newest chat's
        //  three go through, the next chat's first write stalls the writer until the watchdog lets it go)
        c.io_tap = [&](bool write) {
            if (!write) return;
            if (++taps <= 3) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                return;
            }
            for (int i = 0; i < 300 && stuck; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        };
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 3);
        for (conv::Record* r : rs) r->dirty = true;
        rs[0]->stamp = 1, rs[1]->stamp = 2, rs[2]->stamp = 3;
        std::thread later([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            stuck = false;
        });
        const std::string out = capture_stderr(d, [&] { st.save_all(); });
        later.join();
        CHECK(!rs[2]->dirty && fs::exists(rs[2]->file), "the newest is saved");
        CHECK(rs[0]->dirty && rs[1]->dirty, "the older ones stay as last saved");
        CHECK(has(out, "1 chats saved") && has(out, "2 left"), "the cut stop names them: %s", out.c_str());
    }

    // nothing to save: no wait, no line
    {
        const fs::path d = root / "exit_nothing";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 4, 8));
        const auto t0 = Clock::now();
        const std::string out = capture_stderr(d, [&] { st.save_all(); });
        CHECK(std::chrono::duration<double>(Clock::now() - t0).count() < 0.5, "nothing to save: no wait");
        CHECK(!has(out, "the exit save ended"), "nothing to save: no line (%s)", out.c_str());
    }

    // every file current already: no wait, and the line says so
    {
        const fs::path d = root / "exit_current";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 4, 8));
        auto rs = make_records(st, 2);
        std::string err;
        CHECK(st.save(*rs[0], err) && st.save(*rs[1], err), "save: %s", err.c_str());
        const auto t0 = Clock::now();
        const std::string out = capture_stderr(d, [&] { st.save_all(); });
        CHECK(std::chrono::duration<double>(Clock::now() - t0).count() < 0.5, "current already: no wait");
        CHECK(has(out, "2 current already") && has(out, "0 left"), "current already line: %s", out.c_str());
    }
}

// conv-crash-144: restart() and mount_root() clear or replace a chat's tokens without marking the record dirty,
// so the next save saw "its file is current" and skipped - as restore_checkpoint did before a06fd9b3fc.  A seat
// whose copies fail on demand shows it: a chat of its own saved, restarted (a request that matches nothing),
// its mount of a shared opening failing on the copy - the record restarts again - a new way on read, then the
// exit save before any turn completes.  A new store on the same folder must bring the chat back as it was, not
// as its older file holds it.  The mount's copy failing is the second run; without it the mount goes on and the
// chat reads from the opening (the same lie either way: the file is not what the chat is).
void restart_file_current(const fs::path& root, const model::ModelSpec& s, FakeMemory& mem) {
    // a read's tokens: the host pushes them as it reads; nothing marks the record dirty until a turn ends
    const auto read_on = [&](conv::Store& st, conv::Record& r, int n, int32_t salt) {
        std::string err;
        const int64_t from = (int64_t) r.fed.size();
        CHECK(st.ensure_cells(r, from + n, err), "the read goes on: %s", err.c_str());
        for (int i = 0; i < n; ++i) r.fed.push_back((int32_t) ((from + (size_t) i) * 7 + salt));
        CHECK(state_of(s, r, from, true), "the read's bytes");
    };
    for (const bool fail_mount : {false, true}) {
        const std::string what = fail_mount ? "failed mount" : "mounted opening";
        const fs::path d = root / (fail_mount ? "restart_failed_mount" : "restart_mounted");
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 4, 8);
        c.append = false;   // (whole files: the growing file's machinery is growing_files')
        c.dir_keep_free = 0;
        c.disk_free = [] { return 1ull << 40; };
        conv::Store st(s, mem, c);
        std::string err;
        // the shared opening: a chat's state kept as a root, parked in RAM (mount_root reads no file)
        conv::Record* donor = st.create(1, err);
        CHECK(donor != nullptr, "%s: create: %s", what.c_str(), err.c_str());
        if (!donor) continue;
        feed(s, st, *donor, 8, 1);
        CHECK(st.save_root(*donor, err), "%s: %s", what.c_str(), err.c_str());
        std::vector<int32_t> prompt = donor->fed;
        prompt.push_back(12345);
        conv::Record* opening = st.find_root(prompt);
        CHECK(opening != nullptr, "%s: a prompt that starts with the opening finds it", what.c_str());
        if (!opening) continue;
        // the chat of its own: 20 tokens saved, then it starts over
        conv::Record* b = st.create(7, err);
        CHECK(b != nullptr, "%s: create: %s", what.c_str(), err.c_str());
        if (!b) continue;
        feed(s, st, *b, 20, 2);
        CHECK(st.save(*b, err), "%s: save: %s", what.c_str(), err.c_str());
        const std::string file = b->file;
        CHECK(!b->dirty, "%s: a saved chat is clean", what.c_str());
        st.restart(*b);
        CHECK(b->fed.empty(), "%s: the chat starts over", what.c_str());
        // the opening is mounted; with the seat's copies failing the mount's copy fails and the record restarts
        // again (mount_root's own way back), and without them it goes on from the opening
        mem.fail_copy = fail_mount;
        const bool mounted = st.mount_root(*b, *opening, err);
        mem.fail_copy = false;
        CHECK(mounted == !fail_mount, "%s: the mount %s (%s)", what.c_str(), fail_mount ? "fails" : "goes", err.c_str());
        if (fail_mount) {
            CHECK(b->fed.empty(), "%s: the failed mount leaves the chat at position 0", what.c_str());
        } else {
            CHECK(b->fed == donor->fed, "%s: the chat starts at the shared opening", what.c_str());
            CHECK(state_of(s, *b, 0, false), "%s: the mounted state is a fresh read of the opening", what.c_str());
        }
        // the read goes on from wherever the chat stands; the engine ends before a turn completes (no turn's
        // end has marked the record dirty): the exit save
        read_on(st, *b, 12, 3);
        const std::vector<int32_t> expected = b->fed;
        st.save_all(false);
        st.wait_io();
        // the file a save replaced goes only once the new one is on the disk itself: waited for, then read
        for (int i = 0; i < 1000 && fs::exists(file); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        conv::Store fresh(s, mem, c);
        CHECK(fresh.load_dir() >= 1, "%s: the folder is indexed", what.c_str());
        conv::Record* x = nullptr;
        for (conv::Record* r : fresh.records())
            if (!r->root && r->hint == 7) x = r;
        CHECK(x != nullptr, "%s: the chat is in the folder", what.c_str());
        if (!x) continue;
        CHECK(fresh.make_resident(*x, err), "%s: the chat comes back: %s", what.c_str(), err.c_str());
        CHECK(x->fed == expected, "%s: the new start brings the chat back as it was (%zu tokens), not as its file "
                                 "held it (%zu)",
              what.c_str(), expected.size(), x->fed.size());
        CHECK(state_of(s, *x, 0, false), "%s: the chat that comes back is a fresh read of its tokens", what.c_str());
    }
}

// ---- a copy of a parked chat's opening (Store::fork): straight from its bytes in RAM

struct ShortMemory : FakeMemory {
    int left = 1 << 30;   // allocations that still pass
    void* alloc(int dev, size_t bytes) override { return left-- > 0 ? FakeMemory::alloc(dev, bytes) : nullptr; }
};

void parked_fork(const fs::path& root) {
    ShortMemory mem;
    const auto s = kv_spec();
    std::string err;
    const conv::StoreConfig c = kv_cfg(root / "parked_fork");
    {
        conv::Store st(s, mem, c);
        conv::Record* a = st.create(1, err);
        feed(s, st, *a, 150, 1);
        CHECK(st.checkpoint(*a, a->fed, err), "%s", err.c_str());
        feed(s, st, *a, 50, 2);
        CHECK(st.save(*a, err), "%s", err.c_str());
        const uint64_t first = st.stats().save_bytes;
        const std::vector<int32_t> was = a->fed;
        a->busy = true;   // (as the host has it)
        CHECK(st.park(*a, err), "%s", err.c_str());
        const auto bytes = a->parked;
        const auto whole = [&] { return a->tier == conv::Tier::host && a->fed == was && a->parked == bytes && a->ckpt_tokens.size() == 150; };

        // refused for room at each of its allocations, or a copy that fails: nothing is left of it, the history as it was
        int refused = 0;
        conv::Record* x = nullptr;
        for (int n = 0; n < 64 && !x; ++n) {
            mem.left = n;
            x = st.fork(*a, 150, 2, err);
            if (x) break;
            ++refused;
            CHECK(st.records().size() == 1 && whole(), "refused at allocation %d", n);
        }
        mem.left = 1 << 30;
        CHECK(x && refused >= 3, "%d allocations refused", refused);
        if (!x) return;
        mem.fail_copy = true;
        CHECK(!st.fork(*a, 150, 3, err) && st.records().size() == 2 && whole(), "a copy that fails");
        mem.fail_copy = false;
        CHECK(!st.fork(*a, 149, 3, err) && st.records().size() == 2, "no point there");

        CHECK(whole() && x->fed.size() == 150 && state_of(s, *x, 0, false), "the copy is the opening, the history stays parked");
        feed(s, st, *x, 40, 5);
        CHECK(state_of(s, *x, 0, false) && whole(), "the copy goes on, apart from the history");

        // the history comes back and goes on, and its file takes only what is new
        CHECK(st.make_resident(*a, err) && a->fed == was && state_of(s, *a, 0, false), "the history comes back: %s", err.c_str());
        feed(s, st, *a, 10, 6);
        CHECK(st.save(*a, err), "%s", err.c_str());
        CHECK(st.stats().save_bytes - first < first / 2, "the save after it is appended: %llu of %llu",
              (unsigned long long) (st.stats().save_bytes - first), (unsigned long long) first);
        CHECK(back(s, mem, c) == 210, "the history's file reads back");

        // past the K/V window a parked chat keeps its host tier in place: refused as it stands, copied once it is back
        conv::Record* w = st.create(7, err);
        feed(s, st, *w, 600, 7);
        CHECK(st.checkpoint(*w, w->fed, err), "%s", err.c_str());
        feed(s, st, *w, 20, 8);
        w->busy = true;
        CHECK(w->views[1].split > 0 && st.park(*w, err), "a slid one parks: %s", err.c_str());
        CHECK(!st.fork(*w, 600, 8, err) && w->tier == conv::Tier::host && w->fed.size() == 620, "a slid one goes the old way");
        CHECK(st.make_resident(*w, err) && state_of(s, *w, 0, false), "it is whole: %s", err.c_str());
        conv::Record* y = st.fork(*w, 600, 8, err);
        CHECK(y && state_of(s, *y, 0, false) && state_of(s, *w, 0, false), "copied from the cards: %s", err.c_str());
    }
    {   // a pinned part stays where it is when its chat parks: the old way too
        auto sp = kv_spec();
        sp.state[2].pinned = true;
        conv::Store st(sp, mem, kv_cfg(root / "parked_fork_pinned"));
        conv::Record* a = st.create(1, err);
        feed(sp, st, *a, 150, 1);
        CHECK(st.checkpoint(*a, a->fed, err), "%s", err.c_str());
        feed(sp, st, *a, 50, 2);
        a->busy = true;
        CHECK(st.park(*a, err) && !st.fork(*a, 150, 2, err) && a->tier == conv::Tier::host, "a pinned one goes the old way");
        CHECK(st.make_resident(*a, err) && state_of(sp, *a, 0, false), "it is whole: %s", err.c_str());
        conv::Record* x = st.fork(*a, 150, 2, err);
        CHECK(x && state_of(sp, *x, 0, false), "copied from the cards: %s", err.c_str());
    }
}

// chat-restore-fix-145 (Finding 2.1): save_root's eviction against a direct read under way.  The direct
// read's reader fills the record's own places, so a root whose read is under way is not dropped (the
// exemption every other drop caller carries), and forget() itself never frees the places a reader fills -
// a later caller cannot bring the use-after-free back.  A slow reader (io_tap) keeps the read under way
// while the ninth root's eviction (and a bare drop) run; an ASan build turns the pre-fix use-after-free
// into an abort.
void direct_root_eviction(const fs::path& root) {
    const auto s = spec();
    {   // (the eviction: eight saved openings, a slow direct read under way on the oldest, a ninth root arrives)
        const fs::path d = root / "direct_root_eviction";
        fs::remove_all(d);
        fs::create_directories(d);
        FakeMemory mem;
        {
            conv::StoreConfig c = cfg(d, 4, 8);
            conv::Store st(s, mem, c);
            std::string err;
            for (int i = 1; i <= 8; ++i) {
                conv::Record* r = st.create(0, err);
                CHECK(r != nullptr, "create: %s", err.c_str());
                if (!r) break;
                r->fed = {i, 100 + i};
                r->hint = -1;   // (kRootHint: a root on load)
                CHECK(st.save(*r, err), "save: %s", err.c_str());
                st.wait_io();
            }
            st.save_all();
        }
        {
            conv::StoreConfig c = cfg(d, 4, 8);
            c.restore_direct = true;
            c.io_tap = [](bool write) {   // (the read is slow: it is under way when the eviction runs)
                if (!write) std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            conv::Store st(s, mem, c);
            st.load_dir();
            CHECK(st.records().size() == 8, "eight roots loaded: %zu", st.records().size());
            conv::Record* oldest = nullptr;
            for (conv::Record* r : st.records())
                if (r->root && (!oldest || r->stamp < oldest->stamp)) oldest = r;
            CHECK(oldest != nullptr, "a root stands");
            if (!oldest) {
                fs::remove_all(d);
                return;
            }
            oldest->stamp = 0;   // (the eviction takes it first, whatever order the folder loaded in)
            std::string err;
            CHECK(st.fetch(*oldest) == conv::IoState::running, "the root's direct read starts");
            conv::Record* ninth = st.create(0, err);
            CHECK(ninth != nullptr, "create: %s", err.c_str());
            if (ninth) {
                ninth->fed = {9, 909};   // (a distinct opening: a new root, not a touch of an old one)
                CHECK(st.save_root(*ninth, err), "save_root: %s", err.c_str());
            }
            int roots = 0;
            for (conv::Record* r : st.records()) roots += r->root;
            CHECK(roots == 8, "the count is kept: %d", roots);
            st.wait_io();   // (the read under way ends: into the places it took)
            CHECK(oldest->fetch == nullptr, "the read was taken over");
            CHECK(oldest->tier == conv::Tier::device, "the opening stands in its places: %d", (int) oldest->tier);
            CHECK(oldest->fetch_err.empty(), "the read answered: %s", oldest->fetch_err.c_str());
        }
        fs::remove_all(d);
    }
    {   // (the backstop: a bare drop of a record whose direct read is under way - forget() refuses to free
        //  the places under the reader; the record stands until service() takes the read over)
        const fs::path d = root / "direct_root_forget";
        fs::remove_all(d);
        fs::create_directories(d);
        FakeMemory mem;
        {
            conv::StoreConfig c = cfg(d, 4, 8);
            conv::Store st(s, mem, c);
            std::string err;
            conv::Record* r = st.create(0, err);
            CHECK(r != nullptr, "create: %s", err.c_str());
            if (r) {
                r->fed = {1, 101};
                r->hint = -1;
                CHECK(st.save(*r, err), "save: %s", err.c_str());
                st.wait_io();
            }
        }
        {
            conv::StoreConfig c = cfg(d, 4, 8);
            c.restore_direct = true;
            c.io_tap = [](bool write) {
                if (!write) std::this_thread::sleep_for(std::chrono::milliseconds(300));
            };
            conv::Store st(s, mem, c);
            st.load_dir();
            conv::Record* one = st.records().empty() ? nullptr : st.records()[0];
            CHECK(one != nullptr && one->root, "the root loaded");
            if (one) {
                std::string err;
                CHECK(st.fetch(*one) == conv::IoState::running, "the root's direct read starts");
                st.drop(*one);   // (no caller does this once the exemptions hold: forget() must be safe alone)
                CHECK(st.records().size() == 1, "the record stands under the reader: %zu", st.records().size());
                st.wait_io();
                CHECK(one->fetch == nullptr, "the read was taken over");
                CHECK(st.records().size() == 1, "the record is still there: %zu", st.records().size());
            }
        }
        fs::remove_all(d);
    }
}

// chat-restore-fix-145 (Nit 2.2): the places a direct read has taken count in host_bytes() and settle's
// bounds while the read runs - a windowed restore's host tier is RAM held, not the file's bytes (which the
// read fills the places from, holding no copy).  A slow reader keeps the read under way for the check.
void direct_fetch_counts(const fs::path& root) {
    const fs::path d = root / "direct_fetch_counts";
    fs::remove_all(d);
    fs::create_directories(d);
    FakeMemory mem;
    model::ModelSpec s;
    s.info.family = "test";
    s.info.name = "direct_fetch_counts";
    model::StatePart cells;
    cells.name = "cells";
    cells.bytes_per_cell = 4;
    cells.tiers = model::Tier::both;
    s.state = {cells};
    {   // (the windowed chat's file: 62 tokens, saved without a window)
        conv::StoreConfig c = cfg(d, 4, 8);
        c.max_cells = 1024;
        c.initial_cells = 64;
        conv::Store st(s, mem, c);
        std::string err;
        conv::Record* r = st.create(0, err);
        CHECK(r != nullptr, "create: %s", err.c_str());
        if (r) {
            r->fed.resize(62, 7);
            r->hint = -1;
            CHECK(st.save(*r, err), "save: %s", err.c_str());
            st.wait_io();
        }
        st.save_all();
    }
    {   // (the fetching store: windowed, the RAM bound set, restore_direct on; a slow reader holds the read)
        conv::StoreConfig c = cfg(d, 4, 8);
        c.max_cells = 1024;   // (the context: the host tier's size - past the file's own bytes, the undercount)
        c.window_cells = 32;
        c.restore_direct = true;
        c.keep_bytes = 1ull << 20;
        c.host_free = [] { return 1ull << 20; };
        c.io_tap = [](bool write) {
            if (!write) std::this_thread::sleep_for(std::chrono::milliseconds(300));
        };
        conv::Store st(s, mem, c);
        st.load_dir();
        conv::Record* one = st.records().empty() ? nullptr : st.records()[0];
        CHECK(one != nullptr && one->root, "the root loaded");
        if (!one) {
            fs::remove_all(d);
            return;
        }
        std::string err;
        CHECK(st.fetch(*one) == conv::IoState::running, "the root's direct read starts");
        const uint64_t tier = one->views[0].host.bytes;   // (the window's host tier, taken with the places)
        CHECK(tier > 0, "the host tier is taken");
        st.settle();   // (the bounds see the taken places: the record under read is not evicted, the count holds)
        CHECK(st.records().size() == 1, "the record under read stays: %zu", st.records().size());
        CHECK(st.host_bytes() >= tier, "the taken host tier counts in host_bytes: %llu of %llu",
              (unsigned long long) st.host_bytes(), (unsigned long long) tier);
        st.wait_io();
        CHECK(one->fetch == nullptr, "the read was taken over");
        CHECK(one->tier == conv::Tier::device, "the opening stands in its places: %d", (int) one->tier);
    }
    fs::remove_all(d);
}

// ---- save-room-145: a full session folder stops refusing the newest chats.  dir_room drops the file of the
// coldest record that may go - the file tier's first (a chat that left the RAM), then the records whose state is
// wholly in RAM (their file is a copy beside the RAM one), each least recently used first, roots last - and the
// chat stays, answerable from RAM and unsaved until it is used again or leaves the RAM.  A save that could never
// fit is refused plainly with nothing evicted for it, and a refused turn save is not tried again for nothing.

// How many times a line stands in what was said.
int times(const std::string& s, const char* w) {
    int n = 0;
    for (size_t at = 0; (at = s.find(w, at)) != std::string::npos; at += std::strlen(w)) ++n;
    return n;
}

// How many chats' files stand in a folder.
int sgcv_files(const fs::path& d) {
    int n = 0;
    for (const auto& e : fs::directory_iterator(d))
        if (e.path().extension() == ".sgcv") ++n;
    return n;
}

void save_room_cases(const fs::path& root, const model::ModelSpec& s, FakeMemory& mem) {
    // one chat's file: every record here holds two tokens and one fixed part, so every probe file is the same size
    uint64_t one = 0;
    {
        const fs::path d = root / "save_room_probe";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 4, 8);
        c.append = false;
        c.dir_keep_free = 0;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 1);
        std::string err;
        CHECK(st.save(*rs[0], err), "probe save: %s", err.c_str());
        one = fs::file_size(rs[0]->file);
    }
    CHECK(one > 0, "the probe's file has bytes");
    if (!one) return;
    // a folder of `chats` chats' worth, and a little slack over it: a save's need and a file's size are the same
    // bytes, but the slack keeps the folder's arithmetic off a knife edge (always less than one chat)
    const auto room_cfg = [&](const fs::path& d, int chats) {
        conv::StoreConfig c = cfg(d, 10, 10);
        c.append = false;
        c.dir_keep_free = 0;
        c.dir_cap = (uint64_t) chats * one + one / 4;
        return c;
    };
    const auto no_cfg = [&](const fs::path& d, uint64_t cap) {
        conv::StoreConfig c = cfg(d, 10, 10);
        c.append = false;
        c.dir_keep_free = 0;
        c.dir_cap = cap;
        return c;
    };

    // the newest chat's file: the coldest record whose state is wholly in RAM gives its file up, the chat stays
    // answerable from RAM and unsaved - and is saved again when it is used
    {
        const fs::path d = root / "save_room_newest";
        fs::create_directories(d);
        conv::Store st(s, mem, room_cfg(d, 3));
        auto rs = make_records(st, 3);
        std::string err;
        for (conv::Record* r : rs) CHECK(st.save(*r, err), "save: %s", err.c_str());
        const std::vector<std::string> files = {rs[0]->file, rs[1]->file, rs[2]->file};
        CHECK(fs::exists(files[0]) && fs::exists(files[1]) && fs::exists(files[2]), "three chats saved");
        conv::Record* x = st.create(9, err);
        CHECK(x != nullptr, "create: %s", err.c_str());
        if (!x) return;
        x->fed = {7, 8};
        const std::string said = capture_stderr(d, [&] { CHECK(st.save(*x, err), "the newest chat saves: %s", err.c_str()); });
        CHECK(!fs::exists(files[0]) && fs::exists(files[1]) && fs::exists(files[2]), "the coldest one's file gave its room");
        CHECK(rs[0]->tier == conv::Tier::device && rs[0]->unsaved_for_room && rs[0]->file.empty() && rs[0]->commit == 0,
              "the chat stays in RAM, unsaved (%d)", (int) rs[0]->tier);
        CHECK(has(said, "the file of a chat of 2 tokens in RAM leaves for room"), "%s", said.c_str());
        CHECK(st.match(std::vector<int32_t>{1, 100, 5}, 1).rec == rs[0], "the chat is still answerable from RAM");
        // used again: its file is written again - and then the next coldest gives its room
        rs[0]->fed.push_back(77);
        rs[0]->dirty = true;
        st.touch(*rs[0]);
        CHECK(st.save(*rs[0], err), "the chat is saved when it is used again: %s", err.c_str());
        CHECK(!rs[0]->dirty && !rs[0]->unsaved_for_room && fs::exists(rs[0]->file), "its file is here again");
        CHECK(rs[1]->unsaved_for_room && !fs::exists(files[1]), "the next coldest gave its room");
        CHECK(fs::exists(files[2]) && !rs[2]->unsaved_for_room && fs::exists(x->file), "the newer ones stand");
    }

    // the idle pass that would save it only to push another file out leaves it be (Store::rest_in_file)
    {
        const fs::path d = root / "save_room_rest";
        fs::create_directories(d);
        conv::Store st(s, mem, room_cfg(d, 1));
        auto rs = make_records(st, 2);
        std::string err;
        CHECK(st.save(*rs[0], err), "save: %s", err.c_str());
        CHECK(st.save(*rs[1], err), "save: %s", err.c_str());
        CHECK(rs[0]->unsaved_for_room && !fs::exists(rs[0]->file), "the first one's file went for the newer one");
        const uint64_t saves = st.stats().saves;
        std::string why;
        const uint64_t gave = st.rest_in_file(*rs[0], why);
        CHECK(gave == 0 && has(why, "went for room"), "no churn: %llu / %s", (unsigned long long) gave, why.c_str());
        CHECK(st.stats().saves == saves, "nothing was written to do it: %llu", (unsigned long long) st.stats().saves);
        CHECK(fs::exists(rs[1]->file) && !rs[1]->unsaved_for_room, "the one that stands is saved");
    }

    // never a chat in use - and the file tier's files go before the in-RAM ones', the coldest of all first
    {
        const fs::path d = root / "save_room_order";
        fs::create_directories(d);
        conv::Store st(s, mem, room_cfg(d, 5));
        std::string err;
        auto rs = make_records(st, 3);   // Q the coldest, then P, then R (busy below)
        conv::Record *Q = rs[0], *P = rs[1], *R = rs[2];
        for (conv::Record* r : rs) CHECK(st.save(*r, err), "save: %s", err.c_str());
        const std::vector<std::string> files = {Q->file, P->file, R->file};
        CHECK(st.rest_in_file(*P, err) > 0 && P->tier == conv::Tier::file, "P leaves the card for its file");
        R->busy = true;
        // T: parked, and its bytes in RAM gone - part of its state is only in its file
        conv::Record* T = st.create(11, err);
        CHECK(T != nullptr && st.save(*T, err) && st.park(*T, err), "T: %s", err.c_str());
        T->parked[0].clear();
        // S: on the file tier and a read under way
        conv::Record* S = st.create(12, err);
        CHECK(S != nullptr && st.save(*S, err) && st.rest_in_file(*S, err) > 0, "S: %s", err.c_str());
        S->fetch = std::make_shared<conv::Fetch>();
        conv::Record* U = st.create(13, err);   // (the newest chat: the folder is at its limit, one file must go)
        CHECK(U != nullptr, "create: %s", err.c_str());
        U->fed = {13, 14};
        const std::string p_file = P->file;
        const std::string said = capture_stderr(d, [&] { CHECK(st.save(*U, err), "the newest saves: %s", err.c_str()); });
        S->fetch = nullptr;
        CHECK(!fs::exists(p_file), "the file-tier file went first, though Q is the coldest of all");
        CHECK(fs::exists(files[0]) && fs::exists(files[2]) && fs::exists(S->file) && fs::exists(T->file),
              "a chat in use, one being read and one whose bytes are only in the file all stand");
        CHECK(!Q->unsaved_for_room && !R->unsaved_for_room && !T->unsaved_for_room, "they were not touched");
        CHECK(has(said, "a saved conversation of 2 tokens leaves") && !has(said, "in RAM leaves for room"), "%s", said.c_str());
        CHECK(st.records().size() == 5, "the dropped one is gone: %zu", st.records().size());
    }

    // a refused turn save is not tried again - and says nothing - until something changed
    {
        const fs::path d = root / "save_room_gated";
        fs::create_directories(d);
        conv::Store st(s, mem, room_cfg(d, 1));
        std::string err;
        conv::Record* A = make_records(st, 1).front();
        CHECK(st.save(*A, err), "save: %s", err.c_str());
        A->busy = true;   // (never a chat in use: nothing may go for its save)
        conv::Record* X = st.create(9, err);
        CHECK(X != nullptr, "create: %s", err.c_str());
        X->fed = {9, 10};
        const std::string said = capture_stderr(d, [&] {
            CHECK(!st.turn_save(*X, err), "the save is refused");
            CHECK(has(err, "size limit"), "the refusal says why: %s", err.c_str());
        });
        CHECK(times(said, "[host] turn save") == 1, "one line per chat and cause: %s", said.c_str());
        CHECK(st.stats().room_refusals == 1, "one refused try: %llu", (unsigned long long) st.stats().room_refusals);
        // the next turns: nothing changed, so nothing is tried and nothing is said
        const std::string quiet = capture_stderr(d, [&] {
            for (int i = 0; i < 5; ++i) CHECK(!st.turn_save(*X, err) && err.empty(), "gated: %s", err.c_str());
        });
        CHECK(quiet.empty() && st.stats().room_refusals == 1, "not tried again: %s / %llu", quiet.c_str(),
              (unsigned long long) st.stats().room_refusals);
        // used again (a new turn, a new stamp): tried again, and the same cause is not said twice
        st.touch(*X);
        CHECK(!st.turn_save(*X, err) && has(err, "size limit"), "tried again: %s", err.c_str());
        CHECK(st.stats().room_refusals == 2, "%llu", (unsigned long long) st.stats().room_refusals);
        X->fed.push_back(11);
        const std::string again = capture_stderr(d, [&] { CHECK(!st.turn_save(*X, err), "tried again: %s", err.c_str()); });
        CHECK(again.empty() && st.stats().room_refusals == 3, "the same cause is not said twice: %s", again.c_str());
        // a file gone from the folder: the gate lifts and the save goes
        A->busy = false;
        st.drop(*A);
        CHECK(st.turn_save(*X, err), "room now: %s", err.c_str());
        st.wait_io();
        CHECK(fs::exists(X->file) && !X->dirty && X->refused_cause.empty(), "the chat is saved");
    }

    // a chat larger than the whole limit: refused plainly, and nothing leaves for a save that could never fit
    {
        const fs::path d = root / "save_room_toobig";
        fs::create_directories(d);
        uint64_t two = 0;
        {
            conv::StoreConfig c = no_cfg(d, 0);   // (no limit: the chat is written)
            conv::Store st(s, mem, c);
            auto rs = make_records(st, 1);
            std::string err;
            CHECK(st.save(*rs[0], err), "save: %s", err.c_str());
            two = fs::file_size(rs[0]->file);
        }
        CHECK(two > 0, "the chat that stands has bytes");
        conv::Store st(s, mem, no_cfg(d, two / 2));
        std::string err;
        auto rs = make_records(st, 1);
        rs[0]->fed.assign(1000, 5);   // (a file of more than the limit: its header alone is past it)
        const std::string said = capture_stderr(d, [&] {
            CHECK(!st.turn_save(*rs[0], err), "refused");
            CHECK(has(err, "is larger than the session folder's size limit"), "%s", err.c_str());
        });
        CHECK(st.stats().room_refusals == 1 && times(said, "[host] turn save") == 1, "one refusal, one line: %s", said.c_str());
        const std::string quiet = capture_stderr(d, [&] { CHECK(!st.turn_save(*rs[0], err) && err.empty(), "gated: %s", err.c_str()); });
        CHECK(quiet.empty() && sgcv_files(d) == 1, "nothing left the folder: %s / %d files", quiet.c_str(), sgcv_files(d));
    }

    // a restart: the folder holds the newest chats; the one whose file went for room is not among them
    {
        const fs::path d = root / "save_room_restart";
        fs::create_directories(d);
        conv::StoreConfig c = room_cfg(d, 3);
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 4);
        std::string err;
        for (conv::Record* r : rs) CHECK(st.save(*r, err), "save: %s", err.c_str());
        CHECK(rs[0]->unsaved_for_room && !fs::exists(rs[0]->file), "the oldest one's file went");
        CHECK(sgcv_files(d) == 3, "%d files stand", sgcv_files(d));
        conv::Store fresh(s, mem, c);
        const int loaded = fresh.load_dir();
        CHECK(loaded == 3, "load_dir: %d", loaded);
        CHECK(fresh.match(std::vector<int32_t>{4, 103, 5}, 4).rec != nullptr, "the newest chat comes back");
        CHECK(fresh.match(std::vector<int32_t>{1, 100, 5}, 1).rec == nullptr, "the one whose file went is a new chat");
    }

    // no cascade: K chats and M turns each are K + K x M saves - no chat is written again only to push another out
    {
        const fs::path d = root / "save_room_cascade";
        fs::create_directories(d);
        constexpr int k = 3, turns = 4;
        conv::Store st(s, mem, room_cfg(d, k));
        std::string err;
        auto rs = make_records(st, k);
        for (conv::Record* r : rs) CHECK(st.save(*r, err), "save: %s", err.c_str());
        const uint64_t saves = st.stats().saves, bytes = st.stats().save_bytes;
        CHECK(saves == (uint64_t) k, "%llu saves", (unsigned long long) saves);
        for (int t = 0; t < turns; ++t)
            for (conv::Record* r : rs) {
                r->fed.push_back((int32_t) (t + 1));
                r->dirty = true;
                st.touch(*r);
                CHECK(st.save(*r, err), "turn %d: %s", t, err.c_str());
            }
        CHECK(st.stats().saves == (uint64_t) (k + k * turns), "K + K x M saves: %llu of %d",
              (unsigned long long) st.stats().saves, k + k * turns);
        CHECK(st.stats().save_bytes - bytes <= (uint64_t) (k * turns) * 8 * one, "no cascade of writes: %llu",
              (unsigned long long) (st.stats().save_bytes - bytes));
        CHECK(st.stats().room_refusals == 0, "no refusal: %llu", (unsigned long long) st.stats().room_refusals);
    }
}

}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() /
                          ("store_test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::remove_all(root);
    fs::create_directories(root);
    FakeMemory mem;
    auto s = spec();

    // resident + keep: 3 device records, resident 1, keep 2 - the oldest parks, the next saves to the file
    {
        const fs::path d = root / "resident_keep";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 2));
        make_records(st, 3);
        const std::string said = capture_stderr(d, [&] { settled(st); });
        int device = 0, host = 0, file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::device) ++device;
            else if (r->tier == conv::Tier::host) ++host;
            else ++file;
        CHECK(device == 1 && host == 1 && file == 1, "resident/keep tiers: %d/%d/%d", device, host, file);
        CHECK(has(said, "3 conversations on the card, 1 at most"), "resident line: %s", said.c_str());
        CHECK(has(said, "3 conversations in memory, 2 at most"), "keep line: %s", said.c_str());
    }

    // keep_bytes: parked (host) bytes past the byte limit - the byte limit, not the count, is named
    {
        const fs::path d = root / "keep_bytes";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        c.keep_bytes = 1;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 2);
        for (conv::Record* r : rs) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        const std::string said = capture_stderr(d, [&] { settled(st); });
        int file = 0;
        for (conv::Record* r : st.records())
            if (r->tier == conv::Tier::file) ++file;
        CHECK(st.records().size() == 2 && file == 2, "keep_bytes saves both to the file: %zu records, %d files",
              st.records().size(), file);
        CHECK(has(said, "GB of conversations in RAM") && !has(said, "conversations in memory"), "keep_bytes line: %s", said.c_str());
    }

    // a chat that left for its file holds no checkpoint in RAM either; it still matches there and comes back whole
    {
        const fs::path d = root / "file_checkpoint";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        c.keep_bytes = 1;
        conv::Store st(s, mem, c);
        conv::Record* r = make_records(st, 1).front();
        std::string err;
        r->fed = {1, 2, 3};
        CHECK(st.checkpoint(*r, r->fed, err), "checkpoint: %s", err.c_str());
        r->points.push_back({2, r->ckpt_fixed});
        r->fed = {1, 2, 3, 4};
        CHECK(st.park(*r, err), "park: %s", err.c_str());
        (void) capture_stderr(d, [&] { settled(st); });
        CHECK(r->tier == conv::Tier::file && r->ckpt_fixed.empty() && r->points.size() == 1 && r->points[0].fixed.empty(),
              "the file tier keeps no state in RAM: %zu parts", r->ckpt_fixed.size());
        const conv::Match m = st.match(std::vector<int32_t>{1, 2, 3, 9}, 1);
        CHECK(m.rec == r && m.from_ckpt && m.reuse == (conv::log_supported() ? 2 : 3), "it matches at its checkpoint, or the point that stands for it: %lld", (long long) m.reuse);
        CHECK(st.make_resident(*r, err) && r->ckpt_fixed.size() == 1 && r->ckpt_fixed[0].size() == 64 && r->points.size() == 1 &&
                  r->points[0].fixed.size() == 1,
              "its checkpoints come back with it: %s", err.c_str());
    }

    // the RAM really free bounds the conversations below keep_bytes: what else gives goes first, then the chats
    {
        const fs::path d = root / "host_free";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        uint64_t free = 1ull << 40, asked = 0, gives = 0;
        c.keep_bytes = 1ull << 30;
        c.host_free = [&] { return free; };
        c.host_give = [&](uint64_t n) { asked += n; return free += gives, gives; };
        conv::Store st(s, mem, c);
        for (conv::Record* r : make_records(st, 2)) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        const uint64_t held = st.host_bytes();
        const auto files = [&] { const auto rs = st.records(); return std::count_if(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }); };
        settled(st);
        CHECK(held > 0 && files() == 0 && asked == 0 && st.keep_limit() == 1ull << 30, "enough RAM: keep_bytes alone, nothing is asked for");
        free = 0;
        CHECK(st.keep_limit() == held, "none free: what they hold (%llu)", (unsigned long long) st.keep_limit());
        gives = 1ull << 40;
        settled(st);
        CHECK(asked > 0 && files() == 0, "the experts' copies give first, the chats stay (%llu asked)", (unsigned long long) asked);
        free = 0, gives = 0;
        settled(st);
        CHECK(files() > 0 && st.records().size() == 2, "nothing else gives: the chats go to their files, none is lost");
    }

    // short of RAM beside a step: what a chat let go is still kept, and goes back before anything else is asked
    {
        const fs::path d = root / "let_go";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 10, 10);
        uint64_t asked = 0;
        conv::Store* at = nullptr;
        c.keep_bytes = 1ull << 30;
        c.host_free = [&]() -> uint64_t { return at->memory().freed(-1) ? 0 : 1ull << 40; };
        c.host_give = [&](uint64_t n) { return asked += n, 0; };
        conv::Store st(s, mem, c);
        at = &st;
        bool busy = false;
        st.memory().under_way = [&] { return busy; };
        st.memory().land = [&] { return busy = false, true; };
        for (conv::Record* r : make_records(st, 2)) {
            std::string err;
            CHECK(st.park(*r, err), "park: %s", err.c_str());
        }
        void* p = st.memory().alloc_pinned(4096);
        busy = true;
        st.memory().release_pinned(p);
        CHECK(st.memory().freed(-1) == 4096 && st.keep_limit() == st.host_bytes(), "kept beside the step: not free yet");
        settled(st);
        const auto rs = st.records();
        CHECK(st.memory().freed(-1) == 0 && asked == 0 && std::none_of(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }),
              "it goes back first: no expert and no chat gives (%llu asked)", (unsigned long long) asked);
    }

    // no RAM past the reserve, no expert left to give: a new chat's first small step passes while an idle chat can follow
    {
        const fs::path d = root / "first_step";
        fs::create_directories(d);
        auto sp = spec();
        model::StatePart kv;
        kv.name = "kv_host";
        kv.tiers = model::Tier::host;
        kv.pinned = true;
        kv.bytes_per_cell = 1 << 20;   // (16 MiB a chat of 16 cells)
        sp.state.push_back(kv);
        conv::StoreConfig c = cfg(d, 30, 30);
        uint64_t free = 0;
        c.keep_bytes = 1ull << 40;
        c.host_free = [&] { return free; };
        c.host_give = [](uint64_t) -> uint64_t { return 0; };
        conv::Store st(sp, mem, c);
        std::string err;
        CHECK(st.create(1, err) == nullptr && st.short_of_memory(), "no idle chat: refused");
        free = 1ull << 40;
        make_records(st, 1);
        free = 0;
        int n = 0;
        while (n < 40 && st.create(100 + n, err) != nullptr) ++n;
        CHECK(n == 16, "256 MiB of the reserve at most: %d chats", n);
        settled(st);
        const auto rs = st.records();
        CHECK(std::any_of(rs.begin(), rs.end(), [](const conv::Record* r) { return r->tier == conv::Tier::file; }), "and the idle ones leave");
    }

    // files: six saved, keep 1 - held settles to one device record, five files stand past four times keep
    {
        const fs::path d = root / "files";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 10, 1));
        make_records(st, 6);
        const std::string said = capture_stderr(d, [&] { settled(st); });
        CHECK(st.records().size() == 5, "file limit drops one file: %zu", st.records().size());
        CHECK(has(said, "5 saved conversations, 4 at most"), "file line: %s", said.c_str());
    }

    // every conversation busy: nothing goes, and nothing is said
    {
        const fs::path d = root / "busy";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 1, 1));
        for (conv::Record* r : make_records(st, 3)) r->busy = true;
        CHECK(!has(capture_stderr(d, [&] { st.settle(); }), "at most"), "a busy conversation does not go");
    }

    // the recent split off by default, and at the compiled recent_s
    {
        conv::StoreConfig c;
        CHECK(!c.recent_split && c.recent_s == saguaro::config::kRecentS,
              "recent split off, recent_s = kRecentS: %d, %.1f", (int) c.recent_split, c.recent_s);
    }

    // split on: an old chat parks before a recent one that is least recently used, and inside the old
    // group the stamp order decides (age 300 stays while age 200, used before it, goes)
    {
        const fs::path d = root / "recent_order";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 10);    // recent, stamp LRU
        stamp_age(rs[1], 200);   // old
        stamp_age(rs[2], 300);   // old, longest idle, newest stamp
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host && rs[2]->tier == conv::Tier::device,
              "old before recent, stamp inside the group: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier,
              (int) rs[2]->tier);
    }

    // all old: the stamp order alone (age 400, longest idle, stays while age 200, used before it, goes)
    {
        const fs::path d = root / "recent_all_old";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 300);
        stamp_age(rs[2], 400);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "all old: stamp order: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // all recent: the stamp order alone (age 60, longest idle, goes while age 5 stays)
    {
        const fs::path d = root / "recent_all_recent";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 60);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 5);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "all recent: stamp order: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // the exact bar: a turn ended exactly recent_s ago is still recent, so the 121 s chat parks, not the
    // 120 s one that is least recently used
    {
        const fs::path d = root / "recent_exact";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 1, 10, true));
        auto rs = make_records(st, 2);
        stamp_age(rs[0], 120);   // exactly recent_s: recent
        stamp_age(rs[1], 121);   // more than recent_s: old
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host,
              "exactly recent_s is recent: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // the switch off changes nothing: the same stamps as recent_order park the stamp LRU, recent or not
    {
        const fs::path d = root / "recent_off";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, false));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 10);
        stamp_age(rs[1], 200);
        stamp_age(rs[2], 300);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "split off: plain LRU: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // a chat being answered (busy) never parks, old and stamp LRU though it is
    {
        const fs::path d = root / "recent_busy";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        rs[0]->busy = true;
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::host,
              "busy never parks: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // a chat being saved never parks either: the next old chat goes instead
    {
        const fs::path d = root / "recent_saving";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, true));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        rs[0]->dirty = true;
        std::string err;
        CHECK(st.begin_save(*rs[0], err) && rs[0]->save, "begin_save: %s", err.c_str());
        st.settle();
        st.wait_io();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::host,
              "saving never parks: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // the switch off changes nothing, save included: the saving stamp LRU parks, as the pre-split picker
    // (busy only) picked it - the save exclusion is part of the split, not of the off path
    {
        const fs::path d = root / "recent_off_saving";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 2, 10, false));
        auto rs = make_records(st, 3);
        stamp_age(rs[0], 200);
        stamp_age(rs[1], 10);
        stamp_age(rs[2], 300);
        rs[0]->dirty = true;
        std::string err;
        CHECK(st.begin_save(*rs[0], err) && rs[0]->save, "begin_save (off): %s", err.c_str());
        st.settle();
        st.wait_io();
        CHECK(rs[0]->tier == conv::Tier::host && rs[1]->tier == conv::Tier::device && rs[2]->tier == conv::Tier::device,
              "split off: saving LRU parks as before: %d %d %d", (int) rs[0]->tier, (int) rs[1]->tier, (int) rs[2]->tier);
    }

    // no turn-end stamp yet: recent, so an old chat parks first
    {
        const fs::path d = root / "recent_unstamped";
        fs::create_directories(d);
        conv::Store st(s, mem, recent_cfg(d, 1, 10, true));
        auto rs = make_records(st, 2);
        // rs[0] keeps the epoch idle_at create() leaves it; rs[1] is old
        stamp_age(rs[1], 200);
        st.settle();
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host,
              "unstamped is recent: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // the shortfall path parks in the same order: one shortfall parks the old chat, not the stamp LRU
    {
        const fs::path d = root / "recent_shortfall";
        fs::create_directories(d);
        bool armed = false;
        int calls = 0;
        conv::StoreConfig c = recent_cfg(d, 10, 10, true);
        c.shortfall = [&](int /*dev*/, size_t /*bytes*/) -> uint64_t {
            return armed && calls++ == 0 ? 1 : 0;
        };
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 2);
        stamp_age(rs[0], 10);    // recent, stamp LRU
        stamp_age(rs[1], 200);   // old
        armed = true;
        std::string err;
        conv::Record* n = st.create(99, err);
        CHECK(n != nullptr, "create past a shortfall: %s", err.c_str());
        CHECK(rs[0]->tier == conv::Tier::device && rs[1]->tier == conv::Tier::host && n && n->tier == conv::Tier::device,
              "shortfall parks old first: %d %d", (int) rs[0]->tier, (int) rs[1]->tier);
    }

    // a windowed conversation parked at one window comes back after the window has shrunk below the parked
    // bytes' span: the oldest of them slide into the kept host tier, every position's bytes kept
    {
        model::ModelSpec ws;
        ws.info.family = "window-shrink-restore";
        ws.state = {model::StatePart{"kv", model::Tier::both, 8, 0, {}, {}, 0, 2},
                    model::StatePart{"keys", model::Tier::vram, 4, 0, {}, {}, 0, 1}};
        conv::StoreConfig c;
        c.initial_cells = 16;
        c.max_cells = 1024;
        c.window_cells = 64;
        c.host_step_cells = 32;
        c.part_dev = {0, 0};
        conv::Store st(ws, mem, c);
        std::string err;
        conv::Record* r = st.create(1, err);
        CHECK(r != nullptr && st.ensure_cells(*r, 1004, err), "window shrink: create and grow (%s)", err.c_str());
        if (r) {
            auto pat = [](size_t part, int64_t p, int64_t run, size_t i) {
                return (uint8_t) (part * 131 + p * 7 + run * 59 + i * 3);
            };
            auto cell_at = [&](const model::StatePart& sp, const model::PartView& v, int64_t p, int64_t run) {
                const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                if (p < v.split) return static_cast<uint8_t*>(v.host.base) + (size_t) (run * v.host.cells + p) * rb;
                return static_cast<uint8_t*>(v.vram.base) + (size_t) (run * v.vram.cells + p - v.split) * rb;
            };
            auto write_cells = [&](const conv::Record& rec, int64_t p0, int64_t p1) {
                for (size_t k = 0; k < ws.state.size(); ++k) {
                    const model::StatePart& sp = ws.state[k];
                    if (!sp.bytes_per_cell) continue;
                    const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                    for (int64_t p = p0; p < p1; ++p)
                        for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                            for (size_t i = 0; i < rb; ++i) cell_at(sp, rec.views[k], p, b)[i] = pat(k, p, b, i);
                }
            };
            auto bad_cells = [&](const conv::Record& rec, int64_t p1) {
                int bad = 0;
                for (size_t k = 0; k < ws.state.size(); ++k) {
                    const model::StatePart& sp = ws.state[k];
                    if (!sp.bytes_per_cell) continue;
                    const size_t rb = (size_t) (sp.bytes_per_cell / (uint64_t) std::max(1, sp.blocks));
                    for (int64_t p = 0; p < p1; ++p)
                        for (int64_t b = 0; b < std::max(1, sp.blocks); ++b)
                            for (size_t i = 0; i < rb; ++i)
                                bad += cell_at(sp, rec.views[k], p, b)[i] != pat(k, p, b, i);
                }
                return bad;
            };
            write_cells(*r, 0, 1000);
            CHECK(bad_cells(*r, 1000) == 0, "window shrink: bytes written");
            r->fed.assign(1000, 7);
            CHECK(st.park(*r, err), "window shrink: parks (%s)", err.c_str());
            CHECK(st.resize_window(16, err), "window shrink: window shrinks while parked (%s)", err.c_str());
            CHECK(st.make_resident(*r, err), "window shrink: restore after the shrink (%s)", err.c_str());
            if (r->tier == conv::Tier::device) CHECK(bad_cells(*r, 1000) == 0, "window shrink: every position's bytes kept through the restore");
             if (r->tier == conv::Tier::device) CHECK(r->views[0].split + r->views[0].vram.cells >= 1000 && r->views[0].vram.cells <= 16,
                  "window shrink: restored at the new window (split %lld, VRAM %lld)",
                  (long long) r->views[0].split, (long long) r->views[0].vram.cells);
        }
    }

    // (host-texts-144 item 3) the window's give line says one per give - a chat's and a read's or a step's under
    // a need - and nothing a user is told: it sits behind SAGUARO_DEBUG, the server's existing verbose switch
    // (the host process inherits the server's environment), while the stats count every give either way.
#ifndef _WIN32
    {
        struct CardMemory : FakeMemory {   // (a seat that reports a card: give_window's own check - the host's
            void mem_info(int, size_t* free_bytes, size_t* total_bytes) override {   // plain host seat gives nothing)
                *free_bytes = 0;
                *total_bytes = 16 << 20;
            }
            const char* name() const override { return "card"; }
        };
        model::ModelSpec wg;
        wg.info.family = "window-give-line";
        wg.state = {model::StatePart{"kv", model::Tier::both, 8, 0, {}, {}, 0, 2},
                    model::StatePart{"keys", model::Tier::vram, 4, 0, {}, {}, 0, 1}};
        const auto config = [&] {
            conv::StoreConfig c;
            c.initial_cells = 16;
            c.max_cells = 1024;
            c.window_cells = 64;
            c.window_floor = 16;
            c.host_step_cells = 32;
            c.part_dev = {0, 0};
            return c;
        };
        CardMemory mem;
        conv::Store st(wg, mem, config());
        std::string err;
        conv::Record* r = st.create(1, err);
        CHECK(r != nullptr && st.ensure_cells(*r, 300, err), "window give: create and grow (%s)", err.c_str());
        unsetenv("SAGUARO_DEBUG");
        const fs::path dq = root / "window-give-quiet";
        fs::create_directories(dq);
        uint64_t freed = 0;
        const std::string quiet = capture_stderr(dq, [&] { freed = st.give_window(0, (uint64_t) 1 << 20, 1); });
        CHECK(freed > 0, "window give: the need frees bytes");
        CHECK(st.stats().window_gives == 1, "window give: counted without SAGUARO_DEBUG (%llu)",
              (unsigned long long) st.stats().window_gives);
        CHECK(quiet.find("mem.give owner=kv-window") == std::string::npos, "window give: silent without SAGUARO_DEBUG");
        setenv("SAGUARO_DEBUG", "1", 1);
        CardMemory mem2;
        conv::Store st2(wg, mem2, config());
        std::string err2;
        conv::Record* r2 = st2.create(1, err2);
        CHECK(r2 != nullptr && st2.ensure_cells(*r2, 300, err2), "window give: create and grow again (%s)", err2.c_str());
        const fs::path dl = root / "window-give-loud";
        fs::create_directories(dl);
        uint64_t freed2 = 0;
        const std::string loud = capture_stderr(dl, [&] { freed2 = st2.give_window(0, (uint64_t) 1 << 20, 1); });
        CHECK(freed2 > 0, "window give: the need frees bytes again");
        CHECK(st2.stats().window_gives == 1, "window give: counted with SAGUARO_DEBUG=1 (%llu)",
              (unsigned long long) st2.stats().window_gives);
        CHECK(loud.find("mem.give owner=kv-window") != std::string::npos, "window give: said with SAGUARO_DEBUG=1");
        unsetenv("SAGUARO_DEBUG");
    }
#endif

    // all of it together: chats of two windowed parts, the window from full (no cap, or a cap of the whole context) to
    // small and back, parked chats, saves and restores in between; every position's bytes at every step
    for (const int64_t full : {(int64_t) 0, (int64_t) 1024, (int64_t) 4096}) {
        const fs::path d = root / ("window-cycle-" + std::to_string(full));
        fs::create_directories(d);
        model::ModelSpec ws;
        ws.info.family = "window-cycle";
        ws.state = {model::StatePart{"kv", model::Tier::both, 8, 0, {}, {}, 0, 2},
                    model::StatePart{"kv2", model::Tier::both, 4, 0, {}, {}, 0, 1}};
        constexpr int64_t kUsed = 1004;
        const auto config = [&](int64_t window) {
            conv::StoreConfig c = cfg(d, 10, 10);
            c.initial_cells = 16, c.max_cells = 1024, c.window_cells = window, c.window_floor = 8, c.host_step_cells = 32;
            c.part_dev = {0, 0};
            return c;
        };
        // the records' bytes, told apart by their first token
        const auto each = [&](const conv::Record& r, int64_t who, bool write) {
            int bad = 0;
            for (size_t k = 0; k < ws.state.size(); ++k) {
                const model::PartView& v = r.views[k];
                const int64_t runs = ws.state[k].blocks;
                const size_t rb = (size_t) ws.state[k].bytes_per_cell / (size_t) runs;
                if (v.split + v.vram.cells < kUsed) return -1;
                for (int64_t p = 0; p < kUsed; ++p)
                    for (int64_t b = 0; b < runs; ++b) {
                        uint8_t* at = p < v.split ? static_cast<uint8_t*>(v.host.base) + (size_t) (b * v.host.cells + p) * rb
                                                  : static_cast<uint8_t*>(v.vram.base) + (size_t) (b * v.vram.cells + p - v.split) * rb;
                        for (size_t i = 0; i < rb; ++i) {
                            const uint8_t want = (uint8_t) ((p * 2654435761u + (uint64_t) (who * 977 + (int64_t) k * 131 + b * 59) + i * 3) >> (i % 3));
                            if (write) at[i] = want;
                            else bad += at[i] != want;
                        }
                    }
            }
            return bad;
        };
        const auto same = [&](conv::Store& st, const char* when, int64_t cap) {
            for (conv::Record* r : st.records()) {
                if (r->tier != conv::Tier::device) continue;
                const int bad = each(*r, r->fed[0], false);
                CHECK(bad == 0, "window cycle from %lld, %s: chat %d has %d wrong bytes", (long long) full, when, r->fed[0], bad);
                if (cap) CHECK(r->views[0].vram.cells <= cap && r->views[1].vram.cells <= cap,
                               "window cycle from %lld, %s: chat %d keeps %lld / %lld cells", (long long) full, when, r->fed[0],
                               (long long) r->views[0].vram.cells, (long long) r->views[1].vram.cells);
            }
        };
        std::string err;
        conv::Store st(ws, mem, config(full));
        conv::Record* r[3] = {};
        for (int i = 0; i < 3; ++i) {
            r[i] = st.create(i + 1, err);
            CHECK(r[i] && st.ensure_cells(*r[i], kUsed, err), "window cycle: chat %d (%s)", i + 1, err.c_str());
            if (!r[i]) return 1;
            r[i]->fed.assign((size_t) kUsed, i + 1);
            CHECK(each(*r[i], i + 1, true) == 0, "window cycle: chat %d written", i + 1);
        }
        CHECK(st.park(*r[2], err), "window cycle: park (%s)", err.c_str());
        CHECK(st.resize_window(64, err), "window cycle: to 64 (%s)", err.c_str());
        same(st, "at 64", 64);
        const conv::Store::WindowFacts f = st.window_facts(0);
        CHECK(f.records == 2 && f.cell_bytes == 12, "window cycle: %lld chats, %llu bytes a position (both parts, one chat)",
              (long long) f.records, (unsigned long long) f.cell_bytes);
        for (conv::Record* x : r) CHECK(st.save(*x, err), "window cycle: save (%s)", err.c_str());
        CHECK(st.park(*r[1], err) && st.make_resident(*r[2], err), "window cycle: one goes, one comes (%s)", err.c_str());
        same(st, "the parked chat back at 64", 64);
        CHECK(st.resize_window(8, err), "window cycle: to 8 (%s)", err.c_str());
        CHECK(st.make_resident(*r[1], err), "window cycle: back at 8 (%s)", err.c_str());
        same(st, "at 8", 8);
        for (const int64_t window : {(int64_t) 8, (int64_t) 64, full}) {   // the files, in an engine started anew
            conv::Store anew(ws, mem, config(window));
            CHECK(anew.load_dir() == 3, "window cycle: three files at the start");
            for (conv::Record* x : anew.records()) CHECK(anew.make_resident(*x, err), "window cycle: from the file (%s)", err.c_str());
            CHECK(anew.records().size() == 3, "window cycle: three chats from the files");
            same(anew, "from the file", window);
            CHECK(anew.resize_window(1023, err), "window cycle: the restored grow (%s)", err.c_str());
            same(anew, "from the file, grown", 0);
            CHECK(anew.resize_window(16, err), "window cycle: the restored shrink (%s)", err.c_str());
            same(anew, "from the file, shrunk", 16);
        }
        CHECK(st.park(*r[0], err), "window cycle: park at 8 (%s)", err.c_str());
        CHECK(st.resize_window(1023, err), "window cycle: back to full (%s)", err.c_str());
        CHECK(st.make_resident(*r[0], err), "window cycle: the last one back (%s)", err.c_str());
        same(st, "full again", 0);
        for (conv::Record* x : r)
            for (const model::PartView& v : x->views)
                CHECK(x->tier == conv::Tier::device && (v.split == 0 || v.vram.cells == 1023),
                      "window cycle: chat %d is on the card as far as the widest window goes (%lld, split %lld)", x->fed[0],
                      (long long) v.vram.cells, (long long) v.split);
    }

    // durability (hunt-restart-143): a saved file is whole or refused - a flipped payload byte, a cut
    // tail, and (compat) a pre-trailer file, plus the picture keys a cut drops
    {
        const fs::path d = root / "durability";
        fs::create_directories(d);
        conv::StoreConfig wc = cfg(d, 10, 10);
        wc.append = false;   // (a file written whole: a growing one has a hash a chunk, growing_files)
        conv::Store st(s, mem, wc);
        std::string err;
        conv::Record* r = st.create(7, err);
        CHECK(r != nullptr, "durability create: %s", err.c_str());
        r->fed = {1, 2, 3};
        r->img_keys = {0x1111, 0x2222};
        std::memset(r->views[0].vram.base, 0x5a, 64);
        CHECK(st.save(*r, err), "durability save: %s", err.c_str());
        const fs::path file = fs::path(r->file);
        CHECK(fs::exists(file), "durability file exists");
        const std::string clean = read_file(file);
        // {the start takes it into the index, the chat then comes back}
        auto back = [&](const std::string& bytes) {
            std::ofstream o(file, std::ios::binary | std::ios::trunc);
            o.write(bytes.data(), (std::streamsize) bytes.size());
            o.close();
            conv::Store fresh(s, mem, cfg(d, 10, 10));
            const int n = fresh.load_dir();
            if (n != 1) return std::pair<int, bool>(n, false);
            conv::Record* x = fresh.records()[0];
            std::string why;
            const bool ok = fresh.make_resident(*x, why);
            if (ok) CHECK(x->img_keys == r->img_keys && x->fed == r->fed, "durability: the chat's own keys and tokens");
            else CHECK(why.find("checksum") != std::string::npos && fresh.records().empty() && !fs::exists(file),
                       "durability: a damaged file is named and gone (%s)", why.c_str());
            return std::pair<int, bool>(n, ok);
        };
        using P = std::pair<int, bool>;
        CHECK(back(clean) == P(1, true), "durability: clean file loads and comes back");
        // (the start reads no part: a flipped byte is found when the chat comes back, before its state is used)
        std::string flipped = clean;
        flipped[flipped.size() / 2] ^= 0x40;
        CHECK(back(flipped) == P(1, false), "durability: flipped payload byte found at the restore");
        std::string badsum = clean;
        badsum.back() ^= 1;
        CHECK(back(badsum) == P(1, false), "durability: a wrong checksum found at the restore");
        CHECK(back(clean.substr(0, clean.size() - 4)).first == 0, "durability: cut tail refused at the start");
        std::string blank = clean;   // (a power loss: the length is there, the last bytes are not)
        std::fill(blank.end() - (std::ptrdiff_t) conv::kTrailer, blank.end(), '\0');
        CHECK(back(blank).first == 0, "durability: a blank trailer refused at the start");
        const std::string before = clean.substr(0, clean.size() - conv::kTrailer);
        CHECK(back(before) == P(1, true), "durability: a file from before the trailer comes back");
        CHECK(back(before.substr(0, before.size() - 4)).first == 0, "durability: cut picture keys refused");
        CHECK(back(before.substr(0, before.size() / 2)).first == 0, "durability: half a file refused at the start");
    }

    // the checksum: in one piece or in many, the same; every byte counts
    {
        std::vector<uint8_t> v(100003);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) (i * 131 + (i >> 8));
        conv::FileHash one;
        one.update(v.data(), v.size());
        for (size_t step : {1, 7, 31, 32, 33, 4096, 65537}) {
            conv::FileHash h;
            for (size_t at = 0; at < v.size(); at += step) h.update(v.data() + at, std::min(step, v.size() - at));
            CHECK(h.digest() == one.digest() && h.total() == v.size(), "file hash in pieces of %zu", step);
        }
        for (size_t at : {(size_t) 0, (size_t) 5000, v.size() - 1}) {
            v[at] ^= 1;
            conv::FileHash h;
            h.update(v.data(), v.size());
            CHECK(h.digest() != one.digest(), "file hash: byte %zu counts", at);
            v[at] ^= 1;
        }
    }

    // the flush to the disk itself: nobody waits for it, and the file a save replaces goes only after it
    {
        const fs::path d = root / "flush";
        fs::create_directories(d);
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        int at = 0;
        fs::path first, second;
        {
            conv::StoreConfig wc = cfg(d, 10, 10);
            wc.append = false;
            conv::Store st(s, mem, wc);
            st.io()->flush_tap_ = [&] {
                std::unique_lock lk(mu);
                ++at;
                cv.notify_all();
                cv.wait(lk, [&] { return open; });
            };
            std::string err;
            conv::Record* r = st.create(7, err);
            r->fed = {1, 2, 3};
            CHECK(st.save(*r, err), "flush: the first save (%s)", err.c_str());
            first = r->file;
            {
                std::unique_lock lk(mu);
                CHECK(cv.wait_for(lk, std::chrono::seconds(20), [&] { return at == 1; }), "flush: under way");
            }
            // (the disk hangs from here on; a wait for it would hang this test)
            r->fed.push_back(4);
            r->dirty = true;
            CHECK(st.save(*r, err), "flush: the next save does not wait (%s)", err.c_str());
            second = r->file;
            CHECK(first != second && fs::exists(second), "flush: the next save is published");
            st.claim(*r);
            conv::Record* r2 = st.create(8, err);
            r2->fed = {9, 9};
            CHECK(st.save(*r2, err), "flush: another chat's save does not wait");
            st.settle();
            CHECK(fs::exists(first), "flush: the replaced file stays until the new one is on the disk");
            st.drop(*r2);   // (its flush finds no file)
            {
                std::lock_guard lk(mu);
                open = true;
            }
            cv.notify_all();
        }   // (the end does the flushes that are left)
        CHECK(!fs::exists(first) && fs::exists(second), "flush: then the replaced file goes");
    }

    // a growing file: the save has synced its data before its pointer, so it is whole while the flush still hangs; one
    // checksum a byte - the chunks' hashes, no trailer; a whole file it takes over from goes only after the flush
    if (conv::log_supported()) {
        const fs::path d = root / "flush_grown";
        fs::create_directories(d);
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
        fs::path whole, grown;
        std::string err;
        {
            conv::StoreConfig wc = cfg(d, 10, 10);
            wc.append = false;
            conv::Store st(s, mem, wc);
            conv::Record* r = st.create(7, err);
            r->fed = {1, 2, 3};
            CHECK(st.save(*r, err), "flush, grown: the whole file (%s)", err.c_str());
            whole = r->file;
        }
        {
            conv::Store st(s, mem, cfg(d, 10, 10));
            st.io()->flush_tap_ = [&] {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return open; });
            };
            CHECK(st.load_dir() == 1, "flush, grown: the whole file is read");
            conv::Record* r = st.records()[0];
            CHECK(st.make_resident(*r, err), "flush, grown: back (%s)", err.c_str());
            r->fed.push_back(4), r->dirty = true;
            CHECK(st.save(*r, err), "flush, grown: the new file (%s)", err.c_str());
            grown = r->file;
            CHECK(grown != whole && fs::exists(whole), "flush, grown: the whole file stays until the flush");
            r->fed.push_back(5), r->dirty = true;
            CHECK(st.save(*r, err) && grown == fs::path(r->file), "flush, grown: the append does not wait (%s)", err.c_str());
            const std::string b = read_file(grown);
            CHECK(b.compare(0, 8, conv::kLogMagic, 8) == 0 && b.find(std::string(conv::kTrailerMark, 8)) == std::string::npos, "flush, grown: no trailer");
            conv::LogFile f;
            conv::LogCommit c;
            CHECK(f.open(grown.string(), false) && conv::log_open(f, c, err) && c.seq == 2 && c.end == f.size(), "flush, grown: the last save reads (%s)", err.c_str());
            {
                std::lock_guard lk(mu);
                open = true;
            }
            cv.notify_all();
        }
        CHECK(!fs::exists(whole) && fs::exists(grown), "flush, grown: then the whole file goes");
    }

    // the folder's size limit: saguaro-qfn's files count to it and leave first, the oldest of them first; by age at a start
    {
        const fs::path d = root / "limit";
        fs::create_directories(d / "host");
        auto old = [&](const char* name, size_t bytes, int days) {
            std::ofstream(d / name, std::ios::binary) << std::string(bytes, 'x');
            fs::last_write_time(d / name, fs::file_time_type::clock::now() - std::chrono::hours(24 * days));
        };
        old("a.session", 30000, 9);
        old("b.sessionlog", 30000, 6);
        old("c.session", 30000, 2);
        old("notes.txt", 10, 90);   // (not a chat: never touched)
        conv::StoreConfig c = cfg(d / "host", 4, 10);
        c.old_dir = d.string();
        c.old_days = 7;
        c.dir_keep_free = 0;
        const std::string said = capture_stderr(root, [&] {
            conv::Store st(s, mem, c);
            st.load_dir();
        });
        CHECK(has(said, "2 chats saved by saguaro-qfn") && has(said, "1 saguaro-qfn chat files"), "%s", said.c_str());
        CHECK(!fs::exists(d / "a.session") && fs::exists(d / "b.sessionlog") && fs::exists(d / "c.session"), "by age");
        uint64_t one = 0;
        {
            conv::Store st(s, mem, c);
            auto rs = make_records(st, 1);
            std::string err;
            CHECK(st.save(*rs[0], err), "save: %s", err.c_str());
            one = fs::file_size(rs[0]->file);
            CHECK(fs::exists(d / "b.sessionlog"), "no limit, nothing leaves");
        }
        fs::remove_all(d / "host");
        c.dir_cap = 30000 + 2 * one;
        conv::Store st(s, mem, c);
        auto rs = make_records(st, 3);
        std::string err;
        CHECK(st.save(*rs[0], err), "save under the limit: %s", err.c_str());
        CHECK(!fs::exists(d / "b.sessionlog") && fs::exists(d / "c.session"), "the oldest old file alone");
        CHECK(st.save(*rs[1], err) && st.save(*rs[2], err), "save: %s", err.c_str());
        CHECK(!fs::exists(d / "c.session") && fs::exists(d / "notes.txt"), "the next old file");
        rs[0]->fed.push_back(7), rs[0]->dirty = true;
        CHECK(st.save(*rs[0], err), "a file written again: %s", err.c_str());
        c.dir_cap = one / 2;
        conv::Store tight(s, mem, c);
        auto ts = make_records(tight, 1);
        CHECK(!tight.save(*ts[0], err) && has(err, "size limit"), "larger than the limit: %s", err.c_str());
    }

    // the limit holds from the start (PLAN-session-cap-start-144): Store::start_room - the check a write runs
    // (dir_room), once with nothing to write. Over the limit the files leave at the start in the write's order and
    // one line says it; within it, and with no limit at all, nothing leaves; a chat in use never leaves.
    {
        const fs::path d = root / "limit_start";
        fs::create_directories(d);
        auto old = [&](const char* name, size_t bytes, int days) {
            std::ofstream(d / name, std::ios::binary) << std::string(bytes, 'x');
            fs::last_write_time(d / name, fs::file_time_type::clock::now() - std::chrono::hours(24 * days));
        };
        old("a.session", 30000, 9);
        old("b.session", 30000, 2);
        old("notes.txt", 10, 90);   // (not a chat: never touched)
        uint64_t one = 0;
        std::vector<std::string> names;
        {
            conv::StoreConfig c = cfg(d, 4, 10);
            c.old_dir = d.string();
            c.old_days = 30;   // (none leaves by age: the limit alone decides)
            c.dir_keep_free = 0;
            conv::Store st(s, mem, c);
            auto rs = make_records(st, 3);
            std::string err;
            for (conv::Record* r : rs) CHECK(st.save(*r, err), "save: %s", err.c_str());
            one = fs::file_size(rs[0]->file);
            for (const auto& e : fs::directory_iterator(d))
                if (e.path().extension() == ".sgcv") names.push_back(e.path().filename().string());
        }
        CHECK(names.size() == 3 && one > 0, "%zu files, %llu bytes", names.size(), (unsigned long long) one);
        std::sort(names.begin(), names.end());
        auto sgcv = [&](const fs::path& at) {
            std::vector<std::string> v;
            for (const auto& e : fs::directory_iterator(at))
                if (e.path().extension() == ".sgcv") v.push_back(e.path().filename().string());
            return v;
        };

        // over the limit at the start: saguaro-qfn's files first, then the oldest chats, shared openings last
        {
            conv::StoreConfig c = cfg(d, 4, 10);
            c.old_dir = d.string();
            c.old_days = 30;
            c.dir_keep_free = 0;
            c.dir_cap = one;   // (one chat's worth: two chats and both old files are over it)
            conv::Store st(s, mem, c);
            CHECK(st.load_dir() == 3, "load_dir");
            std::string err;
            const std::string said = capture_stderr(root, [&] { CHECK(st.start_room(err), "start_room: %s", err.c_str()); });
            CHECK(err.empty(), "start_room: %s", err.c_str());
            CHECK(has(said, "the session folder at the start") && has(said, "2 of saguaro-qfn's chat files and 2 saved conversations left"),
                  "%s", said.c_str());
            const auto left = sgcv(d);
            CHECK(left.size() == 1 && std::find(names.begin(), names.end(), left[0]) != names.end(), "%zu chats left", left.size());
            CHECK(!fs::exists(d / "a.session") && !fs::exists(d / "b.session") && fs::exists(d / "notes.txt"), "the old files leave first");
        }
        // within the limit: nothing leaves and nothing is said
        {
            conv::StoreConfig c = cfg(d, 4, 10);
            c.old_dir = d.string();
            c.old_days = 30;
            c.dir_keep_free = 0;
            c.dir_cap = 10 * one + 100000;
            conv::Store st(s, mem, c);
            CHECK(st.load_dir() == 1, "load_dir");
            std::string err;
            const std::string said = capture_stderr(root, [&] { CHECK(st.start_room(err), "start_room: %s", err.c_str()); });
            CHECK(err.empty() && said.empty(), "within the limit: %s / %s", err.c_str(), said.c_str());
            CHECK(st.records().size() == 1 && sgcv(d).size() == 1, "nothing leaves");
        }
        // no limit (dir_cap 0: the disk alone decides): nothing leaves however full the folder is
        {
            conv::StoreConfig c = cfg(d, 4, 10);
            c.old_dir = d.string();
            c.old_days = 30;
            c.dir_keep_free = 0;
            c.dir_cap = 0;
            conv::Store st(s, mem, c);
            CHECK(st.load_dir() == 1, "load_dir");
            std::string err;
            const std::string said = capture_stderr(root, [&] { CHECK(st.start_room(err), "start_room: %s", err.c_str()); });
            CHECK(err.empty() && said.empty(), "no limit: %s / %s", err.c_str(), said.c_str());
            CHECK(st.records().size() == 1 && sgcv(d).size() == 1, "nothing leaves");
        }
        // never a chat in use: every chat busy, the limit refuses and nothing leaves
        {
            conv::StoreConfig c = cfg(d, 4, 10);
            c.old_dir = d.string();
            c.old_days = 30;
            c.dir_keep_free = 0;
            c.dir_cap = one / 2;   // (less than one chat, and none of it may go)
            conv::Store st(s, mem, c);
            CHECK(st.load_dir() == 1, "load_dir");
            for (conv::Record* r : st.records()) r->busy = true;
            std::string err;
            const std::string said = capture_stderr(root, [&] { CHECK(!st.start_room(err), "start_room refuses"); });
            CHECK(has(err, "size limit"), "%s", err.c_str());
            CHECK(said.empty() && st.records().size() == 1 && sgcv(d).size() == 1, "a chat in use stays: %s", said.c_str());
        }
        // a disk under its reserve: the same check with the cap at 0 - the files that can cover the shortfall leave
        {
            const fs::path e = root / "limit_reserve";
            fs::create_directories(e);
            std::ofstream(e / "big.session", std::ios::binary) << std::string(2u << 20, 'x');
            fs::last_write_time(e / "big.session", fs::file_time_type::clock::now() - std::chrono::hours(48));
            conv::StoreConfig c = cfg(e, 4, 10);
            c.old_dir = e.string();
            c.old_days = 30;
            c.dir_cap = 0;
            c.dir_keep_free = 1ull << 20;   // (1 MiB kept free of a disk with 1 KiB)
            c.disk_free = [] { return 1000; };
            conv::Store st(s, mem, c);
            CHECK(st.load_dir() == 0, "load_dir");
            std::string err;
            const std::string said = capture_stderr(root, [&] { CHECK(st.start_room(err), "start_room: %s", err.c_str()); });
            CHECK(err.empty() && has(said, "1 of saguaro-qfn's chat files"), "%s / %s", said.c_str(), err.c_str());
            CHECK(!fs::exists(e / "big.session"), "the disk's reserve");
        }
    }

    // PLAN-session-cap-start-144 step 2: a chat the store created and never fed holds no tokens of its own - its file
    // is the header alone, and the line that leaves it says so with the file's size instead of "0 tokens"
    {
        const fs::path d = root / "limit_unfed";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 4, 10);
        c.dir_keep_free = 0;
        {
            conv::Store st(s, mem, c);
            std::string err;
            conv::Record* r = st.create(1, err);   // (a chat that was placed and never opened)
            CHECK(st.save(*r, err), "save of a chat with no tokens: %s", err.c_str());
            CHECK(r->fed.empty(), "the chat holds no tokens");
        }
        uint64_t n = 0;
        for (const auto& e : fs::directory_iterator(d)) n += e.file_size();
        CHECK(n > 0, "the file is there");
        c.dir_cap = 0;
        c.dir_keep_free = 100;   // (a disk with nothing free: the one file covers the shortfall and leaves)
        c.disk_free = [] { return 0; };
        conv::Store st(s, mem, c);
        CHECK(st.load_dir() == 1, "load_dir");
        CHECK(st.records()[0]->fed.empty(), "the file's own count is 0 too");
        std::string err;
        conv::Record* x = st.create(2, err);
        x->fed = {4, 5, 6};
        const std::string said = capture_stderr(root, [&] { CHECK(st.save(*x, err), "save: %s", err.c_str()); });
        CHECK(has(said, "with no tokens of its own") && !has(said, "of 0 tokens"), "%s", said.c_str());
        CHECK(st.records().size() == 1 && st.records()[0]->fed.size() == 3, "the chat with no tokens left");
    }

    // PLAN-adopt-room-144: Store::adopt is idempotent for a file the store already holds - the server listed
    // the folder the file stands in among the strays and handed it over again (or the same file is sent twice).
    // The record is the conversation: adopting it again marks it used (its stamp rises, so the folder's size
    // check leaves it last); it does not make a second record for the one file - a second would let that
    // check's drop delete the file from under the record that stays, and the chat go with it.
    {
        const fs::path d = root / "adopt_idempotent";
        fs::create_directories(d);
        conv::StoreConfig c = cfg(d, 4, 10);
        c.dir_keep_free = 0;
        conv::Store st(s, mem, c);
        std::string err;
        auto rs = make_records(st, 1);
        CHECK(st.save(*rs[0], err), "save: %s", err.c_str());
        const std::string file = rs[0]->file;
        CHECK(fs::exists(file), "the chat's file is there");
        const uint64_t before = rs[0]->stamp;
        conv::Record* again = st.adopt(file, err);
        CHECK(again == rs[0] && err.empty(), "adopting an owned file returns its record: %s", err.c_str());
        CHECK(rs[0]->stamp > before, "the adoption marked it used");
        CHECK(st.records().size() == 1, "no second record for one file: %zu", st.records().size());
        CHECK(fs::exists(file), "the file stands");
    }

    // chat-tags-145: the gateway's chat tags kept beside the record's hint - display only, saved with the
    // record, a record that goes back loses the tags past the point it went back to, and files from before
    // the tags stay readable.
    {
        const fs::path d = root / "chat_tags";
        fs::create_directories(d);
        conv::Store st(s, mem, cfg(d, 4, 10));
        std::string err;
        conv::Record* r = st.create(7, err);
        CHECK(r != nullptr, "create: %s", err.c_str());
        auto tg = [&st](conv::Record& q, std::vector<uint64_t> ts, int64_t pos) { st.tag(q, ts, pos); };
        r->fed = {1, 2, 3};
        tg(*r, {11}, 3);
        tg(*r, {12}, 5);
        tg(*r, {11}, 9);   // (a tag already there moves to the front and takes the new position)
        CHECK(r->tags.size() == 2 && r->tags[0].tag == 11 && r->tags[0].pos == 9 && r->tags[1].tag == 12 && r->tags[1].pos == 5,
              "a tag moves to the front: %zu", r->tags.size());
        tg(*r, {13}, 10);
        tg(*r, {14}, 11);
        tg(*r, {15}, 12);
        CHECK(r->tags.size() == conv::kMaxChatTags && r->tags[0].tag == 15 && r->tags[1].tag == 14 &&
                  r->tags[2].tag == 13 && r->tags[3].tag == 11,
              "the %zu used last stay: %zu", conv::kMaxChatTags, r->tags.size());
        r->fed.assign(12, 0);
        for (size_t i = 0; i < r->fed.size(); ++i) r->fed[i] = (int32_t) (i + 1);
        CHECK(st.checkpoint(*r, std::vector<int32_t>(r->fed.begin(), r->fed.begin() + 10), err), "checkpoint: %s", err.c_str());
        conv::Record* x = st.fork(*r, 10, 8, err);
        CHECK(x != nullptr && x->tags.size() == 2 && x->tags[0].tag == 13 && x->tags[0].pos == 10 && x->tags[1].tag == 11,
              "a fork keeps the tags at or before its point: %s%zu", err.c_str(), x ? x->tags.size() : 0);
        st.prune_tags(*r, 10);
        CHECK(r->tags.size() == 2 && r->tags[0].tag == 13 && r->tags[0].pos == 10 && r->tags[1].tag == 11 && r->tags[1].pos == 9,
              "a record that went back loses the tags past the point: %zu", r->tags.size());
        st.restart(*x);
        CHECK(x->tags.empty(), "a record that starts over takes no tags: %zu", x->tags.size());
        CHECK(st.save(*r, err), "save: %s", err.c_str());
        st.wait_io();
        conv::Store y(s, mem, cfg(d, 4, 10));
        int n = y.load_dir();
        CHECK(n == 1 && !y.records().empty() && y.records()[0]->tags.size() == 2 && y.records()[0]->tags[0].tag == 13 &&
                  y.records()[0]->tags[1].tag == 11,
              "the tags come back with the record: %d %zu", n, y.records().empty() ? 0 : y.records()[0]->tags.size());
        tg(*r, {16}, 12);
        CHECK(st.save(*r, err), "the next save: %s", err.c_str());
        conv::Store z(s, mem, cfg(d, 4, 10));
        n = z.load_dir();
        CHECK(n == 1 && !z.records().empty() && z.records()[0]->tags.size() == 3 && z.records()[0]->tags[0].tag == 16 &&
                  z.records()[0]->tags[0].pos == 12,
              "the growing file's newest tags read back: %d %zu", n, z.records().empty() ? 0 : z.records()[0]->tags.size());
    }

    {   // the whole file (Windows' format): the tags after the picture keys, and a file from before them reads
        const fs::path w = root / "chat_tags_whole";
        fs::create_directories(w);
        conv::StoreConfig c = cfg(w, 4, 10);
        c.append = false;
        conv::Store st(s, mem, c);
        std::string err;
        conv::Record* r = st.create(3, err);
        CHECK(r != nullptr, "create: %s", err.c_str());
        r->fed = {5, 6, 7};
        st.tag(*r, std::vector<uint64_t>{21}, 3);
        CHECK(st.save(*r, err), "save: %s", err.c_str());
        st.wait_io();
        conv::Store y(s, mem, c);
        int n = y.load_dir();
        CHECK(n == 1 && !y.records().empty() && y.records()[0]->tags.size() == 1 && y.records()[0]->tags[0].tag == 21,
              "the whole file's tags read back: %d %zu", n, y.records().empty() ? 0 : y.records()[0]->tags.size());
        // an old whole file: the tags section taken out, the trailer recomputed - it stays readable and takes no tags
        std::string body = read_file(r->file);
        CHECK(body.size() > 32, "the file is there: %zu", body.size());
        uint64_t nt = 0;
        std::memcpy(&nt, body.data() + body.size() - 24 - 8 - 16, 8);   // (the count: one tag's section is 8 + 16 bytes)
        CHECK(nt == 1, "the tags section is the last before the trailer: %llu", (unsigned long long) nt);
        body.resize(body.size() - 24 - 8 - 16 * nt);
        conv::FileHash h;
        h.update(body.data(), body.size());
        uint64_t v[2] = {body.size(), h.digest()};
        body.append(conv::kTrailerMark, 8);
        body.append(reinterpret_cast<const char*>(v), 16);
        {
            std::ofstream o(r->file, std::ios::binary | std::ios::trunc);
            o.write(body.data(), (std::streamsize) body.size());
        }
        conv::Store x(s, mem, c);
        n = x.load_dir();
        CHECK(n == 1 && !x.records().empty() && x.records()[0]->tags.empty(), "the old file is read and takes no tags: %d", n);
        if (n == 1 && !x.records().empty()) {   // (and it reads whole: the trailer's checksum holds)
            conv::Record* zr = x.records()[0];
            CHECK(x.make_resident(*zr, err), "the old file reads whole: %s", err.c_str());
            CHECK(zr->tags.empty(), "still no tags: %zu", zr->tags.size());
        }
    }

    {   // the growing file's old commit (from before the tags), built by hand: the head ends at the table
        if (conv::log_supported()) {
            const fs::path g = root / "chat_tags_log";
            fs::create_directories(g);
            const std::string path = (g / "conv-old.sgcv").string();
            {
                conv::LogFile f;
                CHECK(f.open(path, true, true) && f.lock(), "the new file opens");
                CHECK(conv::log_begin(f), "the header");
                std::vector<uint8_t> head;
                auto u64 = [&head](uint64_t v) {
                    head.insert(head.end(), reinterpret_cast<uint8_t*>(&v), reinterpret_cast<uint8_t*>(&v) + 8);
                };
                const std::string ident = "store_test";
                u64(ident.size());
                head.insert(head.end(), ident.begin(), ident.end());
                u64(9);   // the hint
                u64(0);   // no tokens of its own: the state's bytes are none, the head is what reads
                u64(0);
                u64(0);
                u64(0);
                u64(0);
                u64(0);   // the checkpoint's count - the head ends here
                std::vector<uint8_t> record;
                uint64_t table = 8 + head.size();
                record.insert(record.end(), reinterpret_cast<uint8_t*>(&table), reinterpret_cast<uint8_t*>(&table) + 8);
                record.insert(record.end(), head.begin(), head.end());
                conv::log_put_table(record, {});
                conv::LogCommit c;
                c.seq = 1;
                c.off = conv::kLogData;
                c.len = record.size();
                c.hash = conv::log_hash(record.data(), record.size());
                c.end = c.off + c.len;
                c.named = c.len;
                CHECK(f.write(record.data(), record.size(), c.off) && f.sync() && conv::log_commit(f, c), "the commit");
            }
            conv::Store st(s, mem, cfg(g, 4, 10));
            const int n = st.load_dir();
            CHECK(n == 1 && !st.records().empty() && st.records()[0]->tags.empty(),
                  "the old commit is read and takes no tags: %d", n);
        }
    }

    {   // a cut tags section: the file is dropped, it takes not half a tag
        const fs::path t = root / "chat_tags_cut";
        fs::create_directories(t);
        conv::StoreConfig c = cfg(t, 4, 10);
        c.append = false;
        conv::Store st(s, mem, c);
        std::string err;
        conv::Record* r = st.create(4, err);
        CHECK(r != nullptr, "create: %s", err.c_str());
        r->fed = {8, 9};
        st.tag(*r, std::vector<uint64_t>{31}, 2);
        CHECK(st.save(*r, err), "save: %s", err.c_str());
        st.wait_io();
        std::string body = read_file(r->file);
        CHECK(body.size() > 24 + 20, "the file is there: %zu", body.size());
        body.resize(body.size() - 24 - 20);   // (the trailer, and all but 4 bytes of the tags section)
        {
            std::ofstream o(r->file, std::ios::binary | std::ios::trunc);
            o.write(body.data(), (std::streamsize) body.size());
        }
        conv::Store y(s, mem, c);
        const std::string said = capture_stderr(t, [&] {
            const int n = y.load_dir();
            CHECK(n == 0, "the cut file is dropped: %d", n);
        });
        CHECK(has(said, "chat tags"), "%s", said.c_str());
    }

    exit_save_cases(root, s, mem);
    save_room_cases(root, s, mem);

#ifndef _WIN32
    growing_files(root);
    follow_rule(root);
#endif
    points_by_card(root);
    parked_fork(root);
    kept_point(root);
    kept_point_ram_short(root);
    restart_file_current(root, s, mem);
    direct_root_eviction(root);
    direct_fetch_counts(root);

    fs::remove_all(root);
    std::printf("store_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
