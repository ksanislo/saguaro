// runtime/conv/src/store.cpp - conv::Store (store.hpp has the design).
#include "saguaro/conv/store.hpp"

#include "saguaro/conv/file_hash.hpp"
#include "saguaro/conv/slot_grid.hpp"

#include <algorithm>
#include <map>
#include <future>
#include <functional>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <thread>
#include <utility>

namespace saguaro::conv {

namespace fs = std::filesystem;

// SAGUARO_DEBUG (host-texts-144 item 3): the server's existing verbose switch - serve/server.py's _debug_req,
// "Set SAGUARO_DEBUG=1 to enable".  The host process inherits the server's environment, so the lines that repeat
// per give stay for whoever set it, and a normal run's log carries only what a user is told.  Read per call: a
// give is rare beside the work it frees, and a run that turns the switch on keeps it on.
bool debug_lines() {
    const char* v = std::getenv("SAGUARO_DEBUG");
    return v && v[0] == '1';
}

const char* tier_name(Tier t) {
    switch (t) {
        case Tier::device: return "slot";
        case Tier::host: return "ram";
        default: return "file";
    }
}

namespace {

constexpr int kMaxRoots = 8;          // the shared openings kept (one a client and project)
constexpr int64_t kRootHint = -1;     // a root's file: the hint no conversation has (the server's ids are > 0)
constexpr char kMagic[8] = {'S', 'G', 'C', 'V', '0', '0', '0', '1'};
constexpr char kMagicPoints[8] = {'S', 'G', 'C', 'V', '0', '0', '0', '2'};   // ... with a mark and earlier restore points
constexpr uint64_t kMaxPoints = 256;
constexpr uint64_t kStage = 64ull << 20;   // chat-restore-direct-145: the most a read stages of a part at once

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

bool per_cell(const model::StatePart& p) { return p.bytes_per_cell > 0; }

// A ring's rows that count at position `pos`, and where a fixed part's bytes lie in its region, in the order they are kept.
int64_t ring_rows(const model::StatePart& p, int64_t pos) {
    return std::min(std::max<int64_t>(0, pos), std::min(p.ring_live, p.ring));
}
std::vector<std::pair<size_t, size_t>> fixed_spans(const model::StatePart& p, int64_t pos, size_t bytes) {
    if (bytes == 0) return {};
    if (p.ring <= 0) return {{0, bytes}};
    std::vector<std::pair<size_t, size_t>> out;
    const int64_t n = ring_rows(p, pos), s = (pos - n) % p.ring, a = std::min(n, p.ring - s);
    const size_t runs = (size_t) std::max(1, p.blocks), run = (size_t) p.fixed_bytes / runs, row = run / (size_t) p.ring;
    for (size_t k = 0; k < runs; ++k) {
        out.emplace_back(k * run + (size_t) s * row, (size_t) a * row);
        if (n > a) out.emplace_back(k * run, (size_t) (n - a) * row);
    }
    return out;
}

// The region a part's bytes live in: a host-only part's host region, else its vram region.
const model::PartRegion& primary(const model::StatePart& p, const model::PartView& v) {
    return p.tiers == model::Tier::host ? v.host : v.vram;
}
model::PartRegion& primary(const model::StatePart& p, model::PartView& v) {
    return p.tiers == model::Tier::host ? v.host : v.vram;
}

// each(0 .. count - 1) by up to 8 threads; false: one failed
bool on_threads(size_t count, const std::function<bool(size_t)>& each) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        try {
            for (size_t i; ok && (i = next++) < count;)
                if (!each(i)) ok = false;
        } catch (const std::exception&) { ok = false; }
    };
    std::vector<std::thread> more;
    const size_t threads = std::min<size_t>({8, count, std::max(1u, std::thread::hardware_concurrency() / 2)});
    try {
        for (size_t t = 1; t < threads; ++t) more.emplace_back(work);
    } catch (const std::system_error&) {}   // (fewer threads)
    work();
    for (std::thread& t : more) t.join();
    return ok;
}

// the file's byte ranges into fresh vectors, by up to 8 threads in 8 MiB pieces
template <class Span>
bool read_spans(const std::string& path, const std::vector<Span>& spans) {
    constexpr uint64_t kPiece = 8u << 20;
    struct Bit {
        size_t span;
        uint64_t off, n;
    };
    std::vector<Bit> pieces;
    for (size_t i = 0; i < spans.size(); ++i)
        for (uint64_t o = 0; o < spans[i].n; o += kPiece) pieces.push_back({i, o, std::min(kPiece, spans[i].n - o)});
    std::atomic<bool> ok{true};
    auto run = [&](size_t count, auto&& each) {
        std::atomic<size_t> next{0};
        auto work = [&] {
            try {
                std::ifstream in(path, std::ios::binary);
                for (size_t i; ok && (i = next++) < count;)
                    if (!each(in, i)) ok = false;
            } catch (const std::exception&) { ok = false; }   // (no memory for it: the file does not come back)
        };
        std::vector<std::thread> more;
        const size_t threads = std::min<size_t>({8, count, std::max(1u, std::thread::hardware_concurrency() / 2)});
        try {
            for (size_t t = 1; t < threads; ++t) more.emplace_back(work);
        } catch (const std::system_error&) {}   // (fewer threads)
        work();
        for (std::thread& t : more) t.join();
    };
    run(spans.size(), [&](std::ifstream&, size_t i) { spans[i].to->resize(spans[i].n); return true; });
    run(pieces.size(), [&](std::ifstream& in, size_t i) {
        const Bit& p = pieces[i];
        return in.seekg((std::streamoff) (spans[p.span].at + p.off)) &&
               in.read(reinterpret_cast<char*>(spans[p.span].to->data() + p.off), (std::streamsize) p.n);
    });
    return ok;
}

int64_t runs(const model::StatePart& p) { return std::max(1, p.blocks); }
// whole units (StatePart::unit): the cells up to `n`, and those before it
int64_t up(const model::StatePart& p, int64_t n) { const int64_t u = std::max(1, p.unit); return (n + u - 1) / u * u; }
int64_t down(const model::StatePart& p, int64_t n) { const int64_t u = std::max(1, p.unit); return n / u * u; }
size_t run_bytes(const model::StatePart& p) { return (size_t) (p.bytes_per_cell / (uint64_t) runs(p)); }

// Cells [src_off, src_off + n) of every run of `src` to cells [dst_off, ...) of `dst` (each region's runs at its
// own cells' stride - a region grown or a window slid keeps the family's run layout).
bool copy_cells(mem::PartMemory& m, const model::StatePart& p, const model::PartRegion& dst, int64_t dst_off,
                const model::PartRegion& src, int64_t src_off, int64_t n) {
    if (n <= 0) return true;
    const size_t rb = run_bytes(p);
    for (int64_t b = 0; b < runs(p); ++b) {
        char* d = static_cast<char*>(dst.base) + (size_t) (b * dst.stride() + dst_off) * rb;
        const char* x = static_cast<const char*>(src.base) + (size_t) (b * src.stride() + src_off) * rb;
        if (!m.copy(d, dst.dev, x, src.dev, (size_t) n * rb)) return false;
    }
    return true;
}

}  // namespace

// A file's content sample (QFN's session_model_fingerprint, engines/qfn/src/core/conversation_file.cpp:1146):
// its size, its first and its last MiB - a pack re-quantized or downloaded again under the same name differs.
static std::string file_sample(const fs::path& f) {
    std::error_code ec;
    const uint64_t size = fs::file_size(f, ec);
    if (ec) return "absent";
    std::ifstream in(f, std::ios::binary);
    std::vector<char> buf(1u << 20);
    const uint64_t head = std::min<uint64_t>(size, buf.size());
    uint64_t h = fnv(&size, 8);
    if (!in.read(buf.data(), (std::streamsize) head)) return "unreadable";
    h = fnv(buf.data(), (size_t) head, h);
    if (size > buf.size()) {
        const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
        in.seekg((std::streamoff) (size - tail));
        if (!in.read(buf.data(), (std::streamsize) tail)) return "unreadable";
        h = fnv(buf.data(), (size_t) tail, h);
    }
    char out[40];
    std::snprintf(out, sizeof out, "%llu:%016llx", (unsigned long long) size, (unsigned long long) h);
    return out;
}

std::string spec_identity(const model::ModelSpec& spec, const std::string& pack) {
    std::string s = spec.info.family + "|" + fs::path(pack).filename().string() + "|" + spec.info.name;
    // the pack by content: the file, or a folder's files (name order)
    std::error_code ec;
    if (fs::is_directory(pack, ec)) {
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(pack, ec))
            if (e.is_regular_file(ec)) files.push_back(e.path());
        std::sort(files.begin(), files.end());
        for (const fs::path& f : files) s += "|" + f.filename().string() + "=" + file_sample(f);
    } else {
        s += "|=" + file_sample(pack);
    }
    for (const model::StatePart& p : spec.state)
        s += "|" + p.name + ":" + std::to_string(p.bytes_per_cell) + ":" + std::to_string(p.fixed_bytes) + ":" +
             std::to_string((int) p.tiers) + (p.blocks > 1 ? ":b" + std::to_string(p.blocks) : "") +
             (p.unit > 1 ? ":u" + std::to_string(p.unit) : "") +
             (p.ring > 0 ? ":r" + std::to_string(p.ring) + "/" + std::to_string(p.ring_live) : "");
    if (!spec.state_order.empty()) s += "|order:" + spec.state_order;
    return s;
}

std::string identity_key(const std::string& identity) {
    char out[20];
    std::snprintf(out, sizeof out, "%016llx", (unsigned long long) fnv(identity.data(), identity.size()));
    return out;
}

Store::Store(const model::ModelSpec& spec, mem::PartMemory& memory, StoreConfig cfg)
    : spec_(spec), mem_(memory), cfg_(std::move(cfg)) {
    if (cfg_.max_cells <= 0) cfg_.max_cells = cfg_.initial_cells;
    cfg_.initial_cells = std::min(cfg_.initial_cells, cfg_.max_cells);
    int64_t unit = 1;
    for (const model::StatePart& p : spec_.state) unit = std::max<int64_t>(unit, p.unit);
    pad_ = unit > 1 ? 2 * unit : 0;
    cap_cells_ = (cfg_.max_cells + unit - 1) / unit * unit + pad_;
    cfg_.part_dev.resize(spec_.state.size(), 0);
    moves_.assign(spec_.state.size(), 0);
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (spec_.state[i].tiers == model::Tier::host) cfg_.part_dev[i] = -1;
    if (!cfg_.dir.empty())
        io_ = std::make_unique<SessionIo>(
            [this](void* d, const void* p, int dev, size_t n) { return mem_.copy(d, -1, p, dev, n); }, cfg_.readers, cfg_.io_tap, cfg_.io_start);
}

Store::~Store() {
    io_.reset();   // (the writer reads the records' memory)
    for (Record* r : recs_) {
        free_views(*r);
        release_kept(*r);
        delete r;
    }
    for (Place& p : places_)
        for (void* b : p.base)
            if (b != nullptr) mem_.range_close(b);
    mem_.let_go();
}

std::vector<Record*> Store::records() { return recs_; }

size_t Store::part_bytes(size_t i, int64_t used) const {
    const model::StatePart& p = spec_.state[i];
    if (p.ring > 0 && !per_cell(p)) return (size_t) ring_rows(p, used) * (size_t) (p.fixed_bytes / (uint64_t) p.ring);
    return per_cell(p) ? (size_t) up(p, std::max<int64_t>(0, used)) * p.bytes_per_cell : (size_t) p.fixed_bytes;
}

bool Store::fixed_out(size_t i, const model::PartRegion& reg, int64_t pos, std::vector<uint8_t>& out) const {
    out.resize(std::min<size_t>(part_bytes(i, pos), reg.bytes));
    uint8_t* to = out.data();
    for (const auto& [off, n] : fixed_spans(spec_.state[i], pos, out.size())) {
        if (!mem_.copy(to, -1, static_cast<const uint8_t*>(reg.base) + off, reg.dev, n)) return false;
        to += n;
    }
    return true;
}

bool Store::fixed_in(size_t i, const model::PartRegion& reg, int64_t pos, const std::vector<uint8_t>& in) const {
    if (in.size() > reg.bytes || (spec_.state[i].ring > 0 && in.size() != part_bytes(i, pos))) return false;
    const uint8_t* from = in.data();
    for (const auto& [off, n] : fixed_spans(spec_.state[i], pos, in.size())) {
        if (!mem_.copy(static_cast<uint8_t*>(reg.base) + off, reg.dev, from, -1, n)) return false;
        from += n;
    }
    return true;
}

uint64_t Store::device_bytes(const Record& r) const {
    uint64_t n = 0;
    for (size_t i = 0; i < r.views.size(); ++i)
        if (primary(spec_.state[i], r.views[i]).dev >= 0) n += primary(spec_.state[i], r.views[i]).bytes;
    return n;
}

uint64_t Store::device_bytes(const Record& r, int dev) const {
    uint64_t n = 0;
    for (size_t i = 0; i < r.views.size(); ++i)
        if (const model::PartRegion& g = primary(spec_.state[i], r.views[i]); dev >= 0 && g.dev == dev) n += g.bytes;
    return n;
}

uint64_t Store::card_bytes(int dev) const {
    uint64_t n = 0;
    for (const Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        for (size_t i = 0; i < r->views.size(); ++i) {
            if (!per_cell(spec_.state[i])) continue;
            const model::PartRegion& g = primary(spec_.state[i], r->views[i]);
            if (g.dev == dev) n += g.bytes;
        }
    }
    return n + fixed_past(dev, 0);
}

// The fixed parts' bytes on `dev`, `more` with them, past the ones booked with the load.
uint64_t Store::fixed_past(int dev, uint64_t more) const {
    if (cfg_.booked_rows <= 0) return 0;
    uint64_t have = more, booked = 0;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (per_cell(spec_.state[i]) || spec_.state[i].tiers == model::Tier::host || cfg_.part_dev[i] != dev) continue;
        booked += (uint64_t) cfg_.booked_rows * spec_.state[i].fixed_bytes;
        for (const Record* r : recs_)
            if (r->tier == Tier::device && i < r->views.size()) have += primary(spec_.state[i], r->views[i]).bytes;
    }
    return have > booked ? have - booked : 0;
}

Match Store::match(std::span<const int32_t> prompt, int64_t hint, std::span<const uint64_t> img_keys) const {
    Match best;
    bool best_hint = false;
    uint64_t best_stamp = 0;
    auto starts = [&](const std::vector<int32_t>& h) {
        return !h.empty() && h.size() < prompt.size() && std::equal(h.begin(), h.end(), prompt.begin());
    };
    // (host-pictures-141 step 4) a record's pictures are its state's: its keys must be a prefix of the
    // request's, or the request's pictures are not the ones its state was read from - another chat.  A
    // file-tier record's keys are not in memory (the index reads the header only): it passes here, and the
    // caller re-checks once the file is resident (its read loads the keys)
    auto keys_ok = [&](const Record* r) {
        if (r->tier == Tier::file) return true;
        return r->img_keys.size() <= img_keys.size() &&
               std::equal(r->img_keys.begin(), r->img_keys.end(), img_keys.begin());
    };
    for (Record* r : recs_) {
        if (r->busy || r->root || !keys_ok(r)) continue;
        int64_t len = 0;
        bool ck = false;
        if (starts(r->fed)) len = (int64_t) r->fed.size();
        else if (starts(r->ckpt_tokens)) len = (int64_t) r->ckpt_tokens.size(), ck = true;
        if (!r->points.empty() && (len == 0 || ck)) {   // the deepest earlier point the prompt still goes through
            const size_t n = std::min(r->fed.size(), prompt.size());
            const int64_t same = std::mismatch(r->fed.begin(), r->fed.begin() + (std::ptrdiff_t) n, prompt.begin()).first - r->fed.begin();
            // (a marked state for a prompt below ModelSpec::long_from: only what saves a long read)
            const bool pass = r->mark && (int64_t) prompt.size() <= spec_.long_from;
            // (gl-edit-reuse-144: a point gives its fixed parts plus the record's cells under them - a point
            // past what a device record still holds (its cells gone, a window that recycles) is refused and
            // the one before stands.  A parked or filed record's cells come back whole with it (make_resident
            // / fetch refuse a record whose file does not read), so they pass here.)
            for (const Point& q : r->points)
                if (q.pos > len && q.pos <= same && q.pos < (int64_t) prompt.size() &&
                    (r->tier != Tier::device || q.pos <= r->cells) && !(pass && q.pos < 32768))
                    len = q.pos, ck = true;
        }
        if (len == 0) continue;
        const bool hm = hint != 0 && r->hint == hint;
        if (!best.rec || len > best.reuse || (len == best.reuse && hm && !best_hint) ||
            (len == best.reuse && hm == best_hint && r->stamp > best_stamp)) {
            best.rec = r;
            best.reuse = len;
            best.from_ckpt = ck;
            best.mode = "continue";
            best_hint = hm;
            best_stamp = r->stamp;
        }
    }
    return best;
}

// A card allocation within the host's budget (F5, book as used): past it the idle device conversations park, in
// idle_device_pick's order (never `self`, the one allocating) - --resident may keep more of them on the cards than
// the plan's rows - and what is still short the host's make_room gives (the family's expert cache). A card that
// refuses anyway gets make_room once more, then the same parking, retried after each.
Record* Store::idle_device_pick(const Record* self) const {
    const auto now = this->now();
    auto old = [&](const Record* x) {
        return cfg_.recent_split && x->idle_at != std::chrono::steady_clock::time_point{} &&
               std::chrono::duration<double>(now - x->idle_at).count() > cfg_.recent_s;
    };
    auto better = [&](const Record* x, const Record* v) {
        if (!cfg_.recent_split) return x->stamp < v->stamp;
        if (old(x) != old(v)) return old(x);   // old (rank 3) before recent (rank 6)
        return x->stamp < v->stamp;   // inside a group: the least recently used, as before
    };
    Record* v = nullptr;
    for (Record* x : recs_) {
        // Off: only `busy` excludes, exactly as lru_idle_device did before the split. The save/fetch
        // exclusion is part of the split, so the switch off changes nothing.
        if (x == self || x->busy || x->tier != Tier::device || (cfg_.recent_split && (x->save || x->fetch))) continue;
        if (!v || better(x, v)) v = x;
    }
    return v;
}

bool Store::park_for_room(const Record* self) {
    Record* v = idle_device_pick(self);
    if (!v) return false;
    std::string err;
    if (!park(*v, err)) drop(*v);
    ++stats_.short_parks;
    return true;
}

bool Store::give_card() {
    std::vector<Record*> idle;
    for (Record* r : recs_)
        if (r->tier == Tier::device && !r->busy && !r->root && !r->save && !r->fetch) idle.push_back(r);
    std::sort(idle.begin(), idle.end(), [](const Record* a, const Record* b) { return a->stamp < b->stamp; });
    for (Record* r : idle) {
        const uint64_t id = r->id, n = device_bytes(*r);
        const size_t tokens = r->fed.size();
        std::string err;
        if (!rest(*r, err)) continue;
        for (const int d : cfg_.part_dev)   // (what it held is the model's to use, not a next chat's)
            if (d >= 0) (void) mem_.reclaim(d);
        ++stats_.short_parks;
        std::fprintf(stderr, "[host] conv: idle chat %llu (%zu tokens) leaves the cards for a read or a step: %.0f MiB\n",
                     (unsigned long long) id, tokens, (double) n / (1 << 20));
        return true;
    }
    return false;
}

// The card's own word: past card_floor it counts as refused (another process may have taken what the plan left).
void* Store::card_take(int dev, size_t bytes, const Take& take) {
    if (cfg_.card_floor) {
        size_t fr = 0, tot = 0;
        const auto low = [&] { return mem_.mem_info(dev, &fr, &tot), tot && fr < bytes + cfg_.card_floor; };
        if ((take || !mem_.holds(dev, bytes)) && low() && (!mem_.reclaim(dev) || low())) return nullptr;
    }
    return take ? take() : mem_.alloc(dev, bytes);
}

void* Store::dev_alloc(int dev, size_t bytes, const Record* self, bool fixed, const Take& take) {
    if (dev < 0) return mem_.alloc(dev, bytes);
    // (what the budget has to find: a booked row's fixed part has its room)
    const auto ask = [&] { return fixed && cfg_.booked_rows > 0 ? (size_t) (fixed_past(dev, bytes) - fixed_past(dev, 0)) : bytes; };
    const uint64_t conv = self ? self->id : 0;
    // SAGUARO_HOST_WINDOW_GROWS: under a need the window gives back FIRST - the budget's shortfall before the
    // idle parking, the card's refusal before the cache gives way again (the window is performance-only; the
    // cache's slots are experts a decode is waiting for). Soft: its own shortage is not this allocation's.
    const auto give = [&](size_t want) {
        const bool s = short_;
        if (cfg_.window_give) cfg_.window_give(dev, want, conv);
        short_ = s;
    };
    if (cfg_.shortfall)
        while (ask() > 0 && cfg_.shortfall(dev, ask()) > 0) {
            give(cfg_.shortfall(dev, ask()));
            if (!park_for_room(self)) break;
        }
    if (cfg_.make_room && ask() > 0) cfg_.make_room(dev, ask(), false, conv);
    if (void* b = card_take(dev, bytes, take)) return b;
    give(bytes);
    if (void* b = card_take(dev, bytes, take)) return b;
    if (cfg_.make_room) {
        cfg_.make_room(dev, bytes, true, conv);
        if (void* b = card_take(dev, bytes, take)) return b;
    }
    while (park_for_room(self))
        if (void* b = card_take(dev, bytes, take)) return b;
    return nullptr;
}

bool Store::alloc_views(Record& r, int64_t cells, std::string& err) {
    short_ = false;
    r.views.assign(spec_.state.size(), model::PartView{});
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        const int dev = p.tiers == model::Tier::host ? -1 : cfg_.part_dev[i];
        const int64_t pc = up(p, windowed(i) ? std::min(cells, cfg_.window_cells) : cells);   // (the window's cap)
        const size_t bytes = per_cell(p) ? (size_t) pc * p.bytes_per_cell : (size_t) p.fixed_bytes;
        if (pinned(i) && i < r.kept.size() && r.kept[i].base) {   // (a parked one's is still there)
            r.views[i].host = std::exchange(r.kept[i], model::PartRegion{});
            r.views[i].split = r.views[i].host.cells;
            continue;
        }
        bool none = true;
        void* b = in_place(i) ? place_part(r, i, pc, none) : nullptr;
        const bool placed = !none;
        if (none) b = pinned(i) ? host_alloc(bytes) : dev_alloc(dev, bytes, &r, !per_cell(p));
        if (!b) {
            short_ = true;
            err = "conv: no memory for part " + p.name + " (" + std::to_string(bytes) + " bytes on " +
                  (dev < 0 ? std::string("the host") : "device " + std::to_string(dev)) + ")";
            for (size_t k = 0; k < i && k < r.kept.size(); ++k)   // (the parked record keeps what it had)
                if (pinned(k) && r.kept_split[k] > 0) r.kept[k] = std::exchange(r.views[k].host, model::PartRegion{});
            free_views(r);
            return false;
        }
        model::PartView& v = r.views[i];
        model::PartRegion& reg = primary(p, v);
        reg.base = b;
        reg.bytes = bytes;
        reg.cells = per_cell(p) ? pc : 0;
        reg.dev = dev;
        reg.run_cells = placed ? std::max<int64_t>(1, up(p, cap())) : 0;
        if (per_cell(p) && p.tiers == model::Tier::host) v.split = pc;   // a host-only part: all of it below split
    }
    r.tier = Tier::device;
    recount(r);
    return true;
}

void Store::free_views(Record& r) {
    for (size_t i = 0; i < r.views.size(); ++i) {
        model::PartRegion& reg = primary(spec_.state[i], r.views[i]);
        release_region(i, reg);
        model::PartRegion& h = r.views[i].host;   // a windowed part's host region
        if (windowed(i) && h.base) mem_.release_pinned(h.base);
        if (windowed(i)) h = model::PartRegion{}, r.views[i].split = 0;
    }
    r.views.clear();
    r.cells = 0;
}

bool Store::pinned(size_t i) const {
    const model::StatePart& p = spec_.state[i];
    return per_cell(p) && p.tiers == model::Tier::host && p.pinned;
}

// QFN's host_make_room (engines/qfn/src/core/layer.cpp): a pin is accepted while any RAM is left and the kernel then ends
// the process, so the room is made first - the experts' copies, then the idle conversations' clean ones - and judged.
bool Store::host_room(size_t bytes) {
    if (!cfg_.keep_bytes || !cfg_.host_free) return true;
    uint64_t room = cfg_.host_free();
    if (bytes > room && give_undo() > 0) room = cfg_.host_free();
    // (what a chat gave up may still be kept beside a step: it goes back first, and again after the copies)
    if (bytes > room && mem_.freed(-1) > 0 && mem_.reclaim(-1)) room = cfg_.host_free();
    if (bytes > room && cfg_.host_give && cfg_.host_give(bytes - room) > 0) room = cfg_.host_free();
    if (bytes > room && give_saved_copies((size_t) (bytes - room)) > 0) (void) mem_.reclaim(-1), room = cfg_.host_free();
    if (bytes <= room) return over_ = 0, true;
    // QFN's host_make_room lets a copy's first step pass its gate: a little of the reserve, while an idle chat's
    // memory is there to follow (settle sends it to its file)
    constexpr uint64_t kOver = 256ull << 20;
    const uint64_t more = over_ + (bytes - room);
    if (more > kOver || std::none_of(recs_.begin(), recs_.end(), [&](const Record* r) { return !r->busy && r->tier != Tier::file && host_held(*r) > 0; }))
        return false;
    over_ = more;
    return true;
}

// A pinned host region's memory; refused: the idle conversations' clean copies leave for their files first.
void* Store::host_alloc(size_t bytes) {
    if (!host_room(bytes)) return nullptr;
    if (void* b = mem_.alloc_pinned(bytes)) return b;
    return give_saved_copies(bytes) > 0 ? mem_.alloc_pinned(bytes) : nullptr;
}

void Store::release_region(size_t i, model::PartRegion& reg) {
    if (reg.base && reg.run_cells > 0) (void) mem_.range_fit(reg.base, 0);   // (a card's later fixed parts: the first one's to give)
    else
    if (reg.base && pinned(i)) mem_.release_pinned(reg.base);
    else if (reg.base) mem_.release(reg.base, reg.dev);
    reg = model::PartRegion{};
}

// The place whose addresses the record's in-place parts take: the one it had, else the first no other in memory has (one
// a saved conversation had last of all), so a chat that comes back, or the next one, meets the same addresses.
int Store::place_of(Record& r) {
    const auto held = [&](int p, bool files) {
        return std::any_of(recs_.begin(), recs_.end(), [&](const Record* q) { return q != &r && q->place == p && (files || q->tier != Tier::file); });
    };
    if (r.place >= 0 && !held(r.place, false)) return r.place;
    r.place = -1;
    for (const bool files : {true, false})
        for (int p = 0; r.place < 0 && p < (int) places_.size(); ++p)
            if (!held(p, files)) r.place = p;
    if (r.place < 0) {
        r.place = (int) places_.size();
        places_.push_back({std::vector<void*>(spec_.state.size(), nullptr)});
    }
    return r.place;
}

void* Store::place_part(Record& r, size_t i, int64_t cells, bool& none) {
    const model::StatePart& p = spec_.state[i];
    none = true;
    if (moves_[i]) return nullptr;
    const int dev = p.tiers == model::Tier::host ? -1 : cfg_.part_dev[i];
    // (a card's fixed parts lie in one range: each alone would round up to a whole chunk)
    size_t own = i, off = 0, all = 0;
    if (!per_cell(p)) {
        bool first = true;
        for (size_t k = 0; k < spec_.state.size(); ++k) {
            if (!in_place(k) || per_cell(spec_.state[k]) || cfg_.part_dev[k] != dev) continue;
            if (std::exchange(first, false)) own = k;
            if (k < i) off = all + (size_t) ((spec_.state[k].fixed_bytes + 255) & ~255ull);
            all += (size_t) ((spec_.state[k].fixed_bytes + 255) & ~255ull);
        }
        if (moves_[own]) return nullptr;
    }
    const size_t rb = per_cell(p) ? run_bytes(p) : 0, want = per_cell(p) ? (size_t) cells * rb : all;
    void*& base = places_[(size_t) place_of(r)].base[own];
    if (base == nullptr) base = mem_.range_open(dev, per_cell(p) ? runs(p) : 1, per_cell(p) ? (size_t) up(p, cap()) * rb : all);
    if (base == nullptr) {
        moves_[own] = 1;
        return nullptr;
    }
    none = false;
    placed_ = true;
    const size_t more = mem_.range_more(base, want);
    void* const at = base;
    const Take fit = [&]() -> void* { return mem_.range_fit(at, want) ? at : nullptr; };
    void* got = at;
    if (more > 0) {
        if (dev >= 0) got = dev_alloc(dev, more, &r, !per_cell(p), fit);
        else if (!host_room(more)) got = nullptr;
        else if (got = fit(); got == nullptr && give_saved_copies(more) > 0) got = fit();
    } else got = fit();   // (all of it there: a place let go beside a step is claimed, or the quiet moment takes it from under the chat)
    return got != nullptr ? static_cast<char*>(got) + off : nullptr;
}

// Doubled from the first size; a state with pinned host parts (it may run to a million positions) in steps of 131072
// from there on, so its memory follows its length.
int64_t Store::cells_for(int64_t need) const {
    constexpr int64_t kStep = 131072;
    int64_t cells = std::max<int64_t>(1, cfg_.initial_cells);
    if (placed_) return std::min((need + cells - 1) / cells * cells, cap());   // (a step more copies nothing)
    const bool steps = std::any_of(spec_.state.begin(), spec_.state.end(), [](const model::StatePart& p) { return p.pinned; });
    while (cells < need && !(steps && cells >= kStep)) cells *= 2;
    if (cells < need) cells = (need + kStep - 1) / kStep * kStep;
    return std::min(cells, cap());
}

bool Store::windowed(size_t i) const { return windowed_at(i, cfg_.window_cells); }

bool Store::windowed_at(size_t i, int64_t window) const {
    const model::StatePart& p = spec_.state[i];
    return per_cell(p) && p.tiers == model::Tier::both && window > 0 && window < cfg_.max_cells;
}

// The positions every per-cell part holds: the least of each one's (split + its VRAM cells).
void Store::recount(Record& r) {
    int64_t c = -1;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        if (!per_cell(p)) continue;
        const int64_t h = r.views[i].split + r.views[i].vram.cells;   // (a host-only part: split = its cells)
        c = c < 0 ? h : std::min(c, h);
    }
    r.cells = c < 0 ? cfg_.max_cells : c;
}

// A windowed part's host region able to hold `cells` positions: host_step_cells, doubling, capped at the context
// (kv_host_growth.hpp's start + steps); the runs re-strided into the larger region.  `taken` (chat-restore-direct-145):
// the region is only taken - the read fills it, there is nothing to copy from.
bool Store::host_reserve(Record& r, size_t i, int64_t cells, std::string& err, bool taken) {
    model::PartRegion& h = r.views[i].host;
    if (cells <= h.cells) return true;
    const model::StatePart& p = spec_.state[i];
    int64_t nc = std::max(h.cells, std::max<int64_t>(1, cfg_.host_step_cells));
    while (nc < cells) nc *= 2;
    nc = std::max(std::min(nc, cap()), cells);   // (never less than asked)
    const size_t bytes = (size_t) nc * p.bytes_per_cell;
    void* b = host_room(bytes) ? mem_.alloc_pinned(bytes) : nullptr;
    model::PartRegion fresh{b, bytes, nc, -1};
    short_ = !b;
    if (!b || (!taken && !copy_cells(mem_, p, fresh, 0, h, 0, r.views[i].split))) {
        if (b) mem_.release_pinned(b);
        err = "conv: no host memory for part " + p.name + "'s host tier (" + std::to_string(bytes) + " bytes)";
        return false;
    }
    if (h.base) mem_.release_pinned(h.base);
    h = fresh;
    return true;
}

// Before a call that ends at `need`: every windowed part whose window ends below it slides - its oldest cells
// to the host region, so [need - window / 2, need) sits on the card (nc_state.cpp's PartArena::ensure).
bool Store::slide(Record& r, int64_t need, std::string& err) {
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed(i)) continue;
        const model::StatePart& p = spec_.state[i];
        model::PartView& v = r.views[i];
        const int64_t c = v.vram.cells;
        if (need <= v.split + c) continue;
        // (the new split never falls below what covers `need`: a window of less than two units would round the
        //  centring formula down onto the unit the window already stands on - the shift then falls to 0, the loop
        //  below turns for ever and the request hangs; past two units [need - c, need - c / 2] holds a whole unit,
        //  so the max changes nothing there)
        const int64_t ns = std::max(down(p, need - c / 2), up(p, need - c));
        const int64_t mv = ns - v.split;
        if (!host_reserve(r, i, ns, err)) return false;
        if (!copy_cells(mem_, p, v.host, v.split, v.vram, 0, std::min(mv, c))) {
            err = "conv: the slide of part " + p.name + " to the host failed";
            return false;
        }
        // the window's rest moves down in place, in pieces no longer than the shift (a device copy may not overlap
        // itself; a piece's source starts past its destination's end) - no second window held (a slide has
        // mv > c / 2, so it is one piece)
        for (int64_t off = 0; off < c - mv; off += mv)
            if (!copy_cells(mem_, p, v.vram, off, v.vram, off + mv, std::min(mv, c - mv - off))) {
                err = "conv: the slide of part " + p.name + "'s window failed";
                return false;
            }
        v.split = ns;
    }
    return true;
}

Record* Store::take_over(int64_t hint) {
    if (!cfg_.take_over || !placed_) return nullptr;
    int dev = 0;
    int64_t cells = 0;   // what a new one holds
    for (const model::StatePart& p : spec_.state)
        if (per_cell(p)) cells = std::max(cells, up(p, cfg_.initial_cells));
    Record* v = nullptr;
    for (Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        ++dev;
        // (a short one: the new one has all its cells, and the copy takes less time than windows captured anew)
        if (r->busy || r->save || r->root || r->cells > 4 * cells || r->fed.empty()) continue;
        if (!v || r->stamp < v->stamp) v = r;
    }
    if (!v || dev < cfg_.resident || !can_park(*v)) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<uint8_t>> b(spec_.state.size());
    std::string err;
    for (size_t i = 0; i < b.size(); ++i)
        if (windowed(i) || !part_to_host(*v, i, 0, b[i], err)) return nullptr;
    auto* r = new Record;
    r->id = next_id_++;
    r->hint = hint;
    r->views = std::move(v->views);
    r->place = std::exchange(v->place, -1);
    r->cells = std::exchange(v->cells, 0);
    v->views.clear();
    v->parked = std::move(b);
    v->tier = Tier::host;
    for (const auto& x : v->parked) stats_.park_bytes += x.size();
    ++stats_.parks, ++stats_.take_overs;
    stats_.park_ms += ms_since(t0);
    touch(*r);
    recs_.push_back(r);
    return r;
}

Record* Store::create(int64_t hint, std::string& err) {
    auto* r = new Record;
    r->id = next_id_++;
    r->hint = hint;
    if (!alloc_views(*r, cfg_.initial_cells, err)) {
        delete r;
        return nullptr;
    }
    touch(*r);
    recs_.push_back(r);
    return r;
}

// ---- SAGUARO_HOST_WINDOW_GROWS: the window's elasticity (ref/ELASTIC-HOST-PLAN.md step 7). The cap
// (StoreConfig::window_cells) moves at the host's quiet point (resize_window) and gives under a need
// (give_window, asked by dev_alloc); the numbers and the order are the host's (host_plan.hpp's WindowGrow /
// WindowElastic - QFN's, named there). One owner: the sched thread (the Store's rule) - no locks.
// Recorded steps stay valid or are dropped safely (PLAN step 3): a move only ever touches an idle record - a busy
// one keeps the window it has (a step under way points into its regions), and a record's save under way stops
// before its regions move (claim: the record stays dirty, saved after its next turn - dropped safely, redone).
// The allocating record is never moved by its own need's give: create registers the record after alloc_views, and
// make_resident / ensure_cells run on a record a row already holds (find_state sets busy before open). The
// families' recorded steps hold no K/V pointers: Glimmer's stages take their slots at every launch
// (models/glimmer/glm_model.cpp), NemoChonk's capture is off until its positions move to the device
// (models/nemochonk/model/nc_model.cpp).

uint64_t Store::window_bytes(int dev) const {
    uint64_t n = 0;
    for (const Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        for (size_t i = 0; i < spec_.state.size(); ++i)
            if (windowed(i) && cfg_.part_dev[i] == dev)
                n += (uint64_t) r->views[i].vram.cells * spec_.state[i].bytes_per_cell;
    }
    return n;
}

uint64_t Store::window_bytes_all() const {
    uint64_t n = 0;
    for (const Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        for (size_t i = 0; i < spec_.state.size(); ++i)
            if (windowed(i)) n += (uint64_t) r->views[i].vram.cells * spec_.state[i].bytes_per_cell;
    }
    return n;
}

uint64_t Store::window_bytes_at(int dev, int64_t window) const {
    uint64_t n = 0;
    for (const Record* r : recs_) {
        if (r->tier != Tier::device) continue;
        for (size_t i = 0; i < spec_.state.size(); ++i) {
            if (!windowed_at(i, window) || cfg_.part_dev[i] != dev) continue;
            const int64_t c = r->views[i].vram.cells;
            // a busy record keeps the region it has (a step under way may point into it); an idle one's region
            // moves toward the cap - shrinks only here (the give's projection; a grow never runs under it)
            const int64_t t = r->busy ? c : std::min<int64_t>(c, std::min(r->cells, window));
            n += (uint64_t) t * spec_.state[i].bytes_per_cell;
        }
    }
    return n;
}

Store::WindowFacts Store::window_facts(int dev) const {
    WindowFacts f;
    f.cap = cfg_.window_cells;
    f.bytes = window_bytes(dev);
    bool cell_bytes_done = false;   // cell_bytes is ONE record's per-cell bytes, not per record
    for (const Record* r : recs_) {
        if (r->tier != Tier::device || r->busy) continue;
        bool any = false;
        for (size_t i = 0; i < spec_.state.size(); ++i) {
            if (!windowed(i) || cfg_.part_dev[i] != dev) continue;
            any = true;
            if (!cell_bytes_done) f.cell_bytes += spec_.state[i].bytes_per_cell;
            const int64_t c = r->views[i].vram.cells;
            const int64_t t = std::min(r->cells, cfg_.max_cells - 1);
            f.room += (uint64_t) std::max<int64_t>(0, t - c) * spec_.state[i].bytes_per_cell;
        }
        if (any) {
            ++f.records;
            cell_bytes_done = true;
        }
    }
    return f;
}

// One record's windowed regions toward a cap of `window` cells (resize_window / give_window's move): a grow pulls
// cells back from the host tier into a larger region, a shrink gives the oldest cells to the host tier and the
// VRAM back. The record's held positions (split + vram.cells, per part) are conserved; false + err when a move
// failed (the record keeps the window it has - the parts before it may have moved, harmless: recount takes the
// least, as ensure_cells' comment says). The new regions are allocated straight from the seat (not through
// dev_alloc - no give recursion): a refusal leaves the record as it is (the transient is the plan's, as the
// gap table's row says; Glimmer's tier holds the same order - models/glimmer/glm_kv_tier.hpp:20-24).
bool Store::move_record_window(Record& r, int64_t window, std::string& err) {
    if (r.busy) return true;   // a record a row holds keeps the window it has: a step under way points into its
                               // regions (the guarantee lives here, not in the callers - every move goes through)
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed_at(i, window)) continue;   // the TARGET cap: windowed() reads the old cap, so a resize
                                                 // from 0 / >= max_cells would move nothing at all
        const model::StatePart& p = spec_.state[i];
        model::PartView& v = r.views[i];
        model::PartRegion& reg = v.vram;
        const int64_t c = reg.cells;
        const int64_t want = down(p, std::min(r.cells, window));
        if (want == c) continue;
        claim(r);   // its save under way stops before the regions move (the record stays dirty)
        if (want > c) {   // the grow: the host tier's cells back onto the card
            const int64_t pull = std::min(want - c, v.split);
            if (pull <= 0) continue;   // (nothing on the host tier to bring back)
            const int64_t nc = c + pull;
            const size_t bytes = (size_t) nc * p.bytes_per_cell;
            void* b = mem_.alloc(reg.dev, bytes);
            if (!b) {
                err = "conv: no memory for part " + p.name + "'s window grow (" + std::to_string(bytes) + " bytes)";
                return false;
            }
            const model::PartRegion fresh{b, bytes, nc, reg.dev};
            if (!copy_cells(mem_, p, fresh, 0, v.host, v.split - pull, pull) ||
                !copy_cells(mem_, p, fresh, pull, reg, 0, c)) {
                mem_.release(b, reg.dev);
                err = "conv: the window's grow of part " + p.name + " failed";
                return false;
            }
            mem_.release(reg.base, reg.dev);
            reg = fresh;
            v.split -= pull;
            recount(r);
        } else {   // the shrink: the oldest cells out to the host tier, the VRAM back
            // (a window near the context's end reaches past it: those cells are no positions, they are not moved)
            const int64_t mv = std::clamp<int64_t>(cap() - want - v.split, 0, c - want);
            const int64_t ns = v.split + mv;
            if (!host_reserve(r, i, ns, err)) return false;
            if (!copy_cells(mem_, p, v.host, v.split, reg, 0, mv)) {
                err = "conv: the window's shrink of part " + p.name + " to the host failed";
                return false;
            }
            const size_t bytes = (size_t) want * p.bytes_per_cell;
            void* b = mem_.alloc(reg.dev, bytes);
            if (!b) {
                // (the host tier already holds the cells: the record keeps the larger region - it gives nothing)
                err = "conv: no memory for part " + p.name + "'s window shrink (" + std::to_string(bytes) + " bytes)";
                return false;
            }
            const model::PartRegion fresh{b, bytes, want, reg.dev};
            if (!copy_cells(mem_, p, fresh, 0, reg, mv, want)) {
                mem_.release(b, reg.dev);
                err = "conv: the window's shrink of part " + p.name + " failed";
                return false;
            }
            mem_.release(reg.base, reg.dev);
            reg = fresh;
            v.split = ns;
            recount(r);
        }
    }
    return true;
}

bool Store::resize_window(int64_t window, std::string& err) {
    const int64_t lo = std::max<int64_t>(1, cfg_.window_floor);
    const int64_t hi = std::max<int64_t>(lo, cfg_.max_cells - 1);
    window = std::min(std::max(window, lo), hi);
    const int64_t from = cfg_.window_cells;
    const uint64_t before = window_bytes_all();
    bool ok = true;
    std::string why;
    for (Record* r : recs_) {
        if (r->tier != Tier::device) continue;   // (a busy record keeps its window: move_record_window's rule)
        if (!move_record_window(*r, window, why)) ok = false;
    }
    cfg_.window_cells = window;
    if (window > from) {   // (the quiet point's grow; a give's resize shrinks - give_window says so)
        const uint64_t after = window_bytes_all();
        ++stats_.window_grows;
        stats_.window_grow_bytes += after > before ? after - before : 0;   // the bytes the window took onto the cards
    }
    if (!ok) err = why;
    return ok;
}

uint64_t Store::give_window(int dev, uint64_t want, uint64_t conv) {
    if (!want || cfg_.window_cells <= 0) return 0;
    const int64_t lo = std::max<int64_t>(1, cfg_.window_floor);
    if (cfg_.window_cells <= lo) return 0;
    const uint64_t now = window_bytes(dev);
    if (!now) return 0;
    // the widest cap that frees at least `want` on `dev`: window_bytes_at(dev, w) grows with w, so the largest w
    // under the ask is a binary search over [lo, cap] (widest_window's shape); a cap that frees less than `want`
    // anyway (busy records hold what they have) takes the floor - the window shrinks as far as it can and the
    // need's rest comes from the next give-way.
    int64_t target = lo;
    if (want < now) {
        const uint64_t under = now - want;   // window_bytes_at must come in under this
        if (window_bytes_at(dev, lo) <= under) {
            int64_t l = lo, h = cfg_.window_cells;
            while (l < h) {
                const int64_t mid = (l + h + 1) / 2;
                if (window_bytes_at(dev, mid) <= under) l = mid;
                else h = mid - 1;
            }
            target = l;
        }
    }
    // The shrink's transient: the new region is taken while the old one is still held (the seat's plain
    // allocations - QFN's VMM unmap has none), so the widest cap that frees the ask may not fit the card's free
    // - and a narrower cap frees MORE and its new region is smaller. The target is the widest cap under both
    // bounds: the ask's (the search above) and the free's (every idle record's new regions counted together -
    // the conservative peak; a move the card still refuses leaves its record as it is, soft). The seat that
    // says nothing about the card (the host seat's 0, 0) gets no give: there is no card to give back to.
    size_t fr = 0, tot = 0;
    mem_.mem_info(dev, &fr, &tot);
    if (!tot) return 0;
    if (target > lo) {
        const auto transient_at = [&](int64_t w) {
            uint64_t n = 0;
            for (const Record* r : recs_) {
                if (r->tier != Tier::device || r->busy) continue;
                for (size_t i = 0; i < spec_.state.size(); ++i)
                    if (windowed_at(i, w) && cfg_.part_dev[i] == dev)
                        n += (uint64_t) std::min<int64_t>(r->cells, w) * spec_.state[i].bytes_per_cell;
            }
            return n;
        };
        if (transient_at(target) > fr) {
            int64_t l = lo, h = target;
            while (l < h) {
                const int64_t mid = (l + h + 1) / 2;
                if (transient_at(mid) <= fr) l = mid;
                else h = mid - 1;
            }
            target = l;
        }
    }
    const uint64_t before = now;
    std::string err;
    resize_window(target, err);
    const uint64_t after = window_bytes(dev);
    const uint64_t freed = before > after ? before - after : 0;
    if (freed) {
        ++stats_.window_gives;
        stats_.window_give_bytes += freed;
        if (debug_lines())   // (host-texts-144 item 3: one line per give repeats per chat and per read or step
                             // under a need and tells a user nothing - the stats count it either way)
            std::fprintf(stderr, "[host] card %d: mem.give owner=kv-window bytes=%llu (%.2f MiB) for_conv=%llu - "
                                 "the window gives first\n",
                         dev, (unsigned long long) freed, (double) freed / (1 << 20), (unsigned long long) conv);
    }
    return freed;
}

bool Store::ensure_cells(Record& r, int64_t need, std::string& err) {
    short_ = false;
    if (need + pad_ <= r.cells) return true;
    if (need > cfg_.max_cells) {
        err = "conv: the conversation needs " + std::to_string(need) + " positions, the context is " +
              std::to_string(cfg_.max_cells);
        return false;
    }
    bool move = false;
    for (size_t i = 0; i < spec_.state.size(); ++i)
        move = move || (per_cell(spec_.state[i]) && primary(spec_.state[i], r.views[i]).run_cells == 0);
    if (move && before_move) before_move(r.id);
    claim(r);
    need += pad_;
    const int64_t cells = cells_for(need);
    // every per-cell part grows to the same capacity (a family binds a slot's parts at their common cells); a
    // windowed part's VRAM region to at most the window, then it slides.  One part at a time (a new region, the
    // copy, the old freed): the transient is one part's old region, not the whole state's (the plan counts it);
    // a part that cannot grow leaves the ones before it grown - harmless, the record holds the least of them
    bool grew = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        if (!per_cell(p)) continue;
        model::PartRegion& reg = primary(p, r.views[i]);
        const int64_t want = up(p, windowed(i) ? std::min(cells, cfg_.window_cells) : cells);
        if (want <= reg.cells) continue;
        const size_t bytes = (size_t) want * p.bytes_per_cell;
        if (reg.run_cells > 0) {
            bool none = false;
            if (place_part(r, i, want, none) == nullptr) {
                short_ = true;
                recount(r);
                err = "conv: no memory to grow part " + p.name + " to " + std::to_string(want) + " positions";
                return false;
            }
            reg.cells = want;
            reg.bytes = bytes;
            if (p.tiers == model::Tier::host) r.views[i].split = want;
            grew = true;
            continue;
        }
        void* b = pinned(i) ? host_alloc(bytes) : dev_alloc(reg.dev, bytes, &r);
        const model::PartRegion fresh{b, bytes, want, reg.dev};
        short_ = !b;
        if (!b || !copy_cells(mem_, p, fresh, 0, reg, 0, reg.cells)) {
            model::PartRegion gone = fresh;
            release_region(i, gone);
            recount(r);
            err = "conv: no memory to grow part " + p.name + " to " + std::to_string(want) + " positions";
            return false;
        }
        release_region(i, reg);
        reg = fresh;
        if (p.tiers == model::Tier::host) r.views[i].split = reg.cells;
        grew = true;
    }
    if (!slide(r, need, err)) {
        recount(r);
        return false;
    }
    recount(r);
    if (grew) ++stats_.grows;
    return true;
}

bool Store::part_to_host(const Record& r, size_t i, int64_t from, std::vector<uint8_t>& out, std::string& err) const {
    const model::StatePart& p = spec_.state[i];
    const model::PartView& v = r.views[i];
    const model::PartRegion& reg = primary(p, v);
    const int64_t used = up(p, (int64_t) r.fed.size());
    bool ok = true;
    if (pinned(i)) {
        const int64_t u = std::min<int64_t>(used, reg.cells);
        out.resize((size_t) u * p.bytes_per_cell);
        ok = copy_cells(mem_, p, model::PartRegion{out.data(), out.size(), u, -1}, 0, reg, 0, u);
    } else if (per_cell(p) && p.tiers != model::Tier::host) {
        // [from, used) run by run: the host tier's cells below split, the VRAM region's from split
        const int64_t u = std::min<int64_t>(used, v.split + reg.cells), h = std::min(v.split, u);
        const int64_t f = std::min(std::max<int64_t>(0, from), u), hf = std::min(f, h);
        out.resize((size_t) (u - f) * p.bytes_per_cell);
        const model::PartRegion dst{out.data(), out.size(), u - f, -1};
        ok = copy_cells(mem_, p, dst, 0, v.host, hf, h - hf) &&
             copy_cells(mem_, p, dst, h - hf, reg, std::max<int64_t>(0, f - h), u - std::max(f, h));
    } else {
        ok = per_cell(p) ? (out.resize(std::min<size_t>(part_bytes(i, used), reg.bytes)),
                            out.empty() || mem_.copy(out.data(), -1, reg.base, reg.dev, out.size()))
                         : fixed_out(i, reg, (int64_t) r.fed.size(), out);
    }
    if (!ok) err = "conv: the copy of part " + p.name + " to the host failed";
    return ok;
}

std::vector<std::vector<uint8_t>> Store::bytes_of(const Record& r, std::string& err) const {
    std::vector<std::vector<uint8_t>> out(spec_.state.size());
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (!part_to_host(r, i, 0, out[i], err)) {
            out.clear();
            return out;
        }
    return out;
}

int64_t Store::file_runs(size_t i) const {
    const model::StatePart& p = spec_.state[i];
    return per_cell(p) && (p.tiers != model::Tier::host || pinned(i)) ? runs(p) : 1;
}

std::vector<Store::Run> Store::runs_of(const Record& r, size_t i) const {
    const model::StatePart& p = spec_.state[i];
    const int64_t used = up(p, (int64_t) r.fed.size());
    std::vector<Run> out((size_t) file_runs(i));
    auto lent = [&](size_t k, const void* q, int dev, size_t n) {
        if (n) out[k].at.push_back(Piece{{}, q, dev, n}), out[k].bytes += n;
    };
    const bool kept = r.tier == Tier::host && i < r.kept.size() && r.kept[i].base;
    const size_t rb = per_cell(p) ? run_bytes(p) : 0;
    if (pinned(i) && (r.tier != Tier::host || kept)) {
        const model::PartRegion& hr = kept ? r.kept[i] : r.views[i].host;
        for (size_t k = 0; k < out.size(); ++k)
            lent(k, static_cast<const uint8_t*>(hr.base) + k * (size_t) hr.stride() * rb, -1, (size_t) used * rb);
    } else if (r.tier == Tier::host && !kept) {
        const size_t n = r.parked[i].size() / out.size();
        for (size_t k = 0; k < out.size(); ++k) lent(k, r.parked[i].data() + k * n, -1, n);
    } else if (per_cell(p) && p.tiers != model::Tier::host) {
        // host cells [0, h) then the rest, run by run (copy_cells' layout: run k at k x a region's cells)
        const model::PartRegion& hr = kept ? r.kept[i] : r.views[i].host;
        const int64_t split = kept ? r.kept_split[i] : r.views[i].split;
        const int64_t tail_cells = kept ? (int64_t) (r.parked[i].size() / std::max<uint64_t>(1, p.bytes_per_cell))
                                        : std::min<int64_t>(used, split + r.views[i].vram.cells) - std::min(split, used);
        const int64_t h = kept ? split : std::min(split, used), u = h + std::max<int64_t>(0, tail_cells);
        for (size_t k = 0; k < out.size(); ++k) {
            lent(k, static_cast<const uint8_t*>(hr.base) + k * (size_t) hr.stride() * rb, -1, (size_t) h * rb);
            if (kept) {
                lent(k, r.parked[i].data() + k * (size_t) (u - h) * rb, -1, (size_t) (u - h) * rb);
            } else {
                const model::PartRegion& vr = r.views[i].vram;
                lent(k, static_cast<const uint8_t*>(vr.base) + k * (size_t) vr.stride() * rb, vr.dev, (size_t) (u - h) * rb);
            }
        }
    } else {
        const model::PartRegion& reg = primary(p, r.views[i]);
        const size_t n = std::min<size_t>(part_bytes(i, (int64_t) r.fed.size()), reg.bytes);
        if (per_cell(p)) lent(0, reg.base, reg.dev, n);
        else
            for (const auto& [off, m] : fixed_spans(p, (int64_t) r.fed.size(), n)) lent(0, static_cast<const uint8_t*>(reg.base) + off, reg.dev, m);
    }
    return out;
}

// The file (load_dir / read_file's format): the header, the parts (u64 size + bytes each, run-major over the
// conversation's cells), the checkpoint's fixed parts.
std::vector<Piece> Store::pieces_of(const Record& r) const {
    std::vector<Piece> out;
    auto own = [&](const void* p, size_t n) {
        if (out.empty() || out.back().src) out.emplace_back();
        Piece& o = out.back();
        o.own.insert(o.own.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
        o.n = o.own.size();
    };
    auto u64 = [&](uint64_t v) { own(&v, 8); };
    auto ids = [&](const std::vector<int32_t>& v) { u64(v.size()), own(v.data(), v.size() * 4); };
    auto lent = [&](const void* p, int dev, size_t n) {
        if (n) out.push_back(Piece{{}, p, dev, n});
    };
    const bool points = !r.points.empty() || r.mark;
    own(points ? kMagicPoints : kMagic, 8);
    u64(cfg_.identity.size());
    own(cfg_.identity.data(), cfg_.identity.size());
    u64((uint64_t) r.hint);
    ids(r.fed);
    ids(r.ckpt_tokens);
    if (points) {
        u64((uint64_t) (int64_t) r.mark);
        u64(r.points.size());
        for (const Point& q : r.points) u64((uint64_t) q.pos);
    }
    u64(spec_.state.size());
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const std::vector<Run> all = runs_of(r, i);
        uint64_t n = 0;
        for (const Run& x : all) n += x.bytes;
        u64(n);
        for (const Run& x : all)
            for (const Piece& q : x.at) lent(q.src, q.dev, q.n);
    }
    u64(r.ckpt_fixed.size());
    for (const auto& b : r.ckpt_fixed) u64(b.size()), own(b.data(), b.size());
    for (const Point& q : r.points) {
        u64(q.fixed.size());
        for (const auto& b : q.fixed) u64(b.size()), lent(b.data(), -1, b.size());
    }
    u64(r.img_keys.size());   // (last: a file from before them just ends here)
    for (uint64_t k : r.img_keys) u64(k);
    u64(r.tags.size());   // chat-tags-145: the gateway's chat tags, most recent first (a file from before them carries the trailer right here)
    for (const ChatTag& t : r.tags) u64(t.tag), u64((uint64_t) t.pos);
    return out;
}

// The growing file's arrays: every run of a part, the checkpoint's fixed parts, the points'. What the file has already
// (Record::same) is left out: the cells by whole chunks and units, a point altogether.
namespace {
enum : uint64_t { kLive = 0, kCkpt = 1, kPoint = 2 };
constexpr uint64_t array_of(uint64_t kind, size_t part) { return kind << 32 | (uint64_t) part; }
}  // namespace

const Point* Store::file_ckpt(const Record& r) const {
    const int64_t at = (int64_t) r.ckpt_tokens.size();
    const Point* p = nullptr;
    if (!r.ckpt_fixed.empty())
        for (const Point& q : r.points)
            if (q.pos <= at && at - q.pos <= 1024) p = &q;
    return p;
}

bool Store::plan_log(const Record& r, Save& s, std::string& err) const {
    s.log = std::make_unique<LogPlan>();
    LogPlan& g = *s.log;
    std::vector<uint8_t>& h = g.head;
    auto raw = [&](const void* p, size_t n) { h.insert(h.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
    auto u64 = [&](uint64_t v) { raw(&v, 8); };
    auto ids = [&](const std::vector<int32_t>& v) { u64(v.size()), raw(v.data(), v.size() * 4); };
    u64(cfg_.identity.size()), raw(cfg_.identity.data(), cfg_.identity.size());
    u64((uint64_t) r.hint);
    const Point* stands = file_ckpt(r);
    const auto& ckpt = stands ? stands->fixed : r.ckpt_fixed;
    ids(r.fed), ids(stands ? std::vector<int32_t>(r.ckpt_tokens.begin(), r.ckpt_tokens.begin() + (std::ptrdiff_t) stands->pos) : r.ckpt_tokens);
    u64((uint64_t) (int64_t) r.mark);
    u64(r.points.size());
    for (const Point& q : r.points) u64((uint64_t) q.pos);
    u64(r.img_keys.size());
    for (const uint64_t k : r.img_keys) u64(k);
    u64(ckpt.size());
    u64(r.tags.size());   // chat-tags-145: the gateway's chat tags (the head ends at the table: a commit from before them carries no tags)
    for (const ChatTag& t : r.tags) u64(t.tag), u64((uint64_t) t.pos);

    const int64_t same = r.commit && r.same_mark == r.mark ? std::min(r.same, (int64_t) r.fed.size()) : 0;
    auto add = [&](uint64_t a, uint64_t b, uint64_t size, uint64_t skip, std::vector<Piece> at) {
        const uint64_t from = cfg_.append_verify ? 0 : skip;
        g.arrays.push_back({a, b, size, from, cfg_.append_verify ? skip : 0});
        uint64_t gone = from;
        for (Piece& q : at) {
            const size_t k = (size_t) std::min<uint64_t>(gone, q.n);
            gone -= k;
            if (k == q.n) continue;
            q.src = static_cast<const uint8_t*>(q.src) + k, q.n -= k;
            s.pieces.push_back(std::move(q));
        }
    };
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        std::vector<Run> all = runs_of(r, i);
        const uint64_t each = part_bytes(i, (int64_t) r.fed.size()) / all.size();
        const uint64_t cell = !per_cell(p) || (all.size() == 1 && runs(p) > 1) ? 0 : p.bytes_per_cell / all.size();
        for (size_t k = 0; k < all.size(); ++k) {
            if (all[k].bytes != each) {
                err = "conv: part " + p.name + " holds less than the conversation";
                return false;
            }
            if (each) add(array_of(kLive, i), k, each, (uint64_t) down(p, same) * cell / kLogChunk * kLogChunk, std::move(all[k].at));
        }
    }
    auto fixed = [&](uint64_t kind, uint64_t pos, const std::vector<std::vector<uint8_t>>& v, bool there) {
        for (size_t i = 0; i < v.size(); ++i)
            if (!v[i].empty()) add(array_of(kind, i), pos, v[i].size(), there ? v[i].size() : 0, {Piece{{}, v[i].data(), -1, v[i].size()}});
    };
    fixed(kCkpt, 0, ckpt, false);
    for (const Point& q : r.points)
        fixed(kPoint, (uint64_t) q.pos, q.fixed, q.pos <= same && std::binary_search(r.same_points.begin(), r.same_points.end(), q.pos));

    // onto the file, or a new one: once more than append_spare and more than the chat's own bytes would be unused
    uint64_t named = 0, kept = 0;
    for (const LogPlan::Array& a : g.arrays) named += a.size, kept += std::max(a.skip, a.claim);
    s.bytes = 0;
    for (const Piece& q : s.pieces) s.bytes += q.n;
    g.append = r.commit && r.file_end - std::min(r.file_end, kLogData + kept) <= std::max(cfg_.append_spare, named);
    g.base = r.commit;
    return true;
}

uint64_t Store::host_held(const Record& r) const {
    uint64_t n = 0;
    for (const auto& b : r.parked) n += b.size();
    const auto held = [&](const model::PartRegion& g) -> uint64_t {   // (a range's memory is whole pieces a run)
        const size_t h = g.base && g.run_cells > 0 ? mem_.range_held(g.base) : 0;
        return h ? h : g.base ? g.bytes : 0;
    };
    for (const auto& k : r.kept) n += held(k);
    for (const auto& v : r.views) n += held(v.host);
    for (const auto& c : r.ckpt_fixed) n += c.size();
    for (const Point& q : r.points)
        for (const auto& c : q.fixed) n += c.size();
    for (const auto& c : r.undo.fixed) n += c.size();
    return n;
}

uint64_t Store::give_undo() {
    uint64_t n = 0;
    for (Record* r : recs_) {
        for (const auto& c : r->undo.fixed) n += c.size();
        r->undo = {};
    }
    return n;
}

void Store::release_kept(Record& r) {
    for (auto& k : r.kept)
        if (k.base) {
            if (k.run_cells > 0) (void) mem_.range_fit(k.base, 0);
            else mem_.release_pinned(k.base);
            k = model::PartRegion{};
        }
    r.kept.clear();
    r.kept_split.clear();
}

bool Store::fill_views(Record& r, const std::vector<std::vector<uint8_t>>& bytes, std::string& err) {
    if (bytes.size() != spec_.state.size()) {
        err = "conv: the saved conversation carries " + std::to_string(bytes.size()) + " parts, the model declares " +
              std::to_string(spec_.state.size());
        return false;
    }
    // a windowed conversation longer than its window comes back slid: its oldest cells in the host tier (a parked
    // one's kept host tier back in place, F8 - its bytes are the cells past that split)
    const int64_t used = (int64_t) r.fed.size();
    std::vector<char> kept(bytes.size(), 0);
    for (size_t i = 0; i < bytes.size() && i < r.kept_split.size(); ++i)
        if (pinned(i) && r.kept_split[i] > 0) kept[i] = 1;   // (alloc_views took it back)
    for (size_t i = 0; i < bytes.size() && i < r.kept.size(); ++i)
        if (r.kept[i].base) {
            r.views[i].host = r.kept[i];
            r.views[i].split = r.kept_split[i];
            r.kept[i] = model::PartRegion{};
            kept[i] = 1;
        }
    for (size_t i = 0; i < bytes.size(); ++i)
        if (!kept[i] && windowed(i) && used + std::max<int64_t>(1, pad_) > r.views[i].vram.cells) {
            const int64_t ns = down(spec_.state[i], std::max<int64_t>(0, used + 1 - r.views[i].vram.cells / 2));
            if (!host_reserve(r, i, ns, err)) return false;
            r.views[i].split = ns;
        }
    recount(r);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        model::PartView& v = r.views[i];
        const model::PartRegion& reg = primary(p, v);
        bool ok = true;
        if (pinned(i)) {
            if (kept[i]) continue;
            const int64_t n = (int64_t) (bytes[i].size() / p.bytes_per_cell);
            if (n > reg.cells) {
                err = "conv: part " + p.name + " is larger than its region";
                return false;
            }
            ok = copy_cells(mem_, p, reg, 0, model::PartRegion{const_cast<uint8_t*>(bytes[i].data()), bytes[i].size(), n, -1}, 0, n);
        } else if (per_cell(p) && p.tiers != model::Tier::host) {
            const int64_t n = (int64_t) (bytes[i].size() / std::max<uint64_t>(1, p.bytes_per_cell));
            // a kept host tier: only the region's cells come back on the card - the parked bytes past it slide
            // forward into the host tier (the window may have shrunk since the park), so the region holds the
            // last `tail` of them and `split` advances by the rest
            const int64_t tail = kept[i] ? std::min<int64_t>(n, reg.cells) : n;
            const int64_t u = kept[i] ? v.split + tail : n;
            if ((uint64_t) n * p.bytes_per_cell != bytes[i].size() || u > v.split + reg.cells) {
                err = "conv: part " + p.name + " is larger than its region";
                return false;
            }
            if (kept[i]) {
                const model::PartRegion src{const_cast<uint8_t*>(bytes[i].data()), bytes[i].size(), n, -1};
                if (tail < n) {
                    if (!host_reserve(r, i, v.split + (n - tail), err)) return false;
                    if (!copy_cells(mem_, p, v.host, v.split, src, 0, n - tail)) {
                        err = "conv: the copy of part " + p.name + " to its host tier failed";
                        return false;
                    }
                    v.split += n - tail;
                }
                if (!copy_cells(mem_, p, reg, 0, src, n - tail, tail)) {
                    err = "conv: the copy of part " + p.name + " to its region failed";
                    return false;
                }
                continue;
            }
            const int64_t h = std::min(v.split, u);
            const model::PartRegion src{const_cast<uint8_t*>(bytes[i].data()), bytes[i].size(), u, -1};
            ok = copy_cells(mem_, p, v.host, 0, src, 0, h) && copy_cells(mem_, p, reg, 0, src, h, u - h);
        } else {
            if (bytes[i].size() > reg.bytes) {
                err = "conv: part " + p.name + " is larger than its region";
                return false;
            }
            ok = per_cell(p) ? bytes[i].empty() || mem_.copy(reg.base, reg.dev, bytes[i].data(), -1, bytes[i].size())
                             : fixed_in(i, reg, used, bytes[i]);
        }
        if (!ok) {
            err = "conv: the copy of part " + p.name + " to its region failed";
            return false;
        }
    }
    recount(r);   // a kept host tier's split may have advanced past the window's shrink
    return true;
}

// chat-restore-direct-145: part i's file image's bytes [lo, hi) (part-local; a per-cell part's image is run-major -
// run b's live cells at b x cells x rb - a fixed part's are its spans' bytes in order) into its region(s): a
// windowed part's cells below its split into its host region, the rest into its VRAM region; `src` points at the
// image's `lo` byte (the staged piece).  False: the copy failed, or the image is larger than the region.
bool Store::fill_piece(std::span<const model::PartView> views, size_t i, int64_t pos, uint64_t bytes, uint64_t lo,
                       uint64_t hi, const void* src) const {
    const model::StatePart& p = spec_.state[i];
    const model::PartView& v = views[i];
    const model::PartRegion& reg = primary(p, v);
    if (!reg.base || lo >= hi) return false;
    const uint8_t* const from = static_cast<const uint8_t*>(src);
    if (!per_cell(p)) {
        uint64_t at = 0;
        for (const auto& [off, n] : fixed_spans(p, pos, bytes)) {
            const uint64_t a = std::max(lo, at), b = std::min(hi, at + n);
            if (a < b && !mem_.copy(static_cast<uint8_t*>(reg.base) + off + (a - at), reg.dev, from + (a - lo), -1, b - a))
                return false;
            at += n;
        }
        return true;
    }
    const size_t rb = run_bytes(p);
    const uint64_t per_run = (uint64_t) (bytes / p.bytes_per_cell) * rb;   // the image's cells per run
    if (!rb || !per_run) return false;
    const bool win = windowed(i);
    for (uint64_t run = lo / per_run; run * per_run < hi; ++run) {
        const uint64_t a = std::max(lo, run * per_run), b = std::min(hi, (run + 1) * per_run);
        if (a >= b) continue;
        int64_t c = (int64_t) ((a - run * per_run) / rb);
        const int64_t e = c + (int64_t) ((b - a) / rb);
        const uint8_t* s = from + (a - lo);
        while (c < e) {
            const bool hs = win && c < v.split;
            const model::PartRegion& dst = hs ? v.host : reg;
            const int64_t at = hs ? c : (win ? c - v.split : c);
            int64_t n = e - c;
            // (the host tier's copy ends at the split - the cells past it belong to the VRAM region below, as
            //  fill_views lays them; uncapped, the whole image would land in the host tier and the card's
            //  window would be left empty)
            if (hs) n = std::min(n, v.split - c);
            else n = std::min(n, reg.cells - at);
            if (!dst.base || n <= 0 || at + n > dst.cells) return false;
            if (!mem_.copy(static_cast<uint8_t*>(dst.base) + (size_t) (run * dst.stride() + at) * rb, dst.dev, s, -1,
                           (size_t) n * rb))
                return false;
            s += (size_t) n * rb;
            c += n;
        }
    }
    return true;
}

// chat-restore-direct-145 step 2: the loop thread takes the places - every part's region is allocated here
// (memory first: the shortage is judged before a byte is read) and the windowed parts' host tiers with them
// (the read fills them - there is nothing to copy from).  False with `err`: the record stays on its file.
bool Store::take_places(Record& r, std::string& err) {
    const int64_t cells = cells_for((int64_t) r.fed.size() + std::max<int64_t>(1, pad_));
    if (!alloc_views(r, cells, err)) {
        r.tier = Tier::file;
        return false;
    }
    const int64_t used = (int64_t) r.fed.size();
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed(i) || !r.views[i].vram.base) continue;
        if (used + std::max<int64_t>(1, pad_) <= r.views[i].vram.cells) continue;
        const int64_t ns = down(spec_.state[i], std::max<int64_t>(0, used + 1 - r.views[i].vram.cells / 2));
        if (!host_reserve(r, i, ns, err, true)) {
            free_views(r);
            r.tier = Tier::file;
            return false;
        }
        r.views[i].split = ns;   // (the read routes by it: fill_piece sends the cells below the split to the host tier)
    }
    recount(r);
    r.tier = Tier::file;   // (the record is not resident until its file has read into the places)
    return true;
}

// chat-restore-direct-145: the read queued - the file straight into the places the loop thread took.  The
// record's tier stays file until service() takes the read over: nothing else may use the place meanwhile.
void Store::begin_direct_read(Record& r) {
    auto f = std::make_shared<Fetch>();
    auto got = std::make_shared<std::pair<Record, std::vector<std::vector<uint8_t>>>>();
    std::error_code ec;
    f->bytes = fs::file_size(r.file, ec);
    if (ec) f->bytes = 0;
    f->direct = true;
    f->read = [this, got, rec = &r, path = r.file](std::string& err) {
        return read_file(path, got->first, false, &got->second, err, &rec->views);
    };
    r.fetched = got;
    r.fetch = f;
    io_->fetch(f);
}

// `copy` over the fixed parts, the cards at once (a first token waits for a restore): the first part that failed, or -1.
int Store::each_fixed(Record& r, const std::function<bool(size_t, const model::PartRegion&)>& copy) const {
    std::map<int, std::vector<size_t>> of;   // [card] its parts
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (!per_cell(spec_.state[i])) of[primary(spec_.state[i], r.views[i]).dev].push_back(i);
    std::atomic<int> bad{-1};
    const auto run = [&](const std::vector<size_t>& parts) {
        for (const size_t i : parts)
            if (!copy(i, primary(spec_.state[i], r.views[i]))) {
                bad = (int) i;
                return;
            }
    };
    std::vector<std::future<void>> others;
    for (auto it = of.begin(); it != of.end(); ++it)
        if (it != of.begin()) others.push_back(std::async(std::launch::async, run, std::cref(it->second)));
    if (!of.empty()) run(of.begin()->second);
    for (auto& f : others) f.get();
    return bad;
}

const std::vector<std::vector<uint8_t>>* Store::point(const Record& r, int64_t pos) const {
    if ((int64_t) r.ckpt_tokens.size() == pos && r.ckpt_fixed.size() == spec_.state.size()) return &r.ckpt_fixed;
    for (const Point& q : r.points)
        if (q.pos == pos && q.fixed.size() == spec_.state.size()) return &q.fixed;
    return nullptr;
}

void Store::thin_points(Record& r, int64_t end) {
    std::vector<int64_t> at;
    for (const Point& q : r.points) at.push_back(q.pos);
    std::vector<Point> keep;
    for (const size_t i : slot_grid_keep(at, end, cfg_.point_every, cfg_.point_buckets)) keep.push_back(std::move(r.points[i]));
    r.points = std::move(keep);
}

bool Store::keep_point(Record& r, std::string& err) {
    const int64_t pos = (int64_t) r.fed.size();
    if (cfg_.point_every <= 0 || pos <= 0 || point(r, pos)) return true;
    claim(r);
    Point q;
    q.pos = pos;
    q.fixed.resize(spec_.state.size());
    const int bad = each_fixed(r, [&](size_t i, const model::PartRegion& reg) {
        return fixed_out(i, reg, pos, q.fixed[i]);
    });
    if (bad >= 0) {
        err = "conv: the copy of part " + spec_.state[(size_t) bad].name + " for a restore point failed";
        return false;
    }
    r.points.insert(std::upper_bound(r.points.begin(), r.points.end(), pos, [](int64_t p, const Point& x) { return p < x.pos; }),
                    std::move(q));
    thin_points(r, pos + 1);
    return true;
}

int64_t Store::points_fit(const Record& r) const {
    uint64_t one = 1;
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (!per_cell(spec_.state[i])) one += part_bytes(i, cfg_.max_cells);
    return cfg_.keep_bytes && cfg_.host_free ? (int64_t) (cfg_.host_free() / one) : INT64_MAX;
}

void Store::point_part(const Record& r, int dev, std::span<const uint8_t> host, Point& q) {
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (per_cell(spec_.state[i])) continue;
        const model::PartRegion& reg = primary(spec_.state[i], r.views[i]);
        if (reg.dev != dev) continue;
        std::vector<uint8_t> b;
        if (dev >= 0 ? !fixed_out(i, reg, q.pos, b) : host.size() > reg.bytes) continue;
        if (dev < 0) b.resize(reg.bytes), std::copy(host.begin(), host.end(), b.begin());
        q.fixed[i] = std::move(b);
    }
}

void Store::add_points(Record& r, std::list<Point>& points) {
    for (Point& q : points) {
        bool whole = q.pos < (int64_t) r.fed.size() && !point(r, q.pos);
        for (size_t i = 0; whole && i < spec_.state.size(); ++i)
            whole = per_cell(spec_.state[i]) || q.fixed[i].size() == part_bytes(i, q.pos);
        if (!whole) continue;
        claim(r);
        r.points.insert(std::upper_bound(r.points.begin(), r.points.end(), q.pos, [](int64_t p, const Point& x) { return p < x.pos; }),
                        std::move(q));
    }
    points.clear();
    thin_points(r, (int64_t) r.fed.size() + 1);
}

Record* Store::fork(Record& r, int64_t pos, int64_t hint, std::string& err) {
    const auto* fixed = point(r, pos);
    // a parked chat is copied from its bytes in RAM (a kept host tier's cells are not among them: that one comes back first)
    const bool parked = r.tier == Tier::host && r.parked.size() == spec_.state.size() &&
                        std::none_of(r.kept.begin(), r.kept.end(), [](const model::PartRegion& k) { return k.base != nullptr; });
    if (!fixed || (r.tier != Tier::device && !parked) || pos > (int64_t) r.fed.size()) {
        err = "conv: no restore point at " + std::to_string(pos);
        return nullptr;
    }
    Record* x = create(hint, err);
    if (!x) return nullptr;
    bool ok = ensure_cells(*x, std::min(pos + 1, cfg_.max_cells), err);
    for (size_t i = 0; ok && i < spec_.state.size(); ++i) {
        const model::StatePart& p = spec_.state[i];
        const model::PartView& b = x->views[i];
        if (!per_cell(p)) {
            ok = fixed_in(i, primary(p, b), pos, (*fixed)[i]);
            continue;
        }
        const int64_t n = up(p, pos);
        model::PartView a;
        if (parked) {
            a.split = (int64_t) (r.parked[i].size() / std::max<uint64_t>(1, p.bytes_per_cell));
            a.host = model::PartRegion{r.parked[i].data(), r.parked[i].size(), a.split, -1};
            ok = n <= a.split;
        } else {
            a = r.views[i];
        }
        // (each side's cells below its split lie in its host region)
        for (int64_t at = 0; ok && at < n;) {
            const int64_t as = at < a.split ? a.split : n, bs = at < b.split ? b.split : n, k = std::min({n, as, bs}) - at;
            ok = copy_cells(mem_, p, at < b.split ? b.host : b.vram, at < b.split ? at : at - b.split,
                            at < a.split ? a.host : a.vram, at < a.split ? at : at - a.split, k);
            at += k;
        }
    }
    if (!ok) {
        if (err.empty()) err = "conv: the copy of a conversation's opening failed";
        forget(*x);
        return nullptr;
    }
    x->fed.assign(r.fed.begin(), r.fed.begin() + (std::ptrdiff_t) pos);
    x->ckpt_tokens = x->fed;
    x->ckpt_fixed = *fixed;
    for (const Point& q : r.points)
        if (q.pos < pos) x->points.push_back(q);
    x->mark = r.mark;
    x->img_keys = r.img_keys;
    for (const ChatTag& t : r.tags)   // chat-tags-145: the tags that stand at or before the fork's point
        if (t.pos <= pos) x->tags.push_back(t);
    x->dirty = true;
    return x;
}

bool Store::checkpoint(Record& r, std::span<const int32_t> prompt, std::string& err) {
    claim(r);
    // (store-hunt2-144) the new checkpoint is copied into fresh bytes first: a copy that fails leaves the
    // checkpoint before it standing as it was - each_fixed used to overwrite r.ckpt_fixed in place, so a
    // refusal cleared the one before it too, and the demotion to a point happens only once the new one is whole.
    std::vector<std::vector<uint8_t>> fresh(spec_.state.size());
    const int bad = each_fixed(r, [&](size_t i, const model::PartRegion& reg) {
        return fixed_out(i, reg, (int64_t) prompt.size(), fresh[i]);
    });
    if (bad >= 0) {
        err = "conv: the checkpoint copy of part " + spec_.state[(size_t) bad].name + " failed";
        return false;
    }
    if (!r.ckpt_fixed.empty() && r.ckpt_tokens.size() < prompt.size()) {   // the last turn's stays behind
        const int64_t at = (int64_t) r.ckpt_tokens.size();
        // (points-gl-nc-144 step 2) no grid: the checkpoint a continuation replaces stays as the ONE point
        // a chat keeps - a closed thinking's next turn without it, or a re-rendered stopped answer, goes
        // back to it instead of reading the whole chat again.  At most one extra copy of the fixed parts,
        // and none of it new: the bytes move out of the checkpoint.  Older ones go (thin_points would
        // clear them all when every is 0 - slot_grid_keep keeps none).  RAM that cannot hold one point
        // (points_fit < 1): as today, the replaced checkpoint goes.
        if (cfg_.point_every > 0 || points_fit(r) >= 1) {
            std::erase_if(r.points, [&](const Point& q) { return q.pos >= (int64_t) prompt.size() || q.pos == at; });
            r.points.insert(std::upper_bound(r.points.begin(), r.points.end(), at, [](int64_t p, const Point& x) { return p < x.pos; }),
                            Point{at, std::move(r.ckpt_fixed)});
            r.ckpt_fixed = {};
            if (cfg_.point_every > 0)
                thin_points(r, (int64_t) prompt.size());
            else
                while (r.points.size() > 1)
                    r.points.erase(r.points.begin());
        }
    }
    r.ckpt_fixed = std::move(fresh);
    r.ckpt_tokens.assign(prompt.begin(), prompt.end());
    return true;
}

bool Store::save_root(const Record& r, std::string& err) {
    for (Record* q : recs_)
        if (q->root && q->fed == r.fed && q->mark == r.mark) return touch(*q), true;
    std::vector<std::vector<uint8_t>> b = bytes_of(r, err);
    if (b.empty()) return false;
    auto* x = new Record;
    x->id = next_id_++;
    x->root = true;
    x->hint = kRootHint;
    x->mark = r.mark;
    x->fed = r.fed;
    x->parked = std::move(b);
    x->tier = Tier::host;
    x->dirty = true;
    x->idle_at = std::chrono::steady_clock::now();
    touch(*x);
    recs_.push_back(x);
    ++stats_.roots;
    for (;;) {
        int n = 0;
        Record* v = nullptr;
        for (Record* q : recs_)
            if (q->root) {
                ++n;
                // chat-restore-fix-145 (Finding 2.1): a root whose direct read is under way is not dropped -
                //  its reader fills its places; as every other drop caller, a busy one stays too.  When all
                //  are busy or fetching the count stands over until a read ends (the next save_root evicts).
                if (q->fetch || q->busy) continue;
                if (!v || q->stamp < v->stamp) v = q;
            }
        if (n <= kMaxRoots || !v) break;
        drop(*v);
    }
    return true;
}

Record* Store::find_root(std::span<const int32_t> prompt) const {
    Record* best = nullptr;
    for (Record* r : recs_)
        if (r->root && r->fed.size() < prompt.size() && !(r->mark && (int64_t) prompt.size() <= spec_.long_from) && (!best || r->fed.size() > best->fed.size()) &&
            std::equal(r->fed.begin(), r->fed.end(), prompt.begin()))
            best = r;
    return best;
}

bool Store::mount_root(Record& r, Record& root, std::string& err) {
    short_ = false;
    if (root.tier == Tier::file) {   // (the caller's to read first: fetch)
        err = "conv: the shared opening is not in memory";
        return false;
    }
    const int64_t used = (int64_t) root.fed.size();
    if (!ensure_cells(r, std::min(used + 1, cfg_.max_cells), err)) return false;
    r.fed = root.fed;
    r.same = 0;
    r.mark = root.mark;
    if (!fill_views(r, root.parked, err)) {
        restart(r);
        return false;
    }
    r.dirty = true;   // the chat stands at the shared opening now: its file still holds the chat that was (a save writes it anew)
    touch(root);
    ++stats_.root_uses;
    return true;
}

bool Store::restore_checkpoint(Record& r, std::string& err, int64_t pos) {
    claim(r);
    if (pos >= 0 && pos != (int64_t) r.ckpt_tokens.size())
        for (Point& q : r.points)
            if (q.pos == pos) {
                r.ckpt_tokens.assign(r.fed.begin(), r.fed.begin() + (std::ptrdiff_t) pos);
                r.ckpt_fixed = std::move(q.fixed);
                break;
            }
    std::erase_if(r.points, [&](const Point& q) { return q.pos >= (int64_t) r.ckpt_tokens.size(); });
    if (r.ckpt_tokens.empty() || r.ckpt_fixed.size() != spec_.state.size()) {
        err = "conv: no checkpoint";
        return false;
    }
    const int bad = each_fixed(r, [&](size_t i, const model::PartRegion& reg) {
        return fixed_in(i, reg, (int64_t) r.ckpt_tokens.size(), r.ckpt_fixed[i]);
    });
    if (bad >= 0) {
        err = "conv: the checkpoint restore of part " + spec_.state[(size_t) bad].name + " failed";
        return false;
    }
    r.fed = r.ckpt_tokens;
    r.same = std::min(r.same, (int64_t) r.fed.size());
    r.dirty = true;   // the chat rolled back to an earlier turn: its file still holds what came after (a save writes it anew)
    return true;
}

bool Store::unslide(Record& r, int64_t pos, std::string& err) {
    claim(r);
    bool moved = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        if (!windowed(i)) continue;
        model::PartView& v = r.views[i];
        if (v.split <= pos) continue;
        const model::StatePart& p = spec_.state[i];
        const int64_t ns = down(p, std::max<int64_t>(0, pos - v.vram.cells / 2));
        if (pos > ns && !copy_cells(mem_, p, v.vram, 0, v.host, ns, std::min(up(p, pos), v.split) - ns)) {
            err = "conv: the window of part " + p.name + " could not come back from the host tier";
            return false;
        }
        v.split = ns;
        moved = true;
    }
    if (moved) recount(r), ++stats_.unslides;
    return true;
}

bool Store::keep_undo(Record& r) {
    r.undo.pos = 0;   // (its memory serves again)
    if (points_fit(r) < 1) return r.undo = {}, false;
    r.undo.fixed.resize(spec_.state.size());
    const int bad = each_fixed(r, [&](size_t i, const model::PartRegion& reg) {
        return fixed_out(i, reg, (int64_t) r.fed.size(), r.undo.fixed[i]);
    });
    if (bad >= 0) return r.undo = {}, false;
    r.undo.pos = (int64_t) r.fed.size();
    return true;
}

void Store::go_back(Record& r) {
    claim(r);
    const int64_t at = (int64_t) r.fed.size(), ckpt = (int64_t) r.ckpt_tokens.size();
    const bool stands = ckpt > 0 && ckpt <= at && std::equal(r.ckpt_tokens.begin(), r.ckpt_tokens.end(), r.fed.begin());
    const bool undo = r.undo.pos > 0 && r.undo.pos <= at && (!stands || r.undo.pos > ckpt);
    std::string err;
    if (undo && each_fixed(r, [&](size_t i, const model::PartRegion& reg) {
            return fixed_in(i, reg, r.undo.pos, r.undo.fixed[i]);
        }) < 0) {
        r.fed.resize((size_t) r.undo.pos);
        r.same = std::min(r.same, r.undo.pos);
        std::erase_if(r.points, [&](const Point& q) { return q.pos > r.undo.pos; });
    } else if (!stands || !restore_checkpoint(r, err)) {
        restart(r);
    }
    prune_tags(r, (int64_t) r.fed.size());   // chat-tags-145: a record that went back to an earlier point loses the tags past it
    r.dirty = true;
}

void Store::restart(Record& r) {
    claim(r);
    r.fed.clear();
    r.same = 0;
    r.img_keys.clear();
    r.tags.clear();   // chat-tags-145: the chat starts over: the tags stood for what is no longer there
    r.ckpt_tokens.clear();
    r.ckpt_fixed.clear();
    r.points.clear();
    r.undo = {};
    r.mark = 0;
    r.dirty = true;   // the chat starts over: its file still holds the chat that was (a save writes it anew)
    if (r.tier != Tier::device) return;
    bool moved = false;
    for (size_t i = 0; i < r.views.size(); ++i)
        if (windowed(i) && r.views[i].split > 0) r.views[i].split = 0, moved = true;
    if (moved) recount(r), ++stats_.unslides;
}

void Store::tag(Record& r, std::span<const uint64_t> tags, int64_t pos) {
    claim(r);
    // (reverse: each goes to the front, so the span lands at the front in its sent order - the first tag sent
    //  is the most recent; one already there takes the new position and moves up)
    for (auto it = tags.rbegin(); it != tags.rend(); ++it) {
        const uint64_t t = *it;
        auto at = std::find_if(r.tags.begin(), r.tags.end(), [t](const ChatTag& q) { return q.tag == t; });
        if (at == r.tags.end()) {
            if (r.tags.size() >= kMaxChatTags) r.tags.pop_back();
            r.tags.insert(r.tags.begin(), ChatTag{t, pos});
        } else
            at->pos = pos, std::swap(*at, r.tags.front());
    }
    r.dirty = true;   // the tags are part of the record: its file is written with them anew
}

void Store::prune_tags(Record& r, int64_t pos) {
    const size_t n = r.tags.size();
    std::erase_if(r.tags, [pos](const ChatTag& q) { return q.pos > pos; });
    if (r.tags.size() != n) r.dirty = true;   // (the tags are part of the record: its file goes stale with them)
}

bool Store::park(Record& r, std::string& err) {
    if (r.tier != Tier::device) return true;
    if (before_move) before_move(r.id);   // (an answer that pauses: its last step may still be writing)
    claim(r);
    const auto t0 = std::chrono::steady_clock::now();
    // a windowed part's host tier stays where it is (F8: already in RAM - a 1M conversation's is tens of GB): only
    // its VRAM region's cells come over; every other part as before
    std::vector<std::vector<uint8_t>> b(spec_.state.size());
    std::vector<model::PartRegion> kept(spec_.state.size());
    std::vector<int64_t> kept_split(spec_.state.size(), 0);
    bool any = false;
    for (size_t i = 0; i < spec_.state.size(); ++i) {
        const model::PartView& v = r.views[i];
        if (pinned(i)) {   // (whole, in place)
            kept[i] = v.host, kept_split[i] = v.host.cells, any = true;
            continue;
        }
        const bool keep = windowed(i) && v.host.base && v.split > 0 && v.split <= (int64_t) r.fed.size();
        if (!part_to_host(r, i, keep ? v.split : 0, b[i], err)) return false;
        if (keep) kept[i] = v.host, kept_split[i] = v.split, any = true;
    }
    uint64_t n = 0;
    for (const auto& x : b) n += x.size();
    for (size_t i = 0; i < spec_.state.size(); ++i)
        if (kept[i].base) r.views[i].host = model::PartRegion{}, r.views[i].split = 0;   // (not freed with the views)
    free_views(r);
    r.parked = std::move(b);
    if (any) {
        r.kept = std::move(kept);
        r.kept_split = std::move(kept_split);
    }
    r.tier = Tier::host;
    ++stats_.parks;
    stats_.park_bytes += n;
    stats_.park_ms += ms_since(t0);
    return true;
}

bool Store::make_resident(Record& r, std::string& err) {
    if (r.tier == Tier::device) return true;
    short_ = false;
    if (r.tier == Tier::file) {
        if (cfg_.restore_direct) {
            // chat-restore-direct-145: the places are taken first (memory first), then the file is read
            // straight into them - the chat never exists twice in RAM while it comes back.  A shortage
            // before the read leaves the record on its file; a read that fails gives the place back.
            if (!r.fetch) {
                if (!r.fetch_err.empty()) {
                    err = r.fetch_err;
                    drop(r);   // a file that does not read is gone for good (D-013)
                    return false;
                }
                if (!take_places(r, err)) return false;   // (short_ says it; the record stays on its file)
                begin_direct_read(r);
            }
            const auto t0 = std::chrono::steady_clock::now();
            while (r.fetch && r.tier == Tier::file) {
                io_->wait_change(0.01);
                service(0);
            }
            if (r.tier == Tier::file) {
                err = r.fetch_err.empty() ? "conv: the file did not read" : r.fetch_err;
                return false;   // (service gave the place back; the record stays on its file)
            }
            if (r.older) {   // (whoever asked matched other tokens)
                err = "conv: only an older save of it reads";
                return false;
            }
            uint64_t n = 0;
            for (size_t i = 0; i < spec_.state.size(); ++i) n += part_bytes(i, (int64_t) r.fed.size());
            const double ms = ms_since(t0);
            ++stats_.restores;
            stats_.restore_bytes += n;
            stats_.restore_ms += ms;
            if (ms >= 100)
                std::fprintf(stderr, "[host] conv: a chat of %zu tokens back onto the cards (%.0f MB, %.0f ms)\n", r.fed.size(),
                             (double) n / 1e6, ms);
            return true;
        }
        while (fetch(r) != IoState::failed && r.tier == Tier::file) {
            io_->wait_change(0.01);
            service(0);
        }
        if (r.tier == Tier::file) {
            err = r.fetch_err;
            drop(r);   // a file that does not read is gone for good (D-013)
            return false;
        }
        if (r.older) {   // (whoever asked matched other tokens)
            err = "conv: only an older save of it reads";
            return false;
        }
    }
    claim(r);
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t cells = cells_for((int64_t) r.fed.size() + std::max<int64_t>(1, pad_));
    // the memory first: a shortage leaves the record parked - the conversation is still there for the next try
    if (!alloc_views(r, cells, err)) {
        r.tier = Tier::host;
        return false;
    }
    if (!fill_views(r, r.parked, err)) {
        for (size_t i = 0; i < r.views.size() && i < r.kept.size(); ++i)   // (a kept host tier stays the parked record's)
            if (r.kept_split[i] && !r.kept[i].base && r.views[i].host.base)
                r.kept[i] = r.views[i].host, r.views[i].host = model::PartRegion{}, r.views[i].split = 0;
        free_views(r);
        r.tier = Tier::host;
        return false;
    }
    r.kept.clear();
    r.kept_split.clear();
    uint64_t n = 0;
    for (const auto& x : r.parked) n += x.size();
    r.parked.clear();
    const double ms = ms_since(t0);
    ++stats_.restores;
    stats_.restore_bytes += n;
    stats_.restore_ms += ms;
    if (ms >= 100) std::fprintf(stderr, "[host] conv: a chat of %zu tokens back onto the cards (%.0f MB, %.0f ms)\n", r.fed.size(), (double) n / 1e6, ms);
    return true;
}

bool Store::can_park(const Record& r) const {
    if (!cfg_.keep_bytes) return true;
    return device_bytes(r) + host_bytes() <= keep_limit();
}

uint64_t Store::keep_limit() const {
    const uint64_t free = cfg_.keep_bytes && cfg_.host_free ? cfg_.host_free() : ~uint64_t{0}, held = host_bytes();
    return free >= cfg_.keep_bytes ? cfg_.keep_bytes : std::max<uint64_t>(1, std::min(cfg_.keep_bytes, held + free));
}

bool Store::rest(Record& r, std::string& err) {
    if (r.busy || r.tier != Tier::device) return false;
    if (can_park(r)) return park(r, err);
    if (r.dirty || r.save || r.file.empty()) return false;
    to_file(r);
    return true;
}

uint64_t Store::rest_in_file(Record& r, std::string& err) {
    if (r.busy || r.root || r.save || r.fetch || r.tier != Tier::device) return 0;
    std::error_code ec;
    if (r.dirty || r.file.empty() || !fs::exists(r.file, ec)) {
        // (save-room-145) a chat whose file went for room is not saved again at once only to push another file
        // out - it is saved when it is used again, or when it has to leave the RAM for good (leave, the exit
        // save, send out).  This pass gives card memory back; the chat keeps it until then.
        if (!r.dirty && r.unsaved_for_room) {
            err = "conv: its file went for room; it is saved when it is used again or leaves the RAM";
            return 0;
        }
        (void) begin_save(r, err);
        return 0;
    }
    const uint64_t n = device_bytes(r);
    to_file(r);
    for (const int d : cfg_.part_dev)
        if (d >= 0) (void) mem_.reclaim(d);
    return n;
}

uint64_t Store::host_bytes() const {
    uint64_t n = 0;
    for (const Record* x : recs_) n += x->tier == Tier::file ? fetch_held(*x) : host_held(*x);
    return n;
}

// chat-restore-fix-145 (Nit 2.2): a direct read's places are taken before the read runs - while it runs its
// host-side places count against the RAM bound, as the staged read's file bytes do; the file's own bytes are
// not held in RAM meanwhile (the read fills the places, not a copy).
uint64_t Store::fetch_held(const Record& r) const {
    if (!r.fetch) return 0;
    return r.fetch->direct ? host_held(r) : r.fetch->bytes;
}

// ---- the session folder (session_io.hpp's threads)

IoState Store::fetch(Record& r) {
    if (r.tier != Tier::file) return IoState::stopped;
    if (!r.fetch) {
        if (!r.fetch_err.empty()) return IoState::failed;
        if (cfg_.restore_direct) {
            // chat-restore-direct-145: the places are taken first (memory first); a shortage leaves the
            // record on its file - asked again (the row holds), never a read into a place that is not there.
            std::string why;
            if (!take_places(r, why)) return IoState::queued;
            begin_direct_read(r);
            return IoState::running;
        }
        auto f = std::make_shared<Fetch>();
        auto got = std::make_shared<std::pair<Record, std::vector<std::vector<uint8_t>>>>();
        std::error_code ec;
        f->bytes = fs::file_size(r.file, ec);
        if (ec) f->bytes = 0;
        f->read = [this, got, path = r.file](std::string& err) { return read_file(path, got->first, false, &got->second, err); };
        r.fetched = got;
        r.fetch = f;
        io_->fetch(f);
    }
    return IoState::running;
}

// QFN's make_room_locked (engines/qfn/src/core/session_dir.cpp): the least recently used files that nothing uses leave
// until the write fits; one that would not fit even without all of them evicts nothing and is refused.
namespace {
struct OldFile {
    fs::path path;
    fs::file_time_type used;
    uint64_t bytes;
};

// The older program's files, the longest unused first; those past their age leave.  `gone`: how many left by age
// (save-room-145: a file leaving the folder is room a refused save may be tried again for).
std::vector<OldFile> old_files(const StoreConfig& c, int* gone = nullptr) {
    std::vector<OldFile> v;
    if (c.old_dir.empty()) {
        if (gone) *gone = 0;
        return v;
    }
    std::error_code ec;
    int n_gone = 0;
    const auto now = fs::file_time_type::clock::now();
    for (const auto& e : fs::directory_iterator(c.old_dir, ec)) {
        std::error_code fc;
        const auto x = e.path().extension();
        if ((x != ".session" && x != ".sessionlog") || !e.is_regular_file(fc)) continue;
        const OldFile f{e.path(), e.last_write_time(fc), (uint64_t) e.file_size(fc)};
        if (fc) continue;
        if (std::chrono::duration<double>(now - f.used).count() > c.old_days * 86400.0 && fs::remove(f.path, fc)) ++n_gone;
        else v.push_back(f);
    }
    if (n_gone)
        std::fprintf(stderr, "[host] %d saguaro-qfn chat files in %s left: not used for %.0f days\n", n_gone, c.old_dir.c_str(), c.old_days);
    std::sort(v.begin(), v.end(), [](const OldFile& a, const OldFile& b) { return a.used < b.used; });
    if (gone) *gone = n_gone;
    return v;
}

// save-room-145: a dir_room refusal's cause, without its figures - one line per chat and cause (the figures move
// with every try, the cause should not).
std::string room_cause(const std::string& err) {
    if (err.find("is larger than the session folder's size limit") != std::string::npos) return "too large";
    if (err.find("size limit") != std::string::npos) return "size limit";
    if (err.find("no room in the session folder") != std::string::npos) return "disk";
    return err;
}
}  // namespace

bool Store::dir_room(uint64_t need, uint64_t replaces, std::string& err, RoomFreed* freed, const Record* self) {
    int old_gone = 0;
    std::vector<OldFile> old = old_files(cfg_, &old_gone);
    uint64_t avail = 0;
    if (cfg_.disk_free) {
        avail = cfg_.disk_free();
    } else {
        std::error_code ec;
        const fs::space_info si = fs::space(cfg_.dir, ec);
        avail = ec ? UINT64_MAX : (uint64_t) si.available;   // (not known: the write finds out)
    }
    const uint64_t owed = io_->owed();
    avail -= std::min(avail, owed);
    const uint64_t want = need > UINT64_MAX - cfg_.dir_keep_free ? UINT64_MAX : need + cfg_.dir_keep_free;
    uint64_t used = 0, over = 0;
    if (cfg_.dir_cap > 0) {
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(cfg_.dir, ec)) {
            std::error_code fc;
            if (e.path().extension() != ".sgcv") continue;
            if (const uint64_t n = (uint64_t) e.file_size(fc); !fc) used += n;
        }
        for (const OldFile& f : old) used += f.bytes;
        used += owed + need;
        used -= std::min(used, replaces);
        if (used > cfg_.dir_cap) over = used - cfg_.dir_cap;
    }
    // (save-room-145) a single chat larger than the whole limit: refused once, plainly - no file that could go
    // makes room for it, and nothing is evicted for a save that could never fit (QFN's make_room_locked: a write
    // that would not fit even if every evictable file went is refused, and evicts nothing).
    if (cfg_.dir_cap > 0 && need > cfg_.dir_cap) {
        err = "conv: a chat of " + std::to_string(need >> 20) + " MiB is larger than the session folder's size limit of " +
              std::to_string(cfg_.dir_cap >> 20) + " MiB: it is not saved here";
        return false;
    }
    if (avail >= want && over == 0) return true;
    // (save-room-145) the files that may go.  The file tier's first: a record that has left the RAM, its file
    // the folder's only copy of a cold chat - the last eviction the limit exists for.  Then the files of the
    // records whose state is wholly in RAM (ram_whole): their file is a copy beside the RAM one, and dropping it
    // leaves the chat answerable from RAM - unsaved until it is used again or leaves the RAM (forget_file).
    // Never a record in use - busy, a save or a read under way, one with a fetch - nor the record whose save
    // asks (self: its file is in use, QFN's rule), nor a part whose bytes are only in the file.  Least recently
    // used first, roots last, as in settle; the order between the two kinds is written down in REPORT-save-room-145.
    std::vector<std::pair<Record*, uint64_t>> may, may_ram;
    uint64_t give = 0;
    for (Record* r : recs_) {
        if (r == self || r->busy || r->save || r->fetch) continue;
        std::error_code ec;
        const uint64_t n = fs::file_size(r->file, ec);
        if (r->tier == Tier::file) {
            may.emplace_back(r, ec ? 0 : n);
            give += may.back().second;
        } else if (!ec && ram_whole(*r)) {
            may_ram.emplace_back(r, n);
            give += n;
        }
    }
    for (const OldFile& f : old) give += f.bytes;
    if (over > give) {
        err = "conv: the session folder's size limit of " + std::to_string(cfg_.dir_cap >> 20) + " MiB leaves no room for " +
              std::to_string(need >> 20) + " MiB (" + std::to_string(give >> 20) + " MiB in files that could go)";
        return false;
    }
    if (avail < want && give < want - avail) {
        err = "conv: no room in the session folder: " + std::to_string(need >> 20) + " MiB to write, " +
              std::to_string(avail >> 20) + " MiB free on its disk, " + std::to_string(cfg_.dir_keep_free >> 20) +
              " MiB of that kept free, " + std::to_string(give >> 20) + " MiB in files that could go";
        return false;
    }
    const auto lru = [](const std::pair<Record*, uint64_t>& a, const std::pair<Record*, uint64_t>& b) {   // (roots last, as in settle)
        return a.first->root != b.first->root ? b.first->root : a.first->stamp < b.first->stamp;
    };
    std::sort(may.begin(), may.end(), lru);
    std::sort(may_ram.begin(), may_ram.end(), lru);
    auto left = [&](uint64_t n) { avail += std::min(n, UINT64_MAX - avail), over -= std::min(over, n); };
    int gone = 0;
    uint64_t old_bytes = 0;
    bool any = false;
    for (const OldFile& f : old) {   // (older than any file written here)
        std::error_code ec;
        if (avail >= want && over == 0) break;
        if (fs::remove(f.path, ec)) left(f.bytes), ++gone, old_bytes += f.bytes, any = true;
    }
    if (gone && !freed) std::fprintf(stderr, "[host] the session folder needs room: %d of saguaro-qfn's oldest chat files left\n", gone);
    for (auto& [r, n] : may) {
        if (avail >= want && over == 0) break;
        if (!freed) {   // (the write's own check says each one; the start's pass says one line for them all)
            // (PLAN-session-cap-start-144 step 2) the count is the record's own - read from the file when load_dir
            // indexed it (read_file's header, whole or log) - and a chat the store created and never fed holds none:
            // its file is the header alone, and "a saved conversation of 0 tokens" read as a chat that was lost.
            if (r->fed.empty())
                std::fprintf(stderr, "[host] the session folder %s: a saved file of %.1f MiB with no tokens of its own leaves\n",
                             over ? "is at its size limit" : "has a disk that is short", (double) n / (1u << 20));
            else
                std::fprintf(stderr, "[host] the session folder %s: a saved conversation of %zu tokens leaves\n",
                             over ? "is at its size limit" : "has a disk that is short", r->fed.size());
        }
        left(n);
        drop(*r);
        if (freed) ++freed->convs, freed->bytes += n;
        any = true;
    }
    for (auto& [r, n] : may_ram) {
        if (avail >= want && over == 0) break;
        if (!freed)
            std::fprintf(stderr, "[host] the session folder %s: the file of a chat of %zu tokens in RAM leaves for room - "
                         "it stays, unsaved, until it is used again or leaves the RAM\n",
                         over ? "is at its size limit" : "has a disk that is short", r->fed.size());
        left(n);
        forget_file(*r);
        any = true;
    }
    if (any) ++dir_epoch_;   // (save-room-145: a file left the folder - a save refused for room may find room now)
    if (freed) freed->old_files = gone, freed->bytes += old_bytes;
    return true;
}

bool Store::start_room(std::string& err) {
    if (cfg_.dir.empty()) return true;
    RoomFreed freed;
    if (!dir_room(0, 0, err, &freed)) return false;
    if (freed.old_files || freed.convs)
        std::fprintf(stderr, "[host] the session folder at the start: %d of saguaro-qfn's chat files and %d saved "
                             "conversations left, %.1f GiB freed\n",
                     freed.old_files, freed.convs, (double) freed.bytes / (1ull << 30));
    return true;
}

bool Store::begin_save(Record& r, std::string& err) {
    if (cfg_.dir.empty()) {
        err = "conv: no session dir";
        return false;
    }
    r.refused_cause.clear();   // (save-room-145: every try starts fresh - turn_save's gate reads it after)
    if (r.tier == Tier::file || r.save) return true;
    std::error_code ec;
    if (!r.dirty && !r.file.empty() && fs::exists(r.file, ec)) return true;   // (its file is current)
    if (r.commit && !fs::exists(r.file, ec)) r.commit = 0;
    const bool log = cfg_.append && log_supported();
    fs::create_directories(cfg_.dir, ec);
    char name[64];
    // (the identity is hashed as a blob from the FNV basis: seeding on stamp and folding id into it falls to 0 when
    //  stamp == id and id < 256 - the first step (id ^ id) * prime is 0 - and two chats with one opening then share
    //  a file name, one save overwrites the other and the overwritten chat is gone at the restart)
    const uint64_t ident[2] = {(uint64_t) r.id, r.stamp};
    std::snprintf(name, sizeof name, "conv-%016llx.sgcv",
                  (unsigned long long) fnv(r.fed.data(), r.fed.size() * 4, fnv(ident, sizeof ident)));
    auto s = std::make_shared<Save>();
    s->path = (fs::path(cfg_.dir) / name).string();
    s->old = r.file;
    // (a file taken over from another engine may have this name: they number their conversations alike)
    if (log && r.commit) s->path = r.file;   // (a growing file keeps its name)
    for (int k = 1; s->path != s->old && fs::exists(s->path, ec); ++k)
        s->path = (fs::path(cfg_.dir) / (fs::path(name).stem().string() + "+" + std::to_string(k) + ".sgcv")).string();
    uint64_t need = 0;
    if (log) {
        if (!plan_log(r, *s, err)) return false;
        need = s->bytes + s->log->head.size();
        if (!s->log->append)
            for (const LogPlan::Array& a : s->log->arrays) need += a.skip;
    } else {
        s->pieces = pieces_of(r);
        for (const Piece& p : s->pieces) s->bytes += p.n;
        need = s->bytes;
    }
    const uint64_t before = r.file.empty() || (log && s->log->append) ? 0 : (uint64_t) fs::file_size(r.file, ec);
    if (!dir_room(need, ec ? 0 : before, err, nullptr, &r)) {
        // no room to write it whole again: what is new may still fit onto the file
        if (!log || s->log->append || !r.commit) {
            refuse_room(r, err);   // (save-room-145: remembered, so the turn save is not tried again for nothing)
            return false;
        }
        err.clear();
        if (!dir_room(s->bytes + s->log->head.size(), 0, err, nullptr, &r)) {
            refuse_room(r, err);
            return false;
        }
        s->log->append = true;
    }
    r.save = s;
    io_->save(std::move(s));
    return true;
}

// save-room-145: the room refusal, remembered on the record - what the folder and the record were then, so
// turn_save knows when something changed and the save may be tried again (and when the cause is a new one, said).
void Store::refuse_room(Record& r, const std::string& err) {
    r.refused_stamp = r.stamp;
    r.refused_tokens = r.fed.size();
    r.refused_epoch = dir_epoch_;
    r.refused_flushed = io_ ? io_->replaced_gone() : 0;
    r.refused_cause = room_cause(err);
    ++stats_.room_refusals;
}

// save-room-145: the periodic turn save's try (HostLoop::save_due).  begin_save, with the room refusals gated:
// a save dir_room refused for want of room is not tried again - and says nothing - until something changed (a
// file gone from the folder, the record used or dropped, a new turn), and its refusal is said once per chat and
// cause, not once per try.  leave, the exit save and send out keep calling begin_save: a chat is saved when it
// has to leave the RAM, whatever the folder holds.
bool Store::turn_save(Record& r, std::string& err) {
    err.clear();
    if (!r.refused_cause.empty() && r.stamp == r.refused_stamp && r.fed.size() == r.refused_tokens &&
        dir_epoch_ == r.refused_epoch && (!io_ || io_->replaced_gone() == r.refused_flushed))
        return false;   // (nothing changed since the refusal: not tried again, and nothing said)
    const std::string was = r.refused_cause;
    if (!begin_save(r, err)) {
        if (r.refused_cause.empty()) return false;   // (not a room refusal: the caller says it, as before, every try)
        if (was != r.refused_cause)   // (a new cause for this chat: said once per chat and cause, not once per try)
            std::fprintf(stderr, "[host] turn save: %s\n", err.c_str());
        return false;
    }
    return true;
}

// save-room-145: whether a record's state is wholly in RAM - every part's bytes in its regions (device tier) or
// in its parked / kept bytes (host tier).  Only such a record's file may leave for room: dropping it leaves the
// chat answerable from RAM.  A part whose bytes are only in the file (a windowed part's cells that slid out of
// both its regions, a pinned part's kept region gone) disqualifies it - its file is the only copy of them.
bool Store::ram_whole(const Record& r) const {
    if (r.tier == Tier::device) {
        if (r.views.size() != spec_.state.size()) return false;
        for (size_t i = 0; i < r.views.size(); ++i) {
            const model::PartView& v = r.views[i];
            if (spec_.state[i].tiers == model::Tier::host) {
                if (!v.host.base) return false;   // (a host-only part: all of it in its host region)
            } else {
                if (!v.vram.base) return false;
                // (a windowed part's cells [0, split) live in its host region; without it they are only in the file)
                if (windowed(i) && v.split > 0 && !v.host.base) return false;
            }
        }
        return true;
    }
    if (r.tier == Tier::host) {
        if (r.parked.size() != spec_.state.size()) return false;
        for (size_t i = 0; i < spec_.state.size(); ++i) {
            if (pinned(i)) {
                if (!(i < r.kept.size() && r.kept[i].base)) return false;   // (the whole region is kept)
                continue;
            }
            const int64_t split = i < r.kept_split.size() ? r.kept_split[i] : 0;
            const bool held = i < r.kept.size() && r.kept[i].base;
            const bool copied = !r.parked[i].empty();
            if (windowed(i) && split > 0) {
                // (parked: cells [split, used); kept: cells [0, split) - both, or part of it is only in the file)
                if (!held) return false;
                if (split < (int64_t) r.fed.size() && !copied) return false;
            } else if (!copied && part_bytes(i, (int64_t) r.fed.size()) != 0)
                return false;
        }
        return true;
    }
    return false;   // (the file tier: the file is the only copy)
}

// save-room-145: a RAM record's file leaves for room - the file goes, the record stays.  Its RAM copy is the only
// one of it now: it counts as not saved, and is saved when it is used again, or when it has to leave the RAM for
// good (leave, the exit save, send out) - never at once only to push another file out.
void Store::forget_file(Record& r) {
    std::error_code ec;
    if (!r.file.empty()) fs::remove(r.file, ec);
    r.file.clear();
    r.commit = 0;
    r.file_end = 0;
    r.same = 0;
    r.same_points.clear();
    r.unsaved_for_room = true;
}

void Store::roll_write_day() {
    const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#ifndef _WIN32
    localtime_r(&t, &tm);
#else
    localtime_s(&tm, &t);
#endif
    char day[16];
    std::strftime(day, sizeof day, "%Y-%m-%d", &tm);
    if (write_day_ != day) write_day_ = day, day_written_ = 0;
}

bool Store::over_write_budget() {
    if (!cfg_.write_budget) return false;
    roll_write_day();
    return day_written_ >= cfg_.write_budget;
}

void Store::saved(Record& r, bool again) {
    const std::shared_ptr<Save> s = std::move(r.save);
    const bool leaving = r.leaving;
    r.save = nullptr;
    r.leaving = false;
    if (s->state == IoState::done) {
        r.file = s->path;
        r.dirty = false;
        r.unsaved_for_room = false;   // (save-room-145: its file is here again)
        ++stats_.saves;
        stats_.save_bytes += s->wrote;
        r.commit = s->log ? s->log->done.hash : 0;
        if (s->log) {
            r.file_end = s->log->done.end;
            r.same = (int64_t) r.fed.size();
            r.same_mark = r.mark;
            r.same_points.clear();
            for (const Point& q : r.points) r.same_points.push_back(q.pos);
            stats_.save_bad += s->log->bad;
            std::fprintf(stderr, "[host] conv: a chat of %zu tokens saved: %.1f of %.1f MB written%s, its file %.1f MB\n", r.fed.size(),
                         (double) s->wrote / 1e6, (double) s->log->done.named / 1e6, s->log->append ? "" : " (a new file)",
                         (double) r.file_end / 1e6);
            if (cfg_.append_verify)
                std::fprintf(stderr, "[host] save VERIFY: %llu pieces a save would have left out compared, %llu differ from the file's\n",
                             (unsigned long long) s->log->checked, (unsigned long long) s->log->bad);
        }
        if (cfg_.write_budget) {
            const bool was = over_write_budget();
            day_written_ += s->wrote;
            if (!was && over_write_budget())
                std::fprintf(stderr, "[host] turn save: the day's write budget (%.1f GiB) is spent - chats are written only when they "
                                     "leave the RAM and at the end, until midnight\n", (double) cfg_.write_budget / (1ull << 30));
        }
        if (r.out) {
            sent_.push_back(Sent{std::exchange(r.out, 0), true, r.file, (int64_t) r.fed.size()});
            forget(r);
        } else if (leaving) {
            to_file(r);
        }
    } else if (s->state == IoState::failed && s->log && s->log->stale) {   // (its file is not what it was: all of it, anew)
        std::fprintf(stderr, "[host] save: %s - written whole\n", s->err.c_str());
        r.commit = 0;
        if (!again) return;   // (its owner changes it from here on: the next save writes it)
        std::string err;
        if (begin_save(r, err)) {
            r.leaving = leaving;
        } else {
            std::fprintf(stderr, "[host] save: %s%s\n", err.c_str(), leaving ? " - the conversation leaves the RAM unsaved" : "");
            if (r.out) sent_.push_back(Sent{std::exchange(r.out, 0), false, {}, 0});
            if (leaving) lose(r);
        }
    } else if (s->state == IoState::failed) {
        if (r.out) sent_.push_back(Sent{std::exchange(r.out, 0), false, {}, 0});
        std::fprintf(stderr, "[host] save: %s%s\n", s->err.c_str(), leaving ? " - the conversation leaves the RAM unsaved" : "");
        r.unsaved_at = now();   // (tried again after another delay)
        if (leaving) lose(r);
    }
}

void Store::claim(Record& r) {
    if (!r.save) return;
    if (r.out) sent_.push_back(Sent{std::exchange(r.out, 0), false, {}, 0});   // (it stays)
    r.leaving = false;
    io_->stop(*r.save);
    saved(r, false);
}

bool Store::service(size_t budget) {
    if (!io_) return false;
    bool moved = budget && io_->feed(budget) > 0;
    for (size_t i = 0; i < recs_.size();) {
        Record* r = recs_[i];
        if (r->save && r->save->state != IoState::queued && r->save->state != IoState::running) {
            saved(*r), moved = true;
        } else if (r->fetch && (r->fetch->state == IoState::done || r->fetch->state == IoState::failed)) {
            const auto got = std::move(r->fetched);
            const bool direct = r->fetch->direct;   // chat-restore-direct-145: the read filled the places
            if (r->fetch->state == IoState::done && got->first.older) {
                std::fprintf(stderr, "[host] conv: %s: its last save is damaged - the one before, %zu tokens instead of %zu\n",
                             r->file.c_str(), got->first.fed.size(), r->fed.size());
                r->fed = got->first.fed;
                r->mark = got->first.mark;
                r->older = true;
            }
            if (r->fetch->state == IoState::done && got->first.fed != r->fed) {   // (its cells are not this chat's)
                r->fetch_err = "conv: " + r->file + " holds another save by now";
                if (direct) {
                    free_views(*r);   // (the place goes back; the file stays for the save that owns it)
                    r->tier = Tier::file;
                }
            } else if (r->fetch->state == IoState::done) {
                if (direct) r->parked.clear();   // (the places hold the state - no second copy in RAM)
                else r->parked = std::move(got->second);
                r->ckpt_tokens = std::move(got->first.ckpt_tokens);   // the file's checkpoint comes back with it
                r->ckpt_fixed = std::move(got->first.ckpt_fixed);
                r->points = std::move(got->first.points);
                r->img_keys = std::move(got->first.img_keys);   // (load_dir reads the header only)
                r->tier = direct ? Tier::device : Tier::host;
                r->dirty = false;   // (the file stays until a save replaces it)
                r->commit = got->first.commit;
                r->file_end = got->first.file_end;
                r->same = got->first.same;
                r->same_mark = got->first.same_mark;
                r->same_points = std::move(got->first.same_points);
                ++stats_.loads;
                std::fprintf(stderr, "[host] conv: a chat of %zu tokens read back from its file (%.0f MB, %.0f ms)\n", r->fed.size(),
                             (double) r->fetch->bytes / 1e6, r->fetch->ms);
            } else {
                r->fetch_err = r->fetch->err.empty() ? "conv: the file did not read" : r->fetch->err;
                if (direct) {
                    free_views(*r);   // a read that failed gives the place back
                    r->tier = Tier::file;
                }
            }
            r->fetch = nullptr;
            r->fetched = nullptr;
            moved = true;
        }
        if (i < recs_.size() && recs_[i] == r) ++i;   // (saved() may have dropped it)
    }
    return moved;
}

bool Store::io_pending() const {
    return std::any_of(recs_.begin(), recs_.end(), [](const Record* r) { return r->save || r->fetch; });
}

void Store::wait_io() {
    while (io_pending())
        if (!service(SIZE_MAX)) io_->wait_change(0.01);
}

bool Store::save(Record& r, std::string& err) {
    if (!begin_save(r, err)) return false;
    for (;;) {
        const std::shared_ptr<Save> s = r.save;
        if (!s) return true;
        while (s->state == IoState::queued || s->state == IoState::running)
            if (!io_->feed(SIZE_MAX)) io_->wait_change(0.01);
        err = s->err;
        const bool again = s->log && s->log->stale;   // (then all of it, anew)
        saved(r);
        if (!again) return s->state == IoState::done;
        if (!r.save) return false;
    }
}

namespace {
// A saved file read front to back: its place in the file, and the hash of what was read.  later() leaves a blob for
// read_spans; hash_spans() then takes those and what was read behind them, in the file's order.
struct FileIn {
    struct Span {
        std::vector<uint8_t>* to;
        uint64_t at, n;
        std::vector<uint8_t> after;
    };
    std::vector<Span> spans;
    std::ifstream f;
    uint64_t size = 0, pos = 0;
    FileHash hash;
    uint64_t left() const { return size - pos; }
    bool read(void* dst, uint64_t n) {
        if (n > left()) return false;
        auto* d = static_cast<uint8_t*>(dst);
        for (uint64_t at = 0; at < n;) {   // (hashed while it is still in the cache)
            const size_t k = (size_t) std::min<uint64_t>(n - at, 1u << 20);
            if (!f.read(reinterpret_cast<char*>(d + at), (std::streamsize) k)) return false;
            if (spans.empty()) hash.update(d + at, k);
            else spans.back().after.insert(spans.back().after.end(), d + at, d + at + k);
            at += k;
        }
        pos += n;
        return true;
    }
    bool u64(uint64_t& v) { return read(&v, 8); }
    bool later(std::vector<uint8_t>& to, uint64_t n) {
        const uint64_t at = pos;
        if (!skip(n)) return false;
        if (n) spans.push_back(Span{&to, at, n, {}});
        return true;
    }
    void hash_spans() {
        for (const Span& s : spans) {
            hash.update(s.to->data(), s.to->size());
            hash.update(s.after.data(), s.after.size());
        }
        spans.clear();
    }
    bool skip(uint64_t n) {   // (the hash is void after it)
        if (n > left() || !f.seekg((std::streamoff) n, std::ios::cur)) return false;
        pos += n;
        return true;
    }
};
}  // namespace

bool Store::read_file(const std::string& path, Record& r, bool index_only, std::vector<std::vector<uint8_t>>* bytes,
                      std::string& err, const std::vector<model::PartView>* direct) const {
    std::error_code ec;
    FileIn in;
    in.size = fs::file_size(path, ec);
    if (ec) in.size = 0;
    in.f.open(path, std::ios::binary);
    char magic[8] = {};
    uint64_t n = 0;
    const bool named = in.read(magic, 8);
    if (named && std::memcmp(magic, kLogMagic, 8) == 0) return read_log(path, r, index_only, bytes, err, direct);   // (a hash a chunk of its own)
    if (!named || (std::memcmp(magic, kMagic, 8) != 0 && std::memcmp(magic, kMagicPoints, 8) != 0) || !in.u64(n) ||
        n > (1u << 20)) {
        err = "conv: " + path + " is not a saved conversation of this version";
        return false;
    }
    // every length the file names is bounded by what is left of it: a corrupt length fails here, never as an
    // allocation of its size
    if (n > in.left()) {
        err = "conv: " + path + " is truncated";
        return false;
    }
    std::string ident(n, '\0');
    if (!in.read(ident.data(), n) || ident != cfg_.identity) {
        err = "conv: " + path + " was saved by another model or layout";
        return false;
    }
    uint64_t hint = 0;
    in.u64(hint);
    r.hint = (int64_t) hint;
    auto ints = [&](std::vector<int32_t>& v) {
        uint64_t k = 0;
        if (!in.u64(k) || k > in.left() / 4) return false;
        v.resize(k);
        return in.read(v.data(), k * 4);
    };
    if (!ints(r.fed) || !ints(r.ckpt_tokens)) {
        err = "conv: " + path + " is truncated or corrupt";
        return false;
    }
    if (std::memcmp(magic, kMagicPoints, 8) == 0) {
        uint64_t k = 0, mark = 0;
        bool ok = in.u64(mark) && in.u64(k) && k <= kMaxPoints;
        r.mark = (int32_t) (int64_t) mark;
        for (uint64_t i = 0, last = 0, at = 0; ok && i < k; ++i, last = at) {
            ok = in.u64(at) && at > last && at <= r.fed.size();
            if (ok) r.points.push_back(Point{(int64_t) at, {}});
        }
        if (!ok) {
            err = "conv: " + path + " is truncated or corrupt";
            return false;
        }
    }
    // the parts' blobs: as many as the spec declares, each the size the spec makes it (a per-cell part's
    // used positions, a fixed part's bytes); the checkpoint's: none, or one per part (per-cell ones empty)
    const size_t np = spec_.state.size();
    auto blobs = [&](std::vector<std::vector<uint8_t>>* v, bool ckpt, int64_t pos) {
        uint64_t k = 0;
        if (!in.u64(k) || (k != np && !(ckpt && k == 0))) return false;
        if (v) v->resize(k);
        for (size_t i = 0; i < k; ++i) {
            const model::StatePart& p = spec_.state[i];
            const uint64_t want = ckpt ? (per_cell(p) ? 0 : (uint64_t) part_bytes(i, pos)) : part_bytes(i, (int64_t) r.fed.size());
            uint64_t m = 0;
            if (!in.u64(m) || m != want || m > in.left()) return false;
            // (a part's image is run-major when its arrays are its runs; a host-only part's runs lie in one
            // array over the region's stride - that one stages as before, fill_piece would misread it)
            const bool dimg = !per_cell(p) || file_runs(i) == (int64_t) runs(p);
            if (direct && !ckpt && m && dimg) {
                // chat-restore-direct-145: straight into its place, piece by piece (at most 64 MiB staged).
                // The parts' blobs come before any span, so FileIn hashes the piece as it is read - the
                // file's order holds.  A fixed part's image is its spans' bytes in order; the position is
                // the file's own (the ring's rows).
                std::vector<uint8_t> stage((size_t) std::min<uint64_t>(m, kStage));
                for (uint64_t at = 0; at < m;) {
                    const uint64_t n = std::min(m - at, kStage);
                    if (!in.read(stage.data(), n)) return false;
                    if (!fill_piece(*direct, i, (int64_t) r.fed.size(), m, at, at + n, stage.data())) {
                        // (the file read whole to here: it is the places that refused the image, not a damaged file)
                        err = "conv: the places of this store refused " + path + " - part " + spec_.state[i].name +
                              " does not fit the regions taken for it";
                        return false;
                    }
                    at += n;
                }
                continue;
            }
            if (!(v ? in.later((*v)[i], m) : in.skip(m))) return false;
        }
        return true;
    };
    bool read = blobs(index_only ? nullptr : bytes, false, 0) && blobs(index_only ? nullptr : &r.ckpt_fixed, true, (int64_t) r.ckpt_tokens.size());
    for (Point& q : r.points) read = read && blobs(index_only ? nullptr : &q.fixed, true, q.pos) && (index_only || q.fixed.size() == np);
    // several threads: one spends longer on the fresh memory than on the file, and a first token waits for it
    read = read && read_spans(path, in.spans);
    in.hash_spans();
    if (!read) {
        if (err.empty()) err = "conv: " + path + " is truncated or does not match the model's state parts";   // (a direct read's places refused: its own words stand)
        r.ckpt_fixed.clear();
        return false;
    }
    // the record's picture keys: a file from before them ends here and takes none (the token match alone).  A count
    // that is there must carry every key it names - taking none for a cut list would let the token match alone reuse
    // this state for a chat with other pictures
    r.img_keys.clear();
    if (in.left() == 0) return true;
    uint64_t nk = 0;
    if (!in.u64(nk) || nk > in.left() / 8) {
        err = "conv: " + path + " is truncated in its picture keys";
        return false;
    }
    if (index_only) {
        if (!in.skip(nk * 8)) return false;
    } else {
        r.img_keys.resize((size_t) nk);
        if (!in.read(r.img_keys.data(), nk * 8)) {
            err = "conv: " + path + " is truncated in its picture keys";
            return false;
        }
    }
    // chat-tags-145: the gateway's chat tags, most recent first.  A file from before them carries the trailer
    // right here (or ends) and takes none; a count past kMaxChatTags is not a count but a trailer's first bytes
    r.tags.clear();
    if (in.left() != 0 && in.left() != kTrailer) {
        uint64_t nt = 0;
        if (!in.u64(nt) || nt > kMaxChatTags || nt * 16 > in.left()) {
            err = "conv: " + path + " is cut in its chat tags";
            return false;
        }
        for (uint64_t i = 0; i < nt; ++i) {
            uint64_t t = 0, p = 0;
            if (!in.u64(t) || !in.u64(p)) {
                err = "conv: " + path + " is cut in its chat tags";
                return false;
            }
            r.tags.push_back(ChatTag{t, (int64_t) p});
        }
        if (in.left() != 0 && in.left() != kTrailer) {
            err = "conv: " + path + " is cut in its chat tags";
            return false;
        }
    }
    // the trailer (file_hash.hpp): a file from before it ends here and stands on its lengths
    if (in.left() == 0) return true;
    const uint64_t body = in.pos, have = in.hash.digest();
    char mark[8];
    uint64_t v[2] = {};
    if (in.left() != kTrailer || !in.read(mark, 8) || std::memcmp(mark, kTrailerMark, 8) != 0 || !in.read(v, 16) ||
        v[0] != body) {
        err = "conv: " + path + " is cut in its trailer";
        return false;
    }
    if (!index_only && v[1] != have) {
        err = "conv: " + path + " fails its checksum";
        return false;
    }
    return true;
}

bool Store::read_log(const std::string& path, Record& r, bool index_only, std::vector<std::vector<uint8_t>>* bytes,
                     std::string& err, const std::vector<model::PartView>* direct) const {
    LogFile f;
    LogCommit c, last;
    std::string why = "does not open";
    if (!f.open(path, false) || !log_open(f, c, why)) {
        err = "conv: " + path + " " + why;
        return false;
    }
    if (read_commit(f, c, path, r, index_only, bytes, err, direct)) return true;
    if (!log_open(f, last, why, c.seq)) return false;   // (damaged: the save before it may read)
    r = Record{};
    if (bytes) bytes->clear();
    r.older = true;
    return read_commit(f, last, path, r, index_only, bytes, why, direct);
}

bool Store::read_commit(const LogFile& f, const LogCommit& c, const std::string& path, Record& r, bool index_only,
                        std::vector<std::vector<uint8_t>>* bytes, std::string& err,
                        const std::vector<model::PartView>* direct) const {
    const std::vector<uint8_t>& m = c.record;
    size_t at = 0;
    bool ok = true;
    auto raw = [&](void* p, uint64_t n) {
        ok = ok && n <= m.size() - at;
        if (ok && n) std::memcpy(p, m.data() + at, (size_t) n), at += (size_t) n;
    };
    auto u64 = [&] {
        uint64_t v = 0;
        raw(&v, 8);
        return v;
    };
    auto count = [&](size_t each) {   // (never an allocation past what the record can hold)
        const uint64_t n = u64();
        ok = ok && n <= (m.size() - at) / each;
        return ok ? (size_t) n : 0;
    };
    const uint64_t table = u64();
    std::string ident(count(1), '\0');
    raw(ident.data(), ident.size());
    if (ok && ident != cfg_.identity) {
        err = "conv: " + path + " was saved by another model or layout";
        return false;
    }
    r.hint = (int64_t) u64();
    for (std::vector<int32_t>* v : {&r.fed, &r.ckpt_tokens}) v->resize(count(4)), raw(v->data(), v->size() * 4);
    r.mark = (int32_t) (int64_t) u64();
    const size_t points = count(8);
    ok = ok && points <= kMaxPoints;
    for (size_t i = 0; ok && i < points; ++i) {
        const uint64_t pos = u64();
        ok = ok && pos > (r.points.empty() ? 0 : (uint64_t) r.points.back().pos) && pos <= r.fed.size();
        r.points.push_back(Point{(int64_t) pos, {}});
        r.same_points.push_back((int64_t) pos);
    }
    r.img_keys.resize(count(8));
    raw(r.img_keys.data(), r.img_keys.size() * 8);
    const uint64_t ckpt = u64();
    // chat-tags-145: the gateway's chat tags, most recent first.  A commit from before them ends at the table
    // right here and takes none; one that does not fill the head to the table fails as corrupt (the save
    // before it may read)
    r.tags.clear();
    if (ok && at < table) {
        const size_t nt = count(16);
        ok = ok && nt <= kMaxChatTags;
        for (size_t i = 0; ok && i < nt; ++i) {
            const uint64_t t = u64();
            const uint64_t p = u64();
            r.tags.push_back(ChatTag{t, (int64_t) p});
        }
    }
    const size_t np = spec_.state.size();
    ok = ok && at == table && (ckpt == 0 || ckpt == np);
    r.commit = c.hash;
    r.file_end = c.end;
    r.same = (int64_t) r.fed.size();
    r.same_mark = r.mark;
    if (ok && index_only) return true;
    std::vector<LogArray> arrays;
    ok = ok && log_get_table(c, at, arrays);
    std::vector<std::pair<uint8_t*, LogChunk>> bits;   // every chunk and where it goes
    std::vector<uint64_t> lens;
    size_t next = 0;
    struct Fresh {   // a part's (or a checkpoint's / a point's) bytes: where they go, which arrays fill them
        std::vector<uint8_t>* to;
        uint64_t n;
        uint64_t first;   // the first array's place in the table
    };
    std::vector<Fresh> fresh;
    // chat-restore-direct-145: the direct parts' chunks - read straight into their places (fill_piece),
    // staged a chunk at a time, never a whole part.  (part, array, chunk in it, image offset)
    struct Job {
        size_t i;
        uint64_t a, j, off;
    };
    std::vector<Job> jobs;
    auto want = [&](uint64_t a, uint64_t b, uint64_t size) {
        ok = ok && next < arrays.size() && arrays[next].a == a && arrays[next].b == b && arrays[next].size == size;
        ++next;
    };
    if (ok) {
        bytes->resize(np);
        uint64_t base = 0;   // the arrays before this part's
        for (size_t i = 0; i < np; ++i) {
            const uint64_t n = part_bytes(i, (int64_t) r.fed.size()), k = (uint64_t) file_runs(i);
            for (uint64_t x = 0; n && x < k; ++x) want(array_of(kLive, i), x, n / k);
            // (a part's image is run-major when its arrays are its runs; a host-only part's runs lie in one
            // array over the region's stride - that one stages as before, fill_piece would misread it)
            const bool dimg = !per_cell(spec_.state[i]) || file_runs(i) == (int64_t) runs(spec_.state[i]);
            if (direct && n && dimg) {
                const uint64_t per = n / k, cj = log_chunks(per);
                for (uint64_t x = 0; x < k; ++x)
                    for (uint64_t j = 0; j < cj; ++j) jobs.push_back({i, base + x, j, x * per + j * kLogChunk});
            } else
                fresh.push_back({&(*bytes)[i], n, base});
            base += n ? k : 0;
        }
        auto fixed = [&](uint64_t kind, uint64_t pos, std::vector<std::vector<uint8_t>>& v) {
            v.resize(np);
            for (size_t i = 0; i < np; ++i)
                if (const uint64_t n = per_cell(spec_.state[i]) ? 0 : part_bytes(i, kind == kCkpt ? (int64_t) r.ckpt_tokens.size() : (int64_t) pos)) {
                    want(array_of(kind, i), pos, n);
                    fresh.push_back({&v[i], n, next - 1});
                }
        };
        if (ckpt) fixed(kCkpt, 0, r.ckpt_fixed);
        for (Point& q : r.points) fixed(kPoint, (uint64_t) q.pos, q.fixed);
        ok = ok && next == arrays.size();
    }
    // several threads: one spends longer on the fresh memory than on the file, and a first token waits for it
    ok = ok && on_threads(fresh.size(), [&](size_t i) { return fresh[i].to->resize((size_t) fresh[i].n), true; });
    if (ok) {
        for (const Fresh& fr : fresh) {   // (a part's arrays fill it one after another)
            uint64_t to = 0;
            for (uint64_t ax = fr.first; to < fr.n; ++ax) {
                const LogArray& a = arrays[ax];
                for (size_t i = 0; i < a.chunks.size(); ++i) {
                    bits.emplace_back(fr.to->data() + to + i * kLogChunk, a.chunks[i]);
                    lens.push_back(log_chunk_len(a.size, i));
                }
                to += a.size;
            }
        }
        ok = on_threads(bits.size(), [&](size_t i) {
            return f.read(bits[i].first, (size_t) lens[i], bits[i].second.off) && log_hash(bits[i].first, (size_t) lens[i]) == bits[i].second.hash;
        });
    }
    // chat-restore-direct-145: the direct parts' chunks into their places - each reads its chunk into a
    // staging buffer of its own, checks its hash, and copies it in; the places are this read's alone.
    std::atomic<bool> refused{false};   // (a chunk read whole and hashed, but its place refused the image)
    if (ok && !jobs.empty()) {
        ok = on_threads(jobs.size(), [&](size_t t) {
            const Job& job = jobs[t];
            const LogArray& a = arrays[job.a];
            const size_t len = (size_t) log_chunk_len(a.size, job.j);
            thread_local std::vector<uint8_t> stage;
            stage.resize(len);
            if (!f.read(stage.data(), len, a.chunks[job.j].off) || log_hash(stage.data(), len) != a.chunks[job.j].hash) return false;
            if (!fill_piece(*direct, job.i, (int64_t) r.fed.size(), part_bytes(job.i, (int64_t) r.fed.size()), job.off,
                            job.off + len, stage.data())) {
                refused = true;
                return false;
            }
            return true;
        });
    }
    if (!ok) {
        err = refused
                  ? "conv: the places of this store refused " + path +
                        " - the file's chunks read whole and hashed, but its state does not fit the regions taken for it"
                  : "conv: " + path + " is damaged or does not match the model's state parts";
        r.ckpt_fixed.clear();
    }
    return ok;
}

int Store::load_dir() {
    if (cfg_.dir.empty()) return 0;
    std::error_code ec;
    if (const std::vector<OldFile> old = old_files(cfg_); !old.empty()) {
        uint64_t n = 0;
        for (const OldFile& f : old) n += f.bytes;
        std::fprintf(stderr, "[host] %zu chats saved by saguaro-qfn (%.1f GiB in %s) are not read here: such a chat is read once "
                     "in full when it goes on. The files count to the folder's limit and leave after %.0f days without use\n",
                     old.size(), (double) n / (1 << 30), cfg_.old_dir.c_str(), cfg_.old_days);
    }
    if (!fs::is_directory(cfg_.dir, ec)) return 0;
    int n = 0, longer = 0;
    std::vector<fs::path> stale;
    for (const auto& e : fs::directory_iterator(cfg_.dir, ec)) {
        if (e.path().extension() == ".part" && e.path().stem().extension() == ".sgcv") stale.push_back(e.path());
        if (e.path().extension() != ".sgcv") continue;
        auto* r = new Record;
        std::string err;
        if (!read_file(e.path().string(), *r, true, nullptr, err)) {
            std::fprintf(stderr, "[host] %s - dropped (D-013)\n", err.c_str());
            if (fs::remove(e.path(), ec)) ++dir_epoch_;   // (save-room-145: a file left the folder)
            delete r;
            continue;
        }
        if ((int64_t) r->fed.size() + 1 > cfg_.max_cells) {   // saved under a larger context: kept, not indexed
            ++longer;                                          // (a restart at that context finds it again)
            delete r;
            continue;
        }
        r->id = next_id_++;
        r->tier = Tier::file;
        r->root = r->hint == kRootHint;
        r->file = e.path().string();
        touch(*r);
        recs_.push_back(r);
        ++n;
    }
    for (const fs::path& f : stale) fs::remove(f, ec);   // a save that never finished
    if (longer)
        std::fprintf(stderr, "[host] %d saved conversations in %s are longer than this context (%lld): kept, not "
                     "served\n", longer, cfg_.dir.c_str(), (long long) cfg_.max_cells);
    return n;
}

void Store::send_out(std::span<const int32_t> prompt, int64_t id) {
    std::string err;
    Record* r = cfg_.dir.empty() ? nullptr : match(prompt, 0).rec;
    if (!r || r->out || r->fetch || (r->tier != Tier::file && !begin_save(*r, err))) {
        if (!err.empty()) std::fprintf(stderr, "[host] send out: %s\n", err.c_str());
        sent_.push_back(Sent{id, false, {}, 0});
    } else if (r->save) {
        r->out = id;
    } else {
        sent_.push_back(Sent{id, true, r->file, (int64_t) r->fed.size()});
        forget(*r);
    }
}

Record* Store::adopt(const std::string& file, std::string& err) {
    if (cfg_.dir.empty()) {
        err = "conv: no session dir";
        return nullptr;
    }
    // (PLAN-adopt-room-144) a file a record of this store already holds - the same path: the server listed
    // the folder it stands in among the strays and handed it over again, or the same file is sent twice.  The
    // record is the conversation; taking it in again only marks it used (its stamp rises, so the folder's size
    // check leaves it last).  A second record for one file would let that check's drop delete the file from
    // under the one that stays - the chat gone with it.
    for (Record* o : recs_) {
        if (o->file == file) {
            touch(*o);
            return o;
        }
    }
    auto r = std::make_unique<Record>();
    if (!read_file(file, *r, true, nullptr, err)) return nullptr;
    if ((int64_t) r->fed.size() + 1 > cfg_.max_cells) {
        err = "conv: " + file + " is longer than this context";
        return nullptr;
    }
    std::error_code ec;
    fs::create_directories(cfg_.dir, ec);
    // (two engines number their conversations alike: the same name may stand here already)
    fs::path to = fs::path(cfg_.dir) / fs::path(file).filename();
    for (int k = 1; to != fs::path(file) && fs::exists(to, ec); ++k)
        to = fs::path(cfg_.dir) / (fs::path(file).stem().string() + "-" + std::to_string(k) + ".sgcv");
    fs::rename(file, to, ec);
    if (ec) {
        err = "conv: " + file + " could not be taken over (" + ec.message() + ")";
        return nullptr;
    }
    r->id = next_id_++;
    r->tier = Tier::file;
    r->root = r->hint == kRootHint;
    r->file = to.string();
    touch(*r);
    recs_.push_back(r.get());
    return r.release();
}

void Store::forget(Record& r) {
    // chat-restore-fix-145 (Finding 2.1): a direct read's reader fills the record's own places - forgetting
    // a record whose read is under way must not free them under it.  The record stays until service() takes
    // the read over; every drop caller exempts a fetching record, this is the last line.
    if (r.fetch && r.fetch->direct && (r.fetch->state == IoState::queued || r.fetch->state == IoState::running))
        return;
    if (r.out) sent_.push_back(Sent{r.out, false, {}, 0});
    if (r.save) io_->stop(*r.save);   // (the writer lets go of its memory; a fetch under way owns what it reads into)
    recs_.erase(std::remove(recs_.begin(), recs_.end(), &r), recs_.end());
    free_views(r);
    release_kept(r);
    delete &r;
}

void Store::drop(Record& r, bool keep_file) {
    if (r.save) {
        io_->stop(*r.save);
        if (r.save->state == IoState::done) {
            r.file = r.save->path;
            if (!r.save->log || !r.save->log->append) keep_file = false;
        }
    }
    if (!keep_file && !r.file.empty()) {
        std::error_code ec;
        if (fs::remove(r.file, ec)) ++dir_epoch_;   // (save-room-145: a file left the folder)
    }
    ++stats_.drops;
    forget(r);
}

void Store::settle() {
    // each limit says so once a pass, and only when something goes for it
    bool said = false;
    for (;;) {
        int dev = 0;
        for (Record* r : recs_) dev += r->tier == Tier::device;
        if (dev <= cfg_.resident) break;
        Record* v = idle_device_pick(nullptr);
        if (!v) break;
        if (!said && cfg_.recent_split)
            // with the split on the pick is old-before-recent, not necessarily the stamp LRU
            std::fprintf(stderr, "[host] conv: %d conversations on the card, %d at most: a chat goes to RAM\n",
                         dev, cfg_.resident);
        else if (!said)
            std::fprintf(stderr, "[host] conv: %d conversations on the card, %d at most: the least recently used goes to RAM\n",
                         dev, cfg_.resident);
        said = true;
        std::string err;
        if (!park(*v, err)) {
            std::fprintf(stderr, "[host] park: %s - the conversation leaves the card unsaved\n", err.c_str());
            lose(*v);
        }
    }
    // the conversations in memory (device + host) past `keep`: the LRU idle one goes to its file, or leaves. The
    // files are written beside the running chats, so for the RAM bound they start an eighth early
    uint64_t limit = keep_limit();
    const auto start = [&] { return cfg_.dir.empty() ? limit : limit - limit / 8; };
    // (short of RAM, not of the bound: the experts' copies go before a conversation does, QFN's give-way order)
    if (limit < cfg_.keep_bytes && host_bytes() > start() && give_undo() > 0) limit = keep_limit();
    if (limit < cfg_.keep_bytes && host_bytes() > start() && mem_.freed(-1) > 0 && mem_.reclaim(-1)) limit = keep_limit();
    if (const uint64_t held = host_bytes(); limit < cfg_.keep_bytes && held > start() && cfg_.host_give)
        if (cfg_.host_give((held - start()) / 7 * 8 + (64u << 20)) > 0) limit = keep_limit();
    const uint64_t soft = start();
    said = false;
    for (;;) {
        int held = 0;
        uint64_t bytes = 0;
        Record* v = nullptr;
        for (Record* r : recs_) {
            if (r->tier == Tier::file) {
                bytes += fetch_held(*r);
                continue;
            }
            if (r->leaving) continue;
            held += !r->root;
            bytes += host_held(*r);
            // (a root leaves only for room, and after every idle conversation: QFN pins its root the same way)
            if (!r->busy && (!v || r->root < v->root || (r->root == v->root && r->stamp < v->stamp))) v = r;
        }
        const bool room = !cfg_.keep_bytes || bytes <= soft;
        if ((held <= cfg_.keep && room) || !v || (v->root && room)) break;
        if (!said && held > cfg_.keep)
            std::fprintf(stderr, "[host] conv: %d conversations in memory, %d at most: the least recently used leaves it\n",
                         held, cfg_.keep);
        else if (!said)
            std::fprintf(stderr, "[host] conv: %.2f GB of conversations in RAM, %.2f GB at most: the least recently used leaves it\n",
                         (double) bytes / 1e9, (double) soft / 1e9);
        said = true;
        leave(*v);
    }
    // the bound itself holds: a disk slower than the chats' growth is waited for
    while (cfg_.keep_bytes && io_) {
        uint64_t bytes = 0;
        bool any = false;
        for (Record* r : recs_) {
            bytes += r->tier == Tier::file ? fetch_held(*r) : host_held(*r);
            any |= r->leaving;
        }
        if (!any || bytes <= limit) break;
        if (!service(SIZE_MAX)) io_->wait_change(0.01);
    }
    // the files past four times `keep`: the oldest leave (the cross-model LRU of ARCH 10 is the follow-up)
    said = false;
    for (;;) {
        int files = 0;
        Record* v = nullptr;
        for (Record* r : recs_) {
            if (r->tier != Tier::file) continue;
            ++files;
            if (!r->busy && !r->fetch && (!v || r->stamp < v->stamp)) v = r;
        }
        if (files <= 4 * cfg_.keep || !v) break;
        if (!said)
            std::fprintf(stderr, "[host] conv: %d saved conversations, %d at most: the oldest is deleted\n", files, 4 * cfg_.keep);
        said = true;
        drop(*v);
    }
}

void Store::drop_unsafe() {
    int n = 0, at_work = 0;
    for (Record* r : std::vector<Record*>(recs_)) {
        if (r->busy) r->tainted = true, ++at_work;
        else if (r->tier == Tier::file) continue;
        else if (!r->dirty && !r->save && !r->file.empty()) to_file(*r), ++n;
        else drop(*r), ++n;
    }
    std::fprintf(stderr, "[host] after non-finite logits: %d idle conversations left memory, %d at work are not kept after "
                         "their reply\n", n, at_work);
}

void Store::to_file(Record& r) {
    free_views(r);
    release_kept(r);
    r.parked.clear();
    if (const Point* q = r.commit ? file_ckpt(r) : nullptr) r.ckpt_tokens.resize((size_t) q->pos);
    r.ckpt_fixed.clear();   // (the file holds them; the tokens and places stay to match on)
    for (Point& q : r.points) q.fixed = {};
    r.tier = Tier::file;
}

// The give-way table's rank 1 (saved_ram_copies): the parked records whose disk copy is clean leave for the file
// tier, coldest first - their RAM goes, the conversation reads back from its file.  LIFE-11's write rule: a copy
// leaves only once its file is complete, so a dirty record, one being saved (its memory lent to the writer), a
// leaving, a busy or a root one never gives.
size_t Store::give_saved_copies(size_t want) {
    if (!want || cfg_.dir.empty()) return 0;
    std::vector<Record*> cands;
    for (Record* r : recs_) {
        if (r->busy || r->root || r->leaving || r->save || r->fetch) continue;
        if (r->tier != Tier::host || r->dirty || r->file.empty()) continue;
        std::error_code ec;
        if (!fs::exists(r->file, ec)) continue;
        if (!host_held(*r)) continue;
        cands.push_back(r);
    }
    if (cands.empty()) return 0;
    std::sort(cands.begin(), cands.end(), [](Record* a, Record* b) { return a->stamp < b->stamp; });
    size_t got = 0;
    for (Record* r : cands) {
        if (got >= want) break;
        got += host_held(*r);
        to_file(*r);
    }
    return got;
}

void Store::lose(Record& r) {
    Record last;
    std::string err;
    if (r.file.empty() || !read_file(r.file, last, true, nullptr, err)) return drop(r);
    claim(r);
    to_file(r);
    r.fed = std::move(last.fed);
    r.ckpt_tokens = std::move(last.ckpt_tokens);
    r.points = std::move(last.points);
    r.mark = last.mark;
    r.img_keys = std::move(last.img_keys);
    r.fetch_err.clear();
    r.dirty = false;
    std::fprintf(stderr, "[host] conv: the chat stays as last saved, %zu tokens\n", r.fed.size());
}

void Store::leave(Record& r) {
    std::string err;
    if (!begin_save(r, err)) {
        if (!cfg_.dir.empty()) std::fprintf(stderr, "[host] save: %s - the conversation leaves the RAM unsaved\n", err.c_str());
        lose(r);
    } else if (r.save) {
        r.leaving = true;
    } else {
        to_file(r);
    }
}

double Store::exit_save_s() const {
    if (!io_) return 0;
    uint64_t n = 0;
    for (const Record* r : recs_)
        if (r->tier != Tier::file && r->dirty && !r->fed.empty())
            for (size_t i = 0; i < spec_.state.size(); ++i) n += part_bytes(i, (int64_t) r->fed.size());
    return n ? exit_save_budget_s(n * (uint64_t) std::max(1, cfg_.savers), io_->rate()) : 0;
}

void Store::save_all(bool under_way_only) {
    if (cfg_.dir.empty()) return;
    std::vector<Record*> by_use;
    for (Record* r : recs_)
        if (r->save) by_use.push_back(r);   // (a save under way from before: waited for either way)
    if (!under_way_only) {
        for (Record* r : recs_)
            if (!r->save && !r->fed.empty() && r->tier != Tier::file) by_use.push_back(r);
        std::sort(by_use.begin(), by_use.end(), [](const Record* a, const Record* b) { return a->stamp > b->stamp; });
    }
    size_t current = 0;
    for (Record* r : by_use) {
        std::string err;
        if (!begin_save(*r, err)) {
            std::fprintf(stderr, "[host] save: %s\n", err.c_str());
            continue;
        }
        if (!r->save) ++current;   // (its file is current already)
    }
    std::vector<std::shared_ptr<Save>> saves;
    for (Record* r : recs_)
        if (r->save) saves.push_back(r->save);
    auto open = [&] { return std::count_if(recs_.begin(), recs_.end(), [](const Record* r) { return r->save != nullptr; }); };
    const auto t0 = std::chrono::steady_clock::now();
    const double idle_s = cfg_.exit_idle_s > 0 ? cfg_.exit_idle_s : 20.0;
    const double say_s = cfg_.exit_say_s > 0 ? cfg_.exit_say_s : 10.0;
    uint64_t seen = 0;
    auto last_move = t0, last_say = t0;
    bool idle_end = false;
    if (cfg_.exit_say && !saves.empty()) cfg_.exit_say(exit_save_budget_s(io_->owed(), io_->rate()));
    for (size_t left = open(); left;) {
        const auto now = std::chrono::steady_clock::now();
        uint64_t cur = 0;
        for (const std::shared_ptr<Save>& s : saves) cur += s->written.load();
        if (cur > seen) seen = cur, last_move = now;
        if (std::chrono::duration<double>(now - last_move).count() >= idle_s) {
            idle_end = true;
            break;
        }
        if (cfg_.exit_say && std::chrono::duration<double>(now - last_say).count() >= say_s) {
            last_say = now;
            cfg_.exit_say(exit_save_budget_s(io_->owed(), io_->rate()));
        }
        if (!service(SIZE_MAX)) io_->wait_change(0.01);
        left = open();
    }
    if (idle_end)
        for (Record* r : records()) claim(*r);
    size_t in_set = 0, left = 0;
    for (const Record* r : recs_) {
        if (r->fed.empty() || r->tier == Tier::file) continue;
        ++in_set;
        if (r->dirty) ++left;
    }
    if (saves.empty() && !current && !left) return;   // (no conversation of it: no line)
    const size_t saved = in_set > current + left ? in_set - current - left : 0;
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[host] the exit save ended after %.1f s: %zu chats saved, %zu current already, %zu left", took, saved,
                 current, left);
    if (idle_end && left) std::fprintf(stderr, " - nothing was written for %.0f s; they stay as last saved", idle_s);
    std::fprintf(stderr, "\n");
}

}  // namespace saguaro::conv
