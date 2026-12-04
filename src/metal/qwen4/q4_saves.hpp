// saguaro-qwen4-metal's saved conversations, host side (no llama, no Metal: q4_saves_test.cpp runs it on any CPU).
//
// A conversation is its tokens, libllama's sequence state (llama_state_seq_get_data: the attention K/V and the indexer
// keys of its cells, the recurrent layers' state) and up to kMaxPoints RESTORE POINTS - the recurrent state alone
// (LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) at a position below its end, where a prompt read stopped (the turn boundary):
// the recurrent state cannot step back, the K/V cells below a point are the conversation's own, so a prompt that
// diverges after a point goes on from there.
//
// The file (SAVE / RESTORE and --session-dir): little-endian, written to <path>.tmp and renamed.
//   "SQ4MCONV" u32 version | u32 n, identity text | u32 ctx | u64 n, i32 tokens | [v2: u32 n, {i64 start, i64 n,
//   i32 nx, i32 ny, u64 key} pictures] | u32 n, {i64 pos, u64 n, bytes} points | u64 n, sequence state | "SQ4M-END"
// A conversation with pictures is version 2 (its picture layout: q36's session-log imgs plus the grid the positions need);
// one without stays version 1, byte for byte as before.  A build that reads only version 1 refuses a version 2 file.
// The identity names the model file (name, size, a hash of its first MiB), the K/V type, the vocabulary and the state
// layout; a file whose identity differs is refused, as is one whose sizes do not add up (a torn write).
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4s {

constexpr size_t kMaxPoints = 4;
constexpr char kMagic[9] = "SQ4MCONV";
constexpr char kTrail[9] = "SQ4M-END";
constexpr uint32_t kVersion = 1;      // text only
constexpr uint32_t kVersionPics = 2;  // with the picture layout
constexpr const char* kExt = ".q4mconv";

inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// One machine-readable note for the server (serve/qfn_engine.py session_event_text; saves_check reads them).
inline void sess_note(const char* what, uint64_t tokens, uint64_t bytes, double ms, const char* why) {
    std::printf("INFO sess_event=%s sess_tokens=%llu sess_bytes=%llu sess_ms=%.0f sess_why=%s\n", what,
                (unsigned long long) tokens, (unsigned long long) bytes, ms, why);
    std::fflush(stdout);
}

/// One picture of a conversation (--vision): its cells [start, start + n), vision-qfn's grid (row i at x = i % nx,
/// y = i / nx) and the key it is matched by (the grid with the server's img_keys, else with its rows).
struct Pic {
    int64_t start = 0, n = 0;
    int32_t nx = 0, ny = 0;
    uint64_t key = 0;
    int64_t npos() const { return std::max(nx, ny); }
    bool operator==(const Pic& o) const { return start == o.start && n == o.n && nx == o.nx && ny == o.ny && key == o.key; }
};

struct Point {
    int64_t pos = 0;
    std::vector<uint8_t> rs;   // the recurrent state at pos (tokens [0, pos) read)
};

struct Snap {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> state;
    std::vector<Point> points;   // ascending, below or at tokens.size()
    std::vector<Pic> pics;       // the pictures among the tokens, ascending
    uint64_t bytes() const {
        uint64_t b = state.size() + tokens.size() * 4;
        for (const Point& p : points) b += p.rs.size();
        return b;
    }
};

/// L tokens of a held conversation continue the prompt: a proper start of ids (one token at least left to read).
inline bool prefix_ok(const std::vector<int32_t>& tokens, int64_t L, const std::vector<int32_t>& ids) {
    if (L <= 0 || L > (int64_t) tokens.size() || L >= (int64_t) ids.size()) return false;
    return std::memcmp(tokens.data(), ids.data(), (size_t) L * 4) == 0;
}

/// The furthest place a held conversation of `pos` tokens continues the prompt from: its end, or a restore point; 0 none.
inline int64_t best_place(const std::vector<int32_t>& tokens, int64_t pos, const std::vector<int64_t>& points,
                          const std::vector<int32_t>& ids) {
    if (prefix_ok(tokens, pos, ids)) return pos;
    int64_t best = 0;
    for (int64_t p : points)
        if (p > best && p < pos && prefix_ok(tokens, p, ids)) best = p;
    return best;
}

inline bool same_tokens(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}

/// Where a read of ids from `from` stops for a restore point: the prompt's last turn token after `from` (the start of
/// the reply the next turn renders again); -1 none.
inline int64_t turn_cut(const std::vector<int32_t>& ids, int64_t from, int32_t turn) {
    for (int64_t i = (int64_t) ids.size() - 1; i > from; --i)
        if (ids[(size_t) i] == turn) return i;
    return -1;
}

/// A new point among a conversation's: the one at the same place replaced, ascending, the highest kMaxPoints kept.
inline void add_point(std::vector<Point>& have, Point p) {
    have.erase(std::remove_if(have.begin(), have.end(), [&](const Point& q) { return q.pos == p.pos; }), have.end());
    have.push_back(std::move(p));
    std::sort(have.begin(), have.end(), [](const Point& a, const Point& b) { return a.pos < b.pos; });
    if (have.size() > kMaxPoints) have.erase(have.begin(), have.end() - (long) kMaxPoints);
}

inline std::vector<int64_t> point_pos(const std::vector<Point>& v) {
    std::vector<int64_t> o;
    for (const Point& p : v) o.push_back(p.pos);
    return o;
}

/// The first L tokens of a held conversation with pictures `held` can go on into a request with pictures `want`: the
/// same pictures (place, grid, key) wholly below L on both sides, none of the request's cut by L (q36's imgs_below).
inline bool pics_ok(const std::vector<Pic>& held, const std::vector<Pic>& want, int64_t L) {
    std::vector<Pic> a, b;
    for (const Pic& p : held) {
        if (p.start + p.n <= L) a.push_back(p);
        else if (p.start < L) return false;
    }
    for (const Pic& p : want) {
        if (p.start + p.n <= L) b.push_back(p);
        else if (p.start < L) return false;
    }
    return a == b;
}

/// The place a held conversation (tokens, point positions, pictures, a cut answer's lg_at) continues ids from: its end,
/// a restore point, or (a cut answer) exactly ids - only where its pictures below are the request's; 0 none.
inline int64_t place_in(const std::vector<int32_t>& t, const std::vector<int64_t>& pts, const std::vector<Pic>& pics,
                        int64_t lg_at, const std::vector<int32_t>& ids, const std::vector<Pic>& want) {
    if (t.empty()) return 0;
    const int64_t end = (int64_t) t.size();
    if (pics_ok(pics, want, end)) {
        if (lg_at == end && same_tokens(t, ids)) return lg_at;
        if (prefix_ok(t, end, ids)) return end;
    }
    int64_t best = 0;
    for (int64_t p : pts)
        if (p > best && p < end && prefix_ok(t, p, ids) && pics_ok(pics, want, p)) best = p;
    return best;
}

// ------------------------------------------------------------------------------------------------ identity
inline uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// "model=<name> size=<bytes> head=<hash of its first MiB>" for a model file; "" when it cannot be read.
inline std::string model_identity(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "";
    std::vector<uint8_t> b(1 << 20);
    const size_t n = std::fread(b.data(), 1, b.size(), f);
    std::fseek(f, 0, SEEK_END);
    const long long size = (long long) ftello(f);
    std::fclose(f);
    const size_t sl = path.find_last_of('/');
    char t[64];
    std::snprintf(t, sizeof t, " size=%lld head=%016llx", size, (unsigned long long) fnv1a(b.data(), n));
    return "model=" + (sl == std::string::npos ? path : path.substr(sl + 1)) + t;
}

/// "mmproj=<name> mmproj_size=<bytes>" for the picture tower file (the model's mmproj); "" when there is none (no
/// path, or it cannot be sized).  A conversation that HOLDS pictures is bound to it (F4), so after the user swaps
/// the tower file those conversations are read again instead of continued on the old tower's picture state; a
/// text-only conversation carries no tower field and stays reusable across the swap, as before.  Name + size only
/// (no content read): the tower is a separate file the engine does not otherwise open, and a swap changes its name
/// or its size.
inline std::string vision_identity(const std::string& path) {
    if (path.empty()) return "";
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) return "";
    const size_t sl = path.find_last_of('/');
    const std::string name = (sl == std::string::npos) ? path : path.substr(sl + 1);
    return "mmproj=" + name + " mmproj_size=" + std::to_string((long long) st.st_size);
}

/// The first key=value field two identity texts disagree on, as words ("" when equal).
inline std::string identity_diff(const std::string& want, const std::string& got) {
    if (want == got) return "";
    auto fields = [](const std::string& s) {
        std::vector<std::string> v;
        size_t i = 0;
        while (i < s.size()) {
            size_t j = s.find(' ', i);
            if (j == std::string::npos) j = s.size();
            if (j > i) v.push_back(s.substr(i, j - i));
            i = j + 1;
        }
        return v;
    };
    const auto a = fields(want), b = fields(got);
    for (const std::string& x : a) {
        const std::string k = x.substr(0, x.find('='));
        std::string y = "(none)";
        for (const std::string& z : b)
            if (z.substr(0, z.find('=')) == k) y = z;
        if (y != x) return "saved with " + y + ", this engine has " + x;
    }
    return "saved with another model or settings (" + got + ")";
}

// ------------------------------------------------------------------------------------------------ the file
struct Head {
    std::string ident;
    uint32_t ctx = 0;
    std::vector<int32_t> tokens;
    std::vector<int64_t> points;
    std::vector<Pic> pics;
    uint64_t file_bytes = 0;
};

namespace detail {
inline bool put(std::FILE* f, const void* p, size_t n) { return n == 0 || std::fwrite(p, 1, n, f) == n; }
inline bool get(std::FILE* f, void* p, size_t n) { return n == 0 || std::fread(p, 1, n, f) == n; }
template<class T> bool put_v(std::FILE* f, T v) { return put(f, &v, sizeof v); }
template<class T> bool get_v(std::FILE* f, T& v) { return get(f, &v, sizeof v); }
}  // namespace detail

/// Write snap to path (via path.tmp, renamed); bytes: the file's size.  `tower` (the picture tower's name + size,
/// vision_identity): a conversation that holds pictures is bound to it (F4) - its identity carries the tower, so a
/// tower swap makes the conversation read again; a text-only conversation (or no tower given) carries none and stays
/// reusable across the swap.
inline bool write_file(const std::string& path, const std::string& ident, uint32_t ctx, const Snap& sn, uint64_t& bytes,
                       std::string& err, const std::string& tower = "") {
    using namespace detail;
    const std::string id = (!sn.pics.empty() && !tower.empty()) ? ident + " " + tower : ident;
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "cannot write " + tmp + ": " + std::strerror(errno); return false; }
    bool ok = put(f, kMagic, 8) && put_v(f, sn.pics.empty() ? kVersion : kVersionPics) && put_v(f, (uint32_t) id.size()) &&
              put(f, id.data(), id.size()) && put_v(f, ctx) && put_v(f, (uint64_t) sn.tokens.size()) &&
              put(f, sn.tokens.data(), sn.tokens.size() * 4);
    if (!sn.pics.empty()) {
        ok = ok && put_v(f, (uint32_t) sn.pics.size());
        for (const Pic& p : sn.pics)
            ok = ok && put_v(f, (int64_t) p.start) && put_v(f, (int64_t) p.n) && put_v(f, (int32_t) p.nx) &&
                 put_v(f, (int32_t) p.ny) && put_v(f, (uint64_t) p.key);
    }
    ok = ok && put_v(f, (uint32_t) sn.points.size());
    for (const Point& p : sn.points)
        ok = ok && put_v(f, (int64_t) p.pos) && put_v(f, (uint64_t) p.rs.size()) && put(f, p.rs.data(), p.rs.size());
    ok = ok && put_v(f, (uint64_t) sn.state.size()) && put(f, sn.state.data(), sn.state.size()) && put(f, kTrail, 8);
    ok = ok && std::fflush(f) == 0;
    bytes = ok ? (uint64_t) ftello(f) : 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { err = "writing " + tmp + " failed: " + std::strerror(errno); std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot rename " + tmp + ": " + std::strerror(errno);
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/// The head of a file (identity, tokens, point positions), its sizes checked against the file's length without reading
/// the payload.  f is left at the first point.
inline bool read_head(std::FILE* f, const std::string& path, Head& h, std::string& err) {
    using namespace detail;
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) { err = "cannot open " + path; return false; }
    h.file_bytes = (uint64_t) st.st_size;
    char mg[8];
    uint32_t ver = 0, il = 0;
    uint64_t nt = 0;
    if (!get(f, mg, 8) || std::memcmp(mg, kMagic, 8) != 0) { err = "not a saguaro-qwen4-metal conversation file"; return false; }
    if (!get_v(f, ver) || (ver != kVersion && ver != kVersionPics)) {
        err = "file version " + std::to_string(ver) + " (this engine reads 1 and 2)";
        return false;
    }
    if (!get_v(f, il) || il > 4096) { err = "a damaged file (identity)"; return false; }
    h.ident.resize(il);
    if (!get(f, h.ident.data(), il) || !get_v(f, h.ctx) || !get_v(f, nt) || nt > h.file_bytes / 4) {
        err = "a damaged file (head)";
        return false;
    }
    h.tokens.resize((size_t) nt);
    if (!get(f, h.tokens.data(), (size_t) nt * 4)) { err = "a damaged file (tokens)"; return false; }
    h.pics.clear();
    if (ver == kVersionPics) {   // the pictures: ascending, apart, whole grids, inside the tokens
        uint32_t ni = 0;
        if (!get_v(f, ni) || ni == 0 || ni > nt) { err = "a damaged file (pictures)"; return false; }
        int64_t below = 0;
        for (uint32_t i = 0; i < ni; ++i) {
            Pic p;
            if (!get_v(f, p.start) || !get_v(f, p.n) || !get_v(f, p.nx) || !get_v(f, p.ny) || !get_v(f, p.key) ||
                p.start < below || p.n < 1 || p.nx < 1 || p.ny < 1 || (int64_t) p.nx * p.ny != p.n ||
                p.start + p.n > (int64_t) nt) {
                err = "a damaged file (pictures)";
                return false;
            }
            below = p.start + p.n;
            h.pics.push_back(p);
        }
    }
    uint32_t np = 0;
    if (!get_v(f, np) || np > 64) { err = "a damaged file (tokens)"; return false; }
    const long long first_point = (long long) ftello(f);
    h.points.clear();
    for (uint32_t i = 0; i < np; ++i) {
        int64_t pos = 0;
        uint64_t n = 0;
        if (!get_v(f, pos) || !get_v(f, n) || n > h.file_bytes || fseeko(f, (off_t) n, SEEK_CUR) != 0) {
            err = "a damaged file (points)";
            return false;
        }
        h.points.push_back(pos);
    }
    uint64_t ns = 0;
    if (!get_v(f, ns) || (uint64_t) ftello(f) + ns + 8 != h.file_bytes) { err = "a torn or damaged file (sizes)"; return false; }
    if (fseeko(f, (off_t) ns, SEEK_CUR) != 0 || !get(f, mg, 8) || std::memcmp(mg, kTrail, 8) != 0) {
        err = "a torn file (no end mark)";
        return false;
    }
    fseeko(f, (off_t) first_point, SEEK_SET);
    return true;
}

inline bool read_index(const std::string& path, Head& h, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path + ": " + std::strerror(errno); return false; }
    const bool ok = read_head(f, path, h, err);
    std::fclose(f);
    return ok;
}

/// The whole file, refused when its identity is not `ident` (or, for a picture conversation, not `ident` + this
/// engine's `tower`), or it holds more than `max_tokens` tokens.  A file whose identity carries no tower field -
/// text-only, or written before the tower joined the identity - matches `ident` and is reusable as before; a picture
/// file saved with another tower is refused (its pictures are read again).
inline bool read_file(const std::string& path, const std::string& ident, int64_t max_tokens, Snap& sn, std::string& err,
                      const std::string& tower = "") {
    using namespace detail;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path + ": " + std::strerror(errno); return false; }
    Head h;
    bool ok = read_head(f, path, h, err);
    const std::string img_ident = tower.empty() ? ident : ident + " " + tower;
    if (ok && h.ident != ident && h.ident != img_ident) {
        const bool other_tower = h.ident.size() > ident.size() &&
                                 std::memcmp(h.ident.data(), ident.data(), ident.size()) == 0 &&
                                 h.ident[ident.size()] == ' ';
        err = "refused: " + (other_tower ? "saved with another picture tower (its pictures are read again)"
                                         : identity_diff(ident, h.ident));
        ok = false;
    }
    if (ok && (int64_t) h.tokens.size() > max_tokens) {
        err = "refused: " + std::to_string(h.tokens.size()) + " tokens do not fit this engine's context (" +
              std::to_string(max_tokens) + ")";
        ok = false;
    }
    if (ok && h.tokens.empty()) { err = "an empty conversation"; ok = false; }
    sn = Snap{};
    for (size_t i = 0; ok && i < h.points.size(); ++i) {
        Point p;
        uint64_t n = 0;
        ok = get_v(f, p.pos) && get_v(f, n);
        if (ok) {
            p.rs.resize((size_t) n);
            ok = get(f, p.rs.data(), (size_t) n);
        }
        if (ok) sn.points.push_back(std::move(p));
        else err = "a damaged file (points)";
    }
    uint64_t ns = 0;
    if (ok) {
        ok = get_v(f, ns);
        if (ok) {
            sn.state.resize((size_t) ns);
            ok = get(f, sn.state.data(), (size_t) ns);
        }
        if (!ok) err = "a damaged file (state)";
    }
    std::fclose(f);
    if (!ok) { sn = Snap{}; return false; }
    sn.tokens = std::move(h.tokens);
    sn.pics = std::move(h.pics);
    return true;
}

// ------------------------------------------------------------------------------------------------ --session-dir
/// The folder every finished turn is saved to: one file a conversation, rewritten whole by a writer thread (the serve
/// loop only copies the state); its index (each file's tokens and point positions) lets a prompt find the longest saved
/// start of it.  Files this engine cannot read are left alone; the least recently used go past max_files / max_bytes.
struct Folder {
    struct Entry {
        std::string name;
        std::vector<int32_t> tokens;
        std::vector<int64_t> points;
        uint64_t bytes = 0;
        uint64_t used = 0;
        std::vector<Pic> pics;
    };
    struct Job {
        std::string name, why;
        Snap snap;
        double capture_ms = 0;
    };
    std::string dir, ident;
    std::string tower;   // the picture tower's identity (vision_identity): a saved conversation that holds pictures
                         // is bound to it (F4), so a tower swap makes those read again; text-only stays reusable
    uint32_t ctx = 0;
    size_t max_files = 64;
    uint64_t max_bytes = 64ull << 30;
    bool quiet = false;   // (tests: no INFO lines)

    std::mutex mu;
    std::condition_variable cv;
    std::vector<Entry> idx;
    std::deque<Job> q;
    bool busy = false, ending = false;
    uint64_t clock = 0;
    std::thread th;

    std::string path(const std::string& n) const { return dir + "/" + n; }
    void note(const char* what, uint64_t t, uint64_t b, double ms, const char* why) {
        if (!quiet) sess_note(what, t, b, ms, why);
    }

    static std::string new_name() {
        static std::mt19937_64 rng(std::random_device{}() ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
        char b[48];
        std::snprintf(b, sizeof b, "q4m-%016llx%s", (unsigned long long) rng(), kExt);
        return b;
    }

    /// Make the folder, index what it holds (oldest first by mtime), start the writer.  false: no folder.
    bool open(std::string& err) {
        std::error_code ec;   // (every missing parent, like mkdir -p)
        std::filesystem::create_directories(dir, ec);
        DIR* d = opendir(dir.c_str());
        if (!d) { err = "cannot open the folder " + dir; return false; }
        std::vector<std::pair<long long, std::string>> names;
        while (dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            const size_t L = std::strlen(kExt);
            if (n.size() > L + 4 && n.compare(n.size() - L - 4, L + 4, std::string(kExt) + ".tmp") == 0) {
                std::remove(path(n).c_str());
            } else if (n.size() > L && n.compare(n.size() - L, L, kExt) == 0) {
                struct stat st {};
                stat(path(n).c_str(), &st);
                names.push_back({(long long) st.st_mtime, n});
            }
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        uint64_t total = 0;
        for (const auto& [t, n] : names) {
            Head h;
            std::string e2;
            if (!read_index(path(n), h, e2)) {
                note("deleted", 0, h.file_bytes, 0, "unreadable");
                std::remove(path(n).c_str());
                continue;
            }
            // A file is this engine's when its identity is the engine's base (text-only, or a picture conversation
            // written before the tower joined the identity) or the base + this engine's tower (a picture conversation
            // of this tower).  A picture file saved with another tower is left alone (its pictures are read again),
            // said once; anything else foreign (another model or layout) is left alone too.
            const std::string img_ident = tower.empty() ? ident : ident + " " + tower;
            if (h.ident != ident && h.ident != img_ident) {
                // said once whether this engine has a tower or not (as q36's folder does: the line fires whenever the
                // kept file carries a tower field, including an engine started without --vision-mmproj - F4 review nit 5)
                if (!quiet && h.ident.size() > ident.size() &&
                    std::memcmp(h.ident.data(), ident.data(), ident.size()) == 0 && h.ident[ident.size()] == ' ')
                    std::fprintf(stderr, "saguaro-qwen4-metal: session dir: %s kept, not reused: saved with another "
                                         "picture tower (its pictures are read again)\n", n.c_str());
                continue;
            }
            idx.push_back({n, std::move(h.tokens), std::move(h.points), h.file_bytes, ++clock, std::move(h.pics)});
            total += h.file_bytes;
        }
        note("opened", idx.size(), total, 0, "start");
        th = std::thread([this] { writer(); });
        return true;
    }

    /// The saved conversation that continues ids (with pictures want) furthest: its name and that place ("" none).
    std::string best(const std::vector<int32_t>& ids, const std::vector<Pic>& want, int64_t& at) {
        std::lock_guard<std::mutex> lk(mu);
        std::string name;
        at = 0;
        for (const Entry& e : idx) {
            const int64_t p = place_in(e.tokens, e.points, e.pics, -1, ids, want);
            if (p > at) { at = p; name = e.name; }
        }
        return name;
    }

    /// A saved conversation whole: from the writer's queue when its save has not been written yet.
    bool fetch(const std::string& name, int64_t max_tokens, Snap& sn, std::string& err) {
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = q.rbegin(); it != q.rend(); ++it)
                if (it->name == name) { sn = it->snap; touch(name); return true; }
        }
        // (a write in progress finishes first: the file is renamed into place whole)
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !busy; });
        const bool ok = read_file(path(name), ident, max_tokens, sn, err, tower);
        if (ok) touch(name);
        else drop(name, "unreadable");
        return ok;
    }

    /// Queue a save: the index has it at once; a queued older save of the same conversation is replaced.
    void push(Job j) {
        std::lock_guard<std::mutex> lk(mu);
        Entry* e = find(j.name);
        if (!e) { idx.push_back({j.name, {}, {}, 0, 0}); e = &idx.back(); }
        e->tokens = j.snap.tokens;
        e->points = point_pos(j.snap.points);
        e->pics = j.snap.pics;
        e->used = ++clock;
        for (Job& o : q)
            if (o.name == j.name) { o = std::move(j); cv.notify_all(); return; }
        q.push_back(std::move(j));
        cv.notify_all();
    }

    /// Write what is queued (up to timeout_s), then stop the writer.
    void stop(double timeout_s) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return q.empty() && !busy; });
            ending = true;
            q.clear();
            cv.notify_all();
        }
        if (th.joinable()) th.join();
    }
    ~Folder() { if (th.joinable()) stop(0); }

    size_t size() {
        std::lock_guard<std::mutex> lk(mu);
        return idx.size();
    }

private:
    Entry* find(const std::string& n) {
        for (Entry& e : idx)
            if (e.name == n) return &e;
        return nullptr;
    }
    void touch(const std::string& n) {
        if (Entry* e = find(n)) e->used = ++clock;
    }
    void drop(const std::string& n, const char* why) {
        for (size_t i = 0; i < idx.size(); ++i)
            if (idx[i].name == n) {
                note("deleted", idx[i].tokens.size(), idx[i].bytes, 0, why);
                idx.erase(idx.begin() + (long) i);
                std::remove(path(n).c_str());
                return;
            }
    }
    /// (under mu) the least recently used files go until the folder is within its bounds; `keep` stays.
    void bound(const std::string& keep) {
        for (;;) {
            uint64_t total = 0;
            for (const Entry& e : idx) total += e.bytes;
            if (idx.size() <= max_files && total <= max_bytes) return;
            long old = -1;
            for (size_t i = 0; i < idx.size(); ++i)
                if (idx[i].name != keep && (old < 0 || idx[i].used < idx[(size_t) old].used)) old = (long) i;
            if (old < 0) return;
            drop(idx[(size_t) old].name, "lru");
        }
    }
    void writer() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return ending || !q.empty(); });
            if (ending) return;
            Job j = std::move(q.front());
            q.pop_front();
            busy = true;
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t bytes = 0;
            std::string err;
            const bool ok = write_file(path(j.name), ident, ctx, j.snap, bytes, err, tower);
            const double ms = ms_since(t0) + j.capture_ms;
            lk.lock();
            busy = false;
            if (ok) {
                if (Entry* e = find(j.name)) e->bytes = bytes;
                note("turn_saved", j.snap.tokens.size(), bytes, ms, j.why.c_str());
                bound(j.name);
            } else {
                std::fprintf(stderr, "saguaro-qwen4-metal: session dir: %s\n", err.c_str());
                note("write_failed", j.snap.tokens.size(), 0, ms, "io");
            }
            cv.notify_all();
        }
    }
};

}  // namespace q4s
