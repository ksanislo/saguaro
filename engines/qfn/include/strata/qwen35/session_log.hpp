// src/qwen35 (include side): the q36 engine's saved conversations (Qwen3.6 and Qwen4 on the runtime driver).
//
// A conversation's state is a list of SEGMENTS the engine names (Engine::state_segs): a fixed block (a GDN layer's conv
// or recurrent rows, the MTP seed, the PLE conv history) or a RUN of units along the cells (a layer's K / V rows, the
// QSA indexer's raw keys, its pooled blocks - one unit per `per` cells), each with `rows` rows (a K cache laid out per KV
// head) and `part` the GPU of a layer split that holds it.  The layout is the engine's, not this file's: fp32 or int8
// K / V, per-card parts, any record size - a file whose segment table is not the engine's is refused, one rule.
//
// A file is a LOG of records: the first one (base) holds the whole state at its position; each later one (turn) keeps
// the first `base_pos` cells of the state before it and appends cells [base_pos, pos), with the fixed blocks again in
// full.  So a conversation's next turn adds only what it read and wrote (a turn that went on from a restore point
// truncates first: base_pos below the last position).  A torn last record (power loss mid-append) is ignored: the
// state is the one before it.  The GDN recurrent state cannot be rewound, so a record also carries RESTORE POINTS:
// the fixed blocks at a position below its end (the turn boundary the prompt read stopped at, SAGUARO_CACHE_MESSAGE_
// BOUNDARY's message start) - a prompt that diverges after one goes on from there with the cells below it.
//
// Little-endian, fixed-width; the hashes catch corruption, they do not authenticate: restore trusted files only.
// Pure host code (no CUDA): src/qwen35/q36_session_test.cpp checks it on any CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#define Q36L_FSYNC _commit
#define Q36L_FILENO _fileno
#define Q36L_TRUNC(f, n) _chsize_s(_fileno(f), (long long) (n))
#define Q36L_SEEK(f, o, w) _fseeki64(f, (long long) (o), w)
#define Q36L_TELL(f) _ftelli64(f)
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#define Q36L_FSYNC fsync
#define Q36L_FILENO fileno
#define Q36L_TRUNC(f, n) ftruncate(fileno(f), (off_t) (n))
#define Q36L_SEEK(f, o, w) fseeko(f, (off_t) (o), w)
#define Q36L_TELL(f) ((long long) ftello(f))
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "q36 session logs are little-endian: this build cannot read or write them"
#endif

namespace strata::qwen35::sess {

constexpr size_t kMaxPoints = 4;   // restore points a conversation keeps (the highest ones)

/// The allocator of a conversation's host payload (Snap::data: GBs for a long conversation): a resize does not zero it
/// (every byte is written next - the state copied in, a file replayed), and a large one is its own mapping with
/// transparent huge pages asked for (Linux), so a park's fresh copy is not one 4 KiB page fault after another.
template <class T>
struct PayloadAlloc {
    using value_type = T;
    static constexpr size_t kBig = (size_t) 32 << 20;
    PayloadAlloc() = default;
    template <class U>
    PayloadAlloc(const PayloadAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t b = n * sizeof(T);
#if defined(__linux__)
        if (b >= kBig) {
            void* p = ::mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
#if defined(MADV_HUGEPAGE)
            (void) ::madvise(p, b, MADV_HUGEPAGE);
#endif
            return static_cast<T*>(p);
        }
#endif
        return static_cast<T*>(::operator new(b));
    }
    void deallocate(T* p, size_t n) noexcept {
#if defined(__linux__)
        if (n * sizeof(T) >= kBig) {
            ::munmap(p, n * sizeof(T));
            return;
        }
#endif
        ::operator delete(p);
    }
    template <class U>
    void construct(U* p) noexcept(noexcept(::new ((void*) p) U)) { ::new ((void*) p) U; }   // (default-init: no zeroing)
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new ((void*) p) U(std::forward<A>(a)...); }
    template <class U>
    bool operator==(const PayloadAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PayloadAlloc<U>&) const noexcept { return false; }
};
using Payload = std::vector<uint8_t, PayloadAlloc<uint8_t>>;

/// Several memcpys on several threads (a park's or a restore's GBs; one thread copies ~3 GB/s here): pieces of 8 MiB
/// over up to `threads` threads; under 64 MiB in all, on this one.  The same bytes.
struct CopyJob {
    void* dst;
    const void* src;
    size_t n;
};
inline void par_copy(const std::vector<CopyJob>& jobs, unsigned threads = 8) {
    const size_t piece = (size_t) 8 << 20;
    std::vector<CopyJob> p;
    size_t total = 0;
    for (const CopyJob& j : jobs) {
        total += j.n;
        for (size_t o = 0; o < j.n; o += piece)
            p.push_back({static_cast<uint8_t*>(j.dst) + o, static_cast<const uint8_t*>(j.src) + o, std::min(piece, j.n - o)});
    }
    const unsigned T = (unsigned) std::min<size_t>(threads, p.size());
    if (total < ((size_t) 64 << 20) || T < 2) {
        for (const CopyJob& j : p) std::memcpy(j.dst, j.src, j.n);
        return;
    }
    auto run = [&](unsigned t) {
        for (size_t k = t; k < p.size(); k += T) std::memcpy(p[k].dst, p[k].src, p[k].n);
    };
    std::vector<std::thread> th;
    for (unsigned t = 1; t < T; ++t) th.emplace_back(run, t);
    run(0);
    for (std::thread& x : th) x.join();
}

/// One piece of a conversation's state.  kind 0: fixed (rows x unit bytes); kind 1: a run, rows x (cells / per) x unit.
struct Seg {
    uint32_t kind = 0, part = 0, tag = 0, rows = 1;
    uint64_t unit = 0;
    uint32_t per = 1;
    bool operator==(const Seg& o) const {
        return kind == o.kind && part == o.part && tag == o.tag && rows == o.rows && unit == o.unit && per == o.per;
    }
    bool operator!=(const Seg& o) const { return !(*this == o); }
};
inline uint64_t seg_units(const Seg& s, int64_t cells) {
    return s.kind == 0 ? 1 : (uint64_t) (cells < 0 ? 0 : cells) / (s.per ? s.per : 1);
}
/// bytes of segment s in a payload over cells [lo, hi): a fixed one whole, a run its units in the range
inline uint64_t seg_bytes(const Seg& s, int64_t lo, int64_t hi) {
    if (s.kind == 0) return (uint64_t) s.rows * s.unit;
    const uint64_t a = seg_units(s, lo), b = seg_units(s, hi);
    return b > a ? (uint64_t) s.rows * (b - a) * s.unit : 0;
}
inline uint64_t payload_bytes(const std::vector<Seg>& segs, int64_t lo, int64_t hi) {
    uint64_t n = 0;
    for (const Seg& s : segs) n += seg_bytes(s, lo, hi);
    return n;
}
inline uint64_t fixed_bytes(const std::vector<Seg>& segs) {
    uint64_t n = 0;
    for (const Seg& s : segs) n += s.kind == 0 ? (uint64_t) s.rows * s.unit : 0;
    return n;
}

struct Img {
    int64_t cell = 0, n = 0;
    uint64_t hash = 0;
    bool operator==(const Img& o) const { return cell == o.cell && n == o.n && hash == o.hash; }
};

/// A restore point: the fixed blocks at `pos` (the cells below it are the conversation's own).
struct Point {
    int64_t pos = 0;
    int32_t rdelta = 0;
    std::vector<int32_t> ple;     // the PLE n-gram window at pos (q4), oldest first
    std::vector<uint8_t> small;   // fixed_bytes(segs)
};

/// A whole conversation on the host: its tokens and pictures, the state at `pos` (payload over [0, pos)), its points.
struct Snap {
    std::vector<int32_t> tokens;  // == pos tokens
    std::vector<Img> imgs;
    int64_t pos = 0;
    int32_t rdelta = 0;
    std::vector<int32_t> ple;
    Payload data;                 // payload_bytes(segs, 0, pos)
    std::vector<Point> points;    // below pos, ascending
    uint64_t bytes() const {
        uint64_t b = data.size() + tokens.size() * 4;
        for (const Point& p : points) b += p.small.size();
        return b;
    }
};

struct Identity {
    uint64_t model = 0, config = 0;
    bool operator==(const Identity& o) const { return model == o.model && config == o.config; }
    bool operator!=(const Identity& o) const { return !(*this == o); }
};

// Non-cryptographic 64-bit hash: FNV-1a rounds and an avalanche (corruption and identity checks only).
class Hasher {
public:
    explicit Hasher(uint64_t seed = 0) : h_(seed ^ 0xcbf29ce484222325ull) {}
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h_ = (h_ ^ p[i]) * 0x100000001b3ull;
            h_ = (h_ << 13) | (h_ >> 51);
        }
    }
    uint64_t digest() const {
        uint64_t x = h_;
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
        x ^= x >> 29; x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 32;
        return x;
    }
private:
    uint64_t h_;
};
inline uint64_t hash64(const void* d, size_t n, uint64_t seed) {
    Hasher h(seed);
    h.update(d, n);
    return h.digest();
}

/// The model file's sampled fingerprint: size, first and last MiB (core's rule).  0 + `error` when it cannot be read.
inline uint64_t file_fingerprint(const std::string& path, std::string& error, uint64_t seed = 0x51364d4full) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { error = "cannot read " + path; return 0; }
    Q36L_SEEK(f, 0, SEEK_END);
    const long long size = Q36L_TELL(f);
    if (size < 0) { std::fclose(f); error = "cannot size " + path; return 0; }
    Hasher h(seed);
    const uint64_t sz = (uint64_t) size;
    h.update(&sz, 8);
    std::vector<uint8_t> buf((size_t) 1 << 20);
    Q36L_SEEK(f, 0, SEEK_SET);
    h.update(buf.data(), std::fread(buf.data(), 1, buf.size(), f));
    const long long tail = size > (long long) buf.size() ? size - (long long) buf.size() : 0;
    Q36L_SEEK(f, tail, SEEK_SET);
    h.update(buf.data(), std::fread(buf.data(), 1, buf.size(), f));
    std::fclose(f);
    const uint64_t d = h.digest();
    return d ? d : 1;
}

// ---- the identity rule a prompt continues a held conversation by (live, parked, saved: one rule)

/// The pictures of `imgs` that lie wholly below `L`; false when one straddles L (its rows are not all in the state).
inline bool imgs_below(const std::vector<Img>& imgs, int64_t L, std::vector<Img>& out) {
    out.clear();
    for (const Img& k : imgs) {
        if (k.cell + k.n <= L) out.push_back(k);
        else if (k.cell < L) return false;
    }
    return true;
}
/// Whether the first L tokens of a held conversation (tokens, imgs) can be continued by the prompt (ids, req): L a
/// proper start of ids (a token is left to read for the next logits) with the same pictures below it.
inline bool prefix_ok(const std::vector<int32_t>& tokens, const std::vector<Img>& imgs, int64_t L,
                      const std::vector<int32_t>& ids, const std::vector<Img>& req) {
    if (L <= 0 || L > (int64_t) tokens.size() || L >= (int64_t) ids.size()) return false;
    if (std::memcmp(tokens.data(), ids.data(), (size_t) L * 4) != 0) return false;
    std::vector<Img> a, b;
    return imgs_below(imgs, L, a) && imgs_below(req, L, b) && a == b;
}
/// The furthest place a held conversation continues the prompt from: its end, or one of its restore points.  0: none.
inline int64_t best_place(const std::vector<int32_t>& tokens, const std::vector<Img>& imgs, int64_t pos,
                          const std::vector<int64_t>& points, const std::vector<int32_t>& ids,
                          const std::vector<Img>& req) {
    if (prefix_ok(tokens, imgs, pos, ids, req)) return pos;
    int64_t best = 0;
    for (int64_t p : points)
        if (p > best && p < pos && prefix_ok(tokens, imgs, p, ids, req)) best = p;
    return best;
}

/// Points after a record that keeps the first `base_pos` cells and brings `fresh`: the old ones at or below base_pos,
/// the new ones replacing any at the same place; ascending, the highest kMaxPoints.
inline void merge_points(std::vector<Point>& have, int64_t base_pos, std::vector<Point> fresh) {
    std::vector<Point> out;
    for (Point& p : have)
        if (p.pos <= base_pos) out.push_back(std::move(p));
    for (Point& p : fresh) {
        out.erase(std::remove_if(out.begin(), out.end(), [&](const Point& q) { return q.pos == p.pos; }), out.end());
        out.push_back(std::move(p));
    }
    std::sort(out.begin(), out.end(), [](const Point& a, const Point& b) { return a.pos < b.pos; });
    if (out.size() > kMaxPoints) out.erase(out.begin(), out.end() - (long) kMaxPoints);
    have = std::move(out);
}

// ---- the log file

constexpr char kMagic[8] = {'Q', '3', '6', 'S', 'L', 'O', 'G', '1'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kBase = 1, kTurn = 2;
constexpr size_t kPrefix = 8 + 4 + 4 + 8 + 8 + 8 + 8 + 8;   // magic kind version meta_bytes meta_hash pay_bytes pay_hash prefix_hash

/// One record to write: the state's cells [base_pos, pos) (a base record: base_pos 0) and its fixed blocks.
struct Record {
    uint32_t kind = kBase;
    int64_t pos = 0, base_pos = 0;
    int32_t rdelta = 0;
    std::vector<int32_t> ple;
    std::vector<int32_t> tokens;  // [base_pos, pos)
    std::vector<Img> imgs;        // every picture below pos
    std::vector<Point> points;    // new or changed points (pos <= this pos)
    const uint8_t* data = nullptr;  // payload_bytes(segs, base_pos, pos)
    size_t data_bytes = 0;
};

namespace detail {
struct Out {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i))); }
    void i32s(const std::vector<int32_t>& v) { for (int32_t x : v) u32((uint32_t) x); }
};
struct In {
    const uint8_t* p;
    size_t n, at = 0;
    bool bad = false;
    bool need(size_t k) {
        if (bad || n - at < k) { bad = true; return false; }
        return true;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= (uint32_t) p[at + i] << (8 * i);
        at += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t) p[at + i] << (8 * i);
        at += 8;
        return v;
    }
    bool i32s(std::vector<int32_t>& v, uint64_t count) {
        if (count > (n - at) / 4) { bad = true; return false; }
        v.resize((size_t) count);
        for (auto& x : v) x = (int32_t) u32();
        return !bad;
    }
};
inline uint64_t get64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}
inline uint32_t get32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << (8 * i);
    return v;
}
inline std::vector<uint8_t> meta_bytes(const Identity& id, const std::vector<Seg>& segs, const Record& r) {
    Out o;
    o.u64(id.model);
    o.u64(id.config);
    o.u32((uint32_t) segs.size());
    for (const Seg& s : segs) {
        o.u32(s.kind); o.u32(s.part); o.u32(s.tag); o.u32(s.rows); o.u64(s.unit); o.u32(s.per); o.u32(0);
    }
    o.u64((uint64_t) r.pos);
    o.u64((uint64_t) r.base_pos);
    o.u32((uint32_t) r.rdelta);
    o.u32((uint32_t) r.ple.size());
    o.i32s(r.ple);
    o.u64((uint64_t) r.tokens.size());
    o.i32s(r.tokens);
    o.u64((uint64_t) r.imgs.size());
    for (const Img& k : r.imgs) { o.u64((uint64_t) k.cell); o.u64((uint64_t) k.n); o.u64(k.hash); }
    o.u32((uint32_t) r.points.size());
    for (const Point& p : r.points) {
        o.u64((uint64_t) p.pos);
        o.u32((uint32_t) p.rdelta);
        o.u32((uint32_t) p.ple.size());
        o.i32s(p.ple);
    }
    return std::move(o.b);
}
inline std::vector<uint8_t> prefix_bytes(uint32_t kind, const std::vector<uint8_t>& meta, uint64_t pay_bytes,
                                         uint64_t pay_hash) {
    Out o;
    for (char c : kMagic) o.b.push_back((uint8_t) c);
    o.u32(kind);
    o.u32(kVersion);
    o.u64(meta.size());
    o.u64(hash64(meta.data(), meta.size(), 0x4d455441ull));
    o.u64(pay_bytes);
    o.u64(pay_hash);
    o.u64(hash64(o.b.data(), o.b.size(), 0x50524546ull));
    return std::move(o.b);
}
inline uint64_t payload_hash(const Record& r) {
    Hasher h(0x5041594cull);
    if (r.data_bytes) h.update(r.data, r.data_bytes);
    for (const Point& p : r.points) h.update(p.small.data(), p.small.size());
    return h.digest();
}
inline bool fsync_dir_of(const std::string& path) {
#if !defined(_WIN32)
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd < 0) return false;
    const bool ok = ::fsync(dfd) == 0;
    ::close(dfd);
    return ok;
#else
    (void) path;
    return true;
#endif
}
/// Writes one record at the file position; progress per 16 MiB.  false: a write failed.
inline bool put_record(std::FILE* f, const Identity& id, const std::vector<Seg>& segs, const Record& r,
                       const std::function<void(uint64_t, uint64_t)>& progress, uint64_t& written) {
    const std::vector<uint8_t> meta = meta_bytes(id, segs, r);
    uint64_t pay = r.data_bytes;
    for (const Point& p : r.points) pay += p.small.size();
    const std::vector<uint8_t> pre = prefix_bytes(r.kind, meta, pay, payload_hash(r));
    const uint64_t total = pre.size() + meta.size() + pay;
    uint64_t done = 0;
    auto put = [&](const uint8_t* d, size_t n) {
        const size_t blk = (size_t) 1 << 24;
        for (size_t o = 0; o < n; o += blk) {
            const size_t k = std::min(blk, n - o);
            if (std::fwrite(d + o, 1, k, f) != k) return false;
            done += k;
            if (progress) progress(done, total);
        }
        return true;
    };
    if (!put(pre.data(), pre.size()) || !put(meta.data(), meta.size())) return false;
    if (r.data_bytes && !put(r.data, r.data_bytes)) return false;
    for (const Point& p : r.points)
        if (!put(p.small.data(), p.small.size())) return false;
    written = total;
    return true;
}
}  // namespace detail

/// The checks every record gets before its state is used.
inline bool check_record(const Record& r, const std::vector<Seg>& segs, uint64_t pay_bytes, std::string& error) {
    if (r.pos < 0 || r.base_pos < 0 || r.base_pos > r.pos) { error = "a record's positions are out of order"; return false; }
    if ((int64_t) r.tokens.size() != r.pos - r.base_pos) { error = "a record's token count is not its cells"; return false; }
    uint64_t want = payload_bytes(segs, r.base_pos, r.pos);
    for (const Point& p : r.points) {
        if (p.pos <= 0 || p.pos >= r.pos) { error = "a restore point lies outside its record"; return false; }
        want += fixed_bytes(segs);
    }
    if (pay_bytes != want) { error = "a record's payload does not match its segments"; return false; }
    for (const Img& k : r.imgs)
        if (k.cell < 0 || k.n <= 0 || k.cell + k.n > r.pos) { error = "a picture lies outside the record"; return false; }
    return true;
}

/// A whole conversation to `path` as one base record: written beside it (created exclusively), flushed, renamed over
/// it, the folder flushed.  A failure leaves any old file untouched.  `bytes`: the file's size.
inline bool write_base(const std::string& path, const Identity& id, const std::vector<Seg>& segs, const Snap& s,
                       uint64_t& bytes, std::string& error,
                       const std::function<void(uint64_t, uint64_t)>& progress = {},
                       const std::function<void(const char*)>& phase = {}) {
    Record r;
    r.kind = kBase;
    r.pos = s.pos;
    r.base_pos = 0;
    r.rdelta = s.rdelta;
    r.ple = s.ple;
    r.tokens = s.tokens;
    r.imgs = s.imgs;
    r.points = s.points;
    r.data = s.data.data();
    r.data_bytes = s.data.size();
    uint64_t pay = r.data_bytes;
    for (const Point& p : r.points) pay += p.small.size();
    if (!check_record(r, segs, pay, error)) return false;
    const std::string tmp = path + ".tmp";
    std::remove(tmp.c_str());
    std::FILE* f = std::fopen(tmp.c_str(), "wbx");
    if (!f) { error = "cannot create " + tmp; return false; }
    uint64_t written = 0;
    bool ok = detail::put_record(f, id, segs, r, progress, written);
    if (ok && phase) phase("flush");
    ok = ok && std::fflush(f) == 0 && Q36L_FSYNC(Q36L_FILENO(f)) == 0;
    std::fclose(f);
    if (!ok) { std::remove(tmp.c_str()); error = "writing " + tmp + " failed"; return false; }
    if (phase) phase("publish");
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        error = "renaming " + tmp + " failed";
        return false;
    }
    detail::fsync_dir_of(path);
    bytes = written;
    return true;
}

/// One turn appended at `end` (the file's last good byte, from scan or the last write: whatever lies past it - a torn
/// append - is cut first).  `end` moves past the record.
inline bool append_turn(const std::string& path, const Identity& id, const std::vector<Seg>& segs, const Record& r,
                        uint64_t& end, std::string& error) {
    uint64_t pay = r.data_bytes;
    for (const Point& p : r.points) pay += p.small.size();
    if (r.kind != kTurn || !check_record(r, segs, pay, error)) {
        if (error.empty()) error = "not a turn record";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "r+b");
    if (!f) { error = "cannot open " + path; return false; }
    bool ok = Q36L_TRUNC(f, end) == 0 && Q36L_SEEK(f, end, SEEK_SET) == 0;
    uint64_t written = 0;
    ok = ok && detail::put_record(f, id, segs, r, {}, written);
    ok = ok && std::fflush(f) == 0 && Q36L_FSYNC(Q36L_FILENO(f)) == 0;
    std::fclose(f);
    if (!ok) { error = "appending to " + path + " failed"; return false; }
    end += written;
    return true;
}

/// What a folder index needs of a file: the conversation at its last good record, without its payload.
struct Index {
    std::vector<int32_t> tokens;
    std::vector<Img> imgs;
    int64_t pos = 0;
    std::vector<int64_t> points;
    uint64_t end = 0;       // the last good record's end (appends go there)
    uint64_t state = 0;     // bytes of the state it holds (payload [0, pos) + points): the compaction rule's yardstick
    int records = 0;
};

struct Limits {
    uint64_t max_tokens = UINT64_MAX;   // the engine's context
    uint64_t max_points_bytes = UINT64_MAX;
};

namespace detail {
/// One pass over the file's records: `on_record` gets each good one's parsed meta and (when `payload`) its payload;
/// the walk stops at the first record that is torn or fails a check (the state is the one before it).  false: the
/// first record is not a good base (not a usable file at all).
inline bool walk(const std::string& path, const Identity& id, const std::vector<Seg>& segs, const Limits& lim,
                 bool payload, const std::function<bool(const Record&, const std::vector<uint8_t>&)>& on_record,
                 uint64_t& end, int& records, std::string& error, bool* foreign = nullptr) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { error = "cannot open " + path; return false; }
    Q36L_SEEK(f, 0, SEEK_END);
    const long long size = Q36L_TELL(f);
    Q36L_SEEK(f, 0, SEEK_SET);
    end = 0;
    records = 0;
    int64_t last_pos = -1;
    std::vector<uint8_t> pre(kPrefix), meta, pay;
    bool good = true;
    while (good) {
        if ((long long) end + (long long) kPrefix > size) break;
        if (std::fread(pre.data(), 1, kPrefix, f) != kPrefix) break;
        if (std::memcmp(pre.data(), kMagic, 8) != 0) { if (!records) error = "not a q36 session log (magic)"; break; }
        if (hash64(pre.data(), kPrefix - 8, 0x50524546ull) != get64(pre.data() + kPrefix - 8)) {
            if (!records) error = "a damaged first record";
            break;
        }
        const uint32_t kind = get32(pre.data() + 8), ver = get32(pre.data() + 12);
        const uint64_t mb = get64(pre.data() + 16), mh = get64(pre.data() + 24), pb = get64(pre.data() + 32),
                       ph = get64(pre.data() + 40);
        if (ver != kVersion) { if (!records) error = "an unsupported session log version"; break; }
        if ((kind != kBase && kind != kTurn) || (records == 0) != (kind == kBase)) {
            if (!records) error = "the log does not start with a whole conversation";
            break;
        }
        if ((uint64_t) size - end - kPrefix < mb || (uint64_t) size - end - kPrefix - mb < pb) break;   // torn
        if (mb > ((uint64_t) 1 << 32)) break;
        meta.resize((size_t) mb);
        if (std::fread(meta.data(), 1, meta.size(), f) != meta.size()) break;
        if (hash64(meta.data(), meta.size(), 0x4d455441ull) != mh) { if (!records) error = "a damaged first record"; break; }
        In in{meta.data(), meta.size()};
        Identity rid;
        rid.model = in.u64();
        rid.config = in.u64();
        if (rid != id) {
            error = "saved with another model or engine";
            if (foreign) *foreign = true;
            good = false;
            break;
        }
        const uint32_t ns = in.u32();
        if (ns != segs.size()) { error = "another state layout (the engine's settings changed)"; if (foreign) *foreign = true; good = false; break; }
        for (const Seg& want : segs) {
            Seg s;
            s.kind = in.u32(); s.part = in.u32(); s.tag = in.u32(); s.rows = in.u32(); s.unit = in.u64(); s.per = in.u32();
            in.u32();
            if (s != want) { good = false; break; }
        }
        if (!good) { error = "another state layout (the engine's settings changed)"; if (foreign) *foreign = true; break; }
        Record r;
        r.kind = kind;
        r.pos = (int64_t) in.u64();
        r.base_pos = (int64_t) in.u64();
        r.rdelta = (int32_t) in.u32();
        in.i32s(r.ple, in.u32());
        in.i32s(r.tokens, in.u64());
        const uint64_t ni = in.u64();
        if (ni > meta.size() / 24) in.bad = true;
        for (uint64_t i = 0; i < ni && !in.bad; ++i) {
            Img k;
            k.cell = (int64_t) in.u64(); k.n = (int64_t) in.u64(); k.hash = in.u64();
            r.imgs.push_back(k);
        }
        const uint32_t np = in.u32();
        if (np > kMaxPoints * 4) in.bad = true;
        for (uint32_t i = 0; i < np && !in.bad; ++i) {
            Point p;
            p.pos = (int64_t) in.u64();
            p.rdelta = (int32_t) in.u32();
            in.i32s(p.ple, in.u32());
            r.points.push_back(std::move(p));
        }
        std::string why;
        if (in.bad || in.at != meta.size()) why = "a malformed record";
        else if ((uint64_t) r.pos > lim.max_tokens) why = "a conversation longer than this engine's context";
        else if (records > 0 && r.base_pos > last_pos) why = "a record that skips cells";
        else if (!check_record(r, segs, pb, why)) {}
        if (!why.empty()) { if (!records) error = why; break; }
        if (payload) {
            pay.resize((size_t) pb);
            if (pb && std::fread(pay.data(), 1, (size_t) pb, f) != pb) break;
            Hasher h(0x5041594cull);
            h.update(pay.data(), pay.size());
            if (h.digest() != ph) { if (!records) error = "a damaged first record (payload)"; break; }
        } else if (Q36L_SEEK(f, pb, SEEK_CUR) != 0) {
            break;
        }
        if (!on_record(r, pay)) { good = false; break; }
        end += kPrefix + mb + pb;
        last_pos = r.pos;
        ++records;
    }
    std::fclose(f);
    if (records == 0 && error.empty()) error = "no whole record in the file";
    return records > 0;
}
}  // namespace detail

/// The folder index of one file (meta only: the payload hashes are checked when it is read back).
inline bool scan(const std::string& path, const Identity& id, const std::vector<Seg>& segs, Index& out,
                 std::string& error, const Limits& lim = {}, bool* foreign = nullptr) {
    Index x;
    auto on = [&](const Record& r, const std::vector<uint8_t>&) {
        x.tokens.resize((size_t) r.base_pos);
        x.tokens.insert(x.tokens.end(), r.tokens.begin(), r.tokens.end());
        x.imgs = r.imgs;
        x.pos = r.pos;
        std::vector<int64_t> keep;
        for (int64_t p : x.points)
            if (p <= r.base_pos) keep.push_back(p);
        for (const Point& p : r.points) {
            keep.erase(std::remove(keep.begin(), keep.end(), p.pos), keep.end());
            keep.push_back(p.pos);
        }
        std::sort(keep.begin(), keep.end());
        if (keep.size() > kMaxPoints) keep.erase(keep.begin(), keep.end() - (long) kMaxPoints);
        x.points = keep;
        x.state = payload_bytes(segs, 0, r.pos) + x.points.size() * fixed_bytes(segs);
        return true;
    };
    if (!detail::walk(path, id, segs, lim, false, on, x.end, x.records, error, foreign)) return false;
    out = std::move(x);
    return true;
}

/// The whole conversation back: every good record replayed (payload hashes checked).
inline bool read(const std::string& path, const Identity& id, const std::vector<Seg>& segs, Snap& out,
                 std::string& error, const Limits& lim = {}, uint64_t* end = nullptr, int* records = nullptr) {
    // each run segment's rows as they grow and shrink; the fixed ones the last record's
    std::vector<std::vector<std::vector<uint8_t>>> run(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) run[i].resize(segs[i].kind == 0 ? 1 : segs[i].rows);
    Snap s;
    const uint64_t fb = fixed_bytes(segs);
    auto on = [&](const Record& r, const std::vector<uint8_t>& pay) {
        size_t off = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            const Seg& g = segs[i];
            if (g.kind == 0) {
                const size_t n = (size_t) (g.rows * g.unit);
                run[i][0].assign(pay.begin() + (long) off, pay.begin() + (long) (off + n));
                off += n;
                continue;
            }
            const uint64_t u0 = seg_units(g, r.base_pos), u1 = seg_units(g, r.pos);
            for (uint32_t row = 0; row < g.rows; ++row) {
                std::vector<uint8_t>& v = run[i][row];
                v.resize((size_t) (u0 * g.unit));
                const size_t n = (size_t) ((u1 > u0 ? u1 - u0 : 0) * g.unit);
                v.insert(v.end(), pay.begin() + (long) off, pay.begin() + (long) (off + n));
                off += n;
            }
        }
        std::vector<Point> fresh = r.points;
        for (Point& p : fresh) {
            p.small.assign(pay.begin() + (long) off, pay.begin() + (long) (off + fb));
            off += (size_t) fb;
        }
        merge_points(s.points, r.base_pos, std::move(fresh));
        s.tokens.resize((size_t) r.base_pos);
        s.tokens.insert(s.tokens.end(), r.tokens.begin(), r.tokens.end());
        s.imgs = r.imgs;
        s.pos = r.pos;
        s.rdelta = r.rdelta;
        s.ple = r.ple;
        return true;
    };
    uint64_t e = 0;
    int nrec = 0;
    try {
        if (!detail::walk(path, id, segs, lim, true, on, e, nrec, error)) return false;
    } catch (const std::bad_alloc&) {
        error = "out of memory reading " + path;
        return false;
    }
    s.data.clear();
    s.data.reserve((size_t) payload_bytes(segs, 0, s.pos));
    for (size_t i = 0; i < segs.size(); ++i)
        for (const auto& v : run[i]) s.data.insert(s.data.end(), v.begin(), v.end());
    if (s.data.size() != payload_bytes(segs, 0, s.pos)) { error = "internal: the replayed state has the wrong size"; return false; }
    out = std::move(s);
    if (end) *end = e;
    if (records) *records = nrec;
    return true;
}

/// Byte offset of segment i's row `row` at unit u, in a payload laid out over cells [lo, hi).
inline uint64_t seg_offset(const std::vector<Seg>& segs, size_t i, int64_t lo, int64_t hi, uint32_t row, uint64_t u) {
    uint64_t off = 0;
    for (size_t j = 0; j < i; ++j) off += seg_bytes(segs[j], lo, hi);
    const Seg& g = segs[i];
    if (g.kind == 0) return off + (uint64_t) row * g.unit;
    const uint64_t n = seg_units(g, hi) - seg_units(g, lo);
    return off + (uint64_t) row * n * g.unit + u * g.unit;
}

/// A payload over [0, pos) cut to [0, p) (p <= pos): each run's first units, the fixed blocks as they are.
template <class Bytes>
inline std::vector<uint8_t> cut_payload(const std::vector<Seg>& segs, const Bytes& data, int64_t pos,
                                        int64_t p) {
    std::vector<uint8_t> out;
    out.reserve((size_t) payload_bytes(segs, 0, p));
    size_t off = 0;
    for (const Seg& g : segs) {
        if (g.kind == 0) {
            out.insert(out.end(), data.begin() + (long) off, data.begin() + (long) (off + g.rows * g.unit));
            off += (size_t) (g.rows * g.unit);
            continue;
        }
        const size_t full = (size_t) (seg_units(g, pos) * g.unit), keep = (size_t) (seg_units(g, p) * g.unit);
        for (uint32_t r = 0; r < g.rows; ++r) {
            out.insert(out.end(), data.begin() + (long) off, data.begin() + (long) (off + keep));
            off += full;
        }
    }
    return out;
}

}  // namespace strata::qwen35::sess
