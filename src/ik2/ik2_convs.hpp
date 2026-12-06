#pragma once
// src/ik2/ik2_convs.hpp - the serve loop's parked conversations and their folder (bl12), lifted out of
// ik2_main.cu's serve block so a CPU-only test can run it (tests/ik2_convs_test.cpp).  Host-only: no CUDA,
// no engine headers.
//
// The shape today (bl12 before this): struct Conv held its payload - the snapshots and the rows of the
// visits without a window - in vectors of its own, and conv_write wrote it to conv-<hash>.ik2c on the
// serve thread.  Now the payload lives in a shared ConvPayload the write job can own without copying it,
// and conv_write is split into the pure write_conv_file (usable off-thread: it polls a cancel flag
// between blocks) and the serve-thread commit (cv.file, dirty = false).
//
// The folder file (kConvMagic, the head then the snapshots and the rows) is byte for byte what ik2_main.cu
// wrote before: the same fields in the same order, the same temporary name and rename.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ik2 {
namespace convs {

constexpr uint64_t kConvMagic = 0x31564e4f43324b49ull;   // "IK2CONV1"

// A snapshot of every short conv's history (plus sliding-layer KV windows in host RAM) at a position:
// what a request that agrees with the conversation up to there goes back to instead of the start.
struct Snap {
    int pos = -1;
    int slot = 0;              // (--parallel: the conversation's)
    std::vector<float> h;      // every visit's four conv histories, one after the other
    std::vector<float> last;   // the logits after its last token (a snapshot at a prompt's end: the same prompt again)
    std::vector<std::vector<uint8_t>> kv_k, kv_v;   // a windowed visit's last `window` rows
    std::vector<std::vector<uint8_t>> kv_ks, kv_vs; // (SAGUARO_IK2_KV=q4: their scales)
    std::vector<uint8_t> dr;   // (SAGUARO_IK2_DRAFT_SNAP_RINGS: the drafter's windowed context rings)
};

// What a kept conversation holds besides its head: the snapshots and the rows of the visits without a
// window.  One shared object per conversation (bl12 step 1): a write job owns it without copying it, and
// the conversation keeps using it in RAM until the write's result is drained.
struct ConvPayload {
    std::vector<Snap> snaps;                     // (one at hist.size(): where it was left)
    std::vector<std::vector<uint8_t>> fk, fv;    // a visit without a window: its rows [0, hist.size())
    size_t bytes() const {
        size_t b = 0;
        for (const auto& v : fk) b += 2 * v.size();
        for (const auto& sn : snaps) {
            b += sn.h.size() * 4 + sn.last.size() * 4;
            for (const auto& v : sn.kv_k) b += 2 * v.size();
        }
        return b;
    }
};

// A conversation set aside: its tokens and their picture hashes, its payload (null once it has gone to
// the folder - only the file's head is read then), where it stands in the folder, and whether a background
// write of it is in flight (bl12: 'writing' - no longer counted against the keep budget until its result
// is drained).
struct Conv {
    std::vector<int> hist;
    std::vector<uint64_t> sig;
    std::shared_ptr<ConvPayload> payload;
    uint64_t used = 0;
    bool dirty = true;                           // (not in the folder as it is)
    std::string file;                            // (its file there, if any)
    bool loaded = true;                          // (false: only the file's head is read - hist, sig, the snapshots' places)
    bool writing = false;                        // (bl12: a background write of it is queued or running)
    std::vector<std::pair<int, bool>> points;    // (a file's snapshots: position, with logits)
    size_t bytes() const { return payload ? payload->bytes() : 0; }
};

// The folder's settings and the engine's own (what a conversation is worth, what is kept, where).
struct ConvOpts {
    std::string dir;        // the folder (empty: conversations are not saved)
    std::string ident;      // what a saved conversation is good for: this file, this cache format, these shapes
    size_t snap_h = 0;      // a snapshot's h size (a full read checks it)
    size_t n_visits = 0;    // the visits without a window (a full read's rows count)
    size_t slot_min = 1024;   // (SAGUARO_IK2_SLOT_MIN: tokens a conversation has to be worth saving)
    double slot_gb = 64.0;   // (SAGUARO_IK2_SLOT_GB: the folder's size at most)
    double days = 7.0;       // (SAGUARO_IK2_SLOT_DAYS: older files are removed at start)
    int keep_n = 4;          // (SAGUARO_IK2_KEEP: conversations kept in host memory)
    double keep_gb = 8.0;    // (SAGUARO_IK2_KEEP_GB: their host memory at most)
    bool bg = true;          // (SAGUARO_IK2_SLOT_BG: the write goes on a writer's queue; 0: synchronous)
};

// The file's name: the tokens' FNV-1a, as before (ik2_main.cu's conv_write).
inline uint64_t conv_hash(const std::vector<int>& hist) {
    uint64_t hsh = 1469598103934665603ull;
    for (int x : hist) hsh = (hsh ^ (uint32_t) x) * 1099511628211ull;
    return hsh;
}

inline std::string conv_path(const std::string& dir, const std::vector<int>& hist) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "conv-%016llx.ik2c", (unsigned long long) conv_hash(hist));
    return (std::filesystem::path(dir) / nm).string();
}

// The pure write (bl12 step 1): (hist, sig, payload) to dir's conv-<hash>.ik2c under a temporary name
// first, then the rename; old_file - the conversation's previous file, if any - is removed after the
// rename (its shorter self).  Usable off-thread: it polls `cancel` between blocks and stops there - the
// temporary file is removed, nothing is renamed - when it is set (a cancelled write returns false and
// reports nothing, bg_writer.hpp).  False: the file is not complete.
inline bool write_conv_file(const ConvOpts& o, const std::vector<int>& hist, const std::vector<uint64_t>& sig,
                            const ConvPayload& pl, const std::string& old_file, const std::atomic<bool>& cancel) {
    namespace fs = std::filesystem;
    const std::string path = conv_path(o.dir, hist), tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = true;
    auto w = [&](const void* p, size_t n) { ok = ok && (n == 0 || std::fwrite(p, 1, n, f) == n); };
    auto w64 = [&](uint64_t v) { w(&v, 8); };
    const auto stopped = [&]() { return cancel.load(std::memory_order_relaxed); };
    w64(kConvMagic), w64(o.ident.size()), w(o.ident.data(), o.ident.size());
    w64(hist.size()), w(hist.data(), hist.size() * 4);
    w64(sig.size()), w(sig.data(), sig.size() * 8);
    w64(pl.snaps.size());
    for (const auto& sn : pl.snaps) w64((uint64_t) sn.pos), w64(sn.last.empty() ? 0 : 1);
    for (const auto& sn : pl.snaps) {
        w64(sn.h.size()), w(sn.h.data(), sn.h.size() * 4);
        w64(sn.last.size()), w(sn.last.data(), sn.last.size() * 4);
        w64(sn.kv_k.size());
        for (size_t l = 0; l < sn.kv_k.size(); ++l) {
            w64(sn.kv_k[l].size()), w(sn.kv_k[l].data(), sn.kv_k[l].size());
            w(sn.kv_v[l].data(), sn.kv_v[l].size());
        }
        if (stopped()) { ok = false; break; }
    }
    w64(pl.fk.size());
    for (size_t l = 0; ok && l < pl.fk.size(); ++l) {
        w64(pl.fk[l].size()), w(pl.fk[l].data(), pl.fk[l].size());
        w(pl.fv[l].data(), pl.fv[l].size());
        if (stopped()) { ok = false; break; }
    }
    if (ok) w64(kConvMagic);
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (!ok) {
        fs::remove(tmp, ec);
        return false;
    }
    fs::rename(tmp, path, ec);
    if (ec) return false;
    if (!old_file.empty() && old_file != path) fs::remove(old_file, ec);   // (its shorter self)
    return true;
}

// The read: the head alone (identity, tokens, pictures' hashes, the snapshots' places - what a request is
// matched against) or the whole of it (the snapshots and the rows land in a fresh payload).  False: the
// file would not read (another model's or format's, truncated) - the caller drops it.
inline bool read_conv(const ConvOpts& o, const std::string& path, Conv& cv, bool head) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = true;
    auto r = [&](void* p, size_t n) { ok = ok && (n == 0 || std::fread(p, 1, n, f) == n); };
    auto r64 = [&]() {
        uint64_t v = 0;
        r(&v, 8);
        return v;
    };
    const uint64_t lim = 1ull << 34;
    auto vec = [&](auto& v, uint64_t n) {
        if (n > lim) ok = false;
        if (ok) v.resize(n), r(v.data(), n * sizeof(v[0]));
    };
    if (r64() != kConvMagic) ok = false;
    std::string id;
    vec(id, r64());
    ok = ok && id == o.ident;
    if (ok) vec(cv.hist, r64());
    if (ok) vec(cv.sig, r64());
    const uint64_t ns = ok ? r64() : 0;
    ok = ok && ns <= 4096 && !cv.hist.empty();
    cv.points.clear();
    for (uint64_t i = 0; ok && i < ns; ++i) {
        const uint64_t pos = r64(), hl = r64();
        cv.points.push_back({(int) pos, hl != 0});
    }
    if (ok && !head) {
        cv.payload = std::make_shared<ConvPayload>();
        ConvPayload& pl = *cv.payload;
        pl.snaps.assign(ns, Snap{});
        for (uint64_t i = 0; ok && i < ns; ++i) {
            Snap& sn = pl.snaps[i];
            sn.pos = cv.points[i].first;
            vec(sn.h, r64());
            vec(sn.last, r64());
            const uint64_t nl = r64();
            ok = ok && nl <= 65536;
            if (ok) sn.kv_k.resize(nl), sn.kv_v.resize(nl);
            for (uint64_t l = 0; ok && l < nl; ++l) {
                const uint64_t n = r64();
                vec(sn.kv_k[l], n), vec(sn.kv_v[l], n);
            }
            ok = ok && sn.h.size() == o.snap_h;
        }
        const uint64_t nf = ok ? r64() : 0;
        ok = ok && nf == o.n_visits;
        if (ok) pl.fk.resize(o.n_visits), pl.fv.resize(o.n_visits);
        for (uint64_t l = 0; ok && l < o.n_visits; ++l) {
            const uint64_t n = r64();
            vec(pl.fk[l], n), vec(pl.fv[l], n);
        }
        ok = ok && r64() == kConvMagic;
    }
    std::fclose(f);
    cv.file = path, cv.dirty = false, cv.loaded = ok && !head;
    return ok;
}

}  // namespace convs
}  // namespace ik2