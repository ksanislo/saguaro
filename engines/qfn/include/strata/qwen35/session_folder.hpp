// src/qwen35 (include side): --session-dir for the q36 engine - the folder of saved conversations (one appending log a
// conversation, strata/qwen35/session_log.hpp), its index (each file's tokens, pictures and restore points, no payload)
// and the writer thread every save goes through.  Pure host code: src/qwen35/q36_session_test.cpp runs it on a CPU.
#pragma once

#include "strata/qwen35/session_cache.hpp"
#include "strata/qwen35/session_log.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#endif

namespace strata::qwen35::sess {

inline double folder_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// One machine-readable note for the server (serve/qfn_engine.py session_event_text): never a request's line.
inline void sess_note(const char* what, uint64_t tokens, uint64_t bytes, double ms, const char* why) {
    std::printf("INFO sess_event=%s sess_tokens=%llu sess_bytes=%llu sess_ms=%.0f sess_why=%s\n", what,
                (unsigned long long) tokens, (unsigned long long) bytes, ms, why);
    std::fflush(stdout);
}

/// --session-dir: one appending log a conversation (strata/qwen35/session_log.hpp), the folder's index (each file's
/// tokens, pictures and restore points; no payload) and the writer thread every save goes through - the serve loop
/// only captures the state (a turn: its new cells and the fixed blocks), the disk work is behind its back.  A file
/// this engine cannot read is left alone (another engine's or another layout's), a damaged one is deleted; the
/// least recently used go when the folder is over its cap (session_cache.hpp dir_cap: --session-dir-gib, or the disk's
/// free space, re-evaluated at each eviction) / --session-dir-files, any unused for --session-dir-days.
struct Folder {
    struct Entry {
        std::string name;
        Index ix;
        double used = 0;   // seconds since the epoch: written or read
    };
    struct Job {
        int kind = 0;   // kBase (a whole conversation, a new file) or kTurn (appended)
        std::string name, why;
        Snap snap;
        Record rec;
        std::vector<uint8_t> data;
        double capture_ms = 0;
    };
    std::string dir;
    Identity id;
    std::vector<Seg> segs;
    Limits lim;
    uint64_t max_bytes = 64ull << 30;   // the cap now (cap_locked)
    uint64_t fixed_bytes = 0;            // --session-dir-gib (0: the disk decides)
    uint64_t keep_bytes = kDirKeepFree;  // the disk kept free (--session-dir-no-reserve: 0)
    bool cap_from_disk = false;          // max_bytes from dir_cap (else as set)
    // the disk's free and total bytes (tests set their own); false: unknown
    std::function<bool(uint64_t&, uint64_t&)> disk_space;
    size_t max_files = 64;
    double max_age_s = 7 * 86400.0;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    std::string active;   // the file the writer is on
    bool quit = false;
    std::vector<Entry> ents;
    std::thread th;
    uint64_t queued = 0;   // payload bytes waiting

    static double now_s() {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }
    std::string path(const std::string& n) const { return dir + "/" + n; }
    bool disk_free(uint64_t& free, uint64_t& total) const {
        if (disk_space) return disk_space(free, total);
#if !defined(_WIN32)
        struct statvfs v {};
        if (::statvfs(dir.c_str(), &v) != 0) return false;
        free = (uint64_t) v.f_bavail * v.f_frsize;
        total = (uint64_t) v.f_blocks * v.f_frsize;
        return true;
#else
        (void) free;
        (void) total;
        return false;
#endif
    }
    /// The cap from the disk as it is now (dir_cap); said in the log when it moves by more than 1 GB.
    void cap_locked() {
        if (!cap_from_disk) return;
        uint64_t fb = 0, tb = 0, b = 0;
        for (const Entry& e : ents) b += e.ix.end;
        const bool have = disk_free(fb, tb);
        const DirCap c = dir_cap(fixed_bytes, have, fb, tb, b, keep_bytes);
        const uint64_t was = max_bytes;
        max_bytes = c.bytes;
        if (!cap_said || (was > c.bytes ? was - c.bytes : c.bytes - was) > 1000000000ull) {
            std::fprintf(stderr, "saguaro serve: session dir cap %s\n", c.why().c_str());
            cap_said = true;
        }
    }
    bool cap_said = false;
    static std::string new_name() {
        static std::mt19937_64 rng((uint64_t) std::random_device{}() ^ (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count());
        char b[48];
        std::snprintf(b, sizeof b, "q36-%016llx.q36log", (unsigned long long) rng());
        return b;
    }
    Entry* find(const std::string& n) {
        for (Entry& e : ents)
            if (e.name == n) return &e;
        return nullptr;
    }
    void json_locked() {
        uint64_t b = 0;
        for (const Entry& e : ents) b += e.ix.end;
        std::printf("INFO sess_json={\"files\":%zu,\"bytes\":%llu,\"max_bytes\":%llu}\n", ents.size(), (unsigned long long) b,
                    (unsigned long long) max_bytes);
        std::fflush(stdout);
    }
    /// Index the folder (headers only) and start the writer.
    void open() {
#if !defined(_WIN32)
        ::mkdir(dir.c_str(), 0755);
        DIR* d = opendir(dir.c_str());
        if (!d) {
            std::fprintf(stderr, "saguaro serve: session dir: cannot read %s: conversations are not saved\n", dir.c_str());
            dir.clear();
            return;
        }
        std::vector<std::string> names;
        while (const dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 7 && n.compare(n.size() - 7, 7, ".q36log") == 0) names.push_back(n);
            else if (n.size() > 11 && n.compare(n.size() - 11, 11, ".q36log.tmp") == 0) std::remove(path(n).c_str());
        }
        closedir(d);
        size_t skipped = 0, damaged = 0;
        const double t = now_s();
        for (const std::string& n : names) {
            Entry e;
            e.name = n;
            std::string err;
            bool foreign = false;
            struct stat st {};
            const double mt = ::stat(path(n).c_str(), &st) == 0 ? (double) st.st_mtime : t;
            if (t - mt > max_age_s) {
                std::remove(path(n).c_str());
                sess_note("deleted", 0, (uint64_t) st.st_size, 0, "age");
                continue;
            }
            if (!scan(path(n), id, segs, e.ix, err, lim, &foreign)) {
                if (foreign) {
                    ++skipped;   // (another engine build, model or layout: its own engine reads it)
                } else {
                    ++damaged;
                    std::fprintf(stderr, "saguaro serve: session dir: %s removed (%s)\n", n.c_str(), err.c_str());
                    std::remove(path(n).c_str());
                    sess_note("deleted", 0, (uint64_t) st.st_size, 0, "unreadable");
                }
                continue;
            }
            e.used = mt;
            ents.push_back(std::move(e));
        }
        uint64_t b = 0;
        for (const Entry& e : ents) b += e.ix.end;
        std::fprintf(stderr, "saguaro serve: session dir %s: %zu saved conversations (%.2f GiB)%s\n", dir.c_str(), ents.size(),
                     (double) b / (1 << 30), skipped ? " - files of another engine or setting left alone" : "");
        (void) damaged;
        sess_note("opened", 0, b, 0, "start");
        {
            std::lock_guard<std::mutex> lk(mu);
            cap_locked();
            json_locked();
        }
        th = std::thread([this] { loop(); });
#endif
    }
    /// The file that continues `ids` furthest (its end or one of its restore points), and where: "" when none.
    std::string best(const std::vector<int32_t>& ids, const std::vector<Img>& req, int64_t& at) {
        std::lock_guard<std::mutex> lk(mu);
        std::string bn;
        at = 0;
        for (const Entry& e : ents) {
            const int64_t p = best_place(e.ix.tokens, e.ix.imgs, e.ix.pos, e.ix.points, ids, req);
            if (p > at) { at = p; bn = e.name; }
        }
        return bn;
    }
    /// Whether `name` holds a conversation at `pos` as its last record (the serve loop's turns may append to it).
    bool has(const std::string& name, int64_t pos) {
        std::lock_guard<std::mutex> lk(mu);
        const Entry* e = find(name);
        return e && e->ix.pos == pos;
    }
    /// Wait until no write of `name` is queued or running (a read back sees every turn saved).
    void settle(const std::string& name) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] {
            if (active == name) return false;
            for (const Job& j : q)
                if (j.name == name) return false;
            return true;
        });
    }
    /// Read a conversation back (its payload hashes checked); a file that fails goes from the folder.
    bool fetch(const std::string& name, Snap& out) {
        settle(name);
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!read(path(name), id, segs, out, err, lim)) {
            std::fprintf(stderr, "saguaro serve: session dir: %s could not be read back (%s): removed\n", name.c_str(), err.c_str());
            std::lock_guard<std::mutex> lk(mu);
            ents.erase(std::remove_if(ents.begin(), ents.end(), [&](const Entry& e) { return e.name == name; }), ents.end());
            std::remove(path(name).c_str());
            sess_note("deleted", 0, 0, 0, "unreadable");
            json_locked();
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (Entry* e = find(name)) e->used = now_s();
        sess_note("read", out.tokens.size(), out.bytes(), folder_ms(t0), "request");
        return true;
    }
    /// A save, queued: the index takes the conversation as it will stand on disk (what a later prompt is matched to).
    void push(Job j) {
        std::unique_lock<std::mutex> lk(mu);
        // (a slow disk: the serve loop waits rather than hold more than 2 GiB of captures)
        cv.wait(lk, [&] { return queued < (2ull << 30) || q.empty(); });
        Entry* e = find(j.name);
        if (!e && j.kind == kBase) {
            ents.push_back(Entry{});
            e = &ents.back();
            e->name = j.name;
        }
        if (!e) {
            // (a turn of a file the folder let go meanwhile: the writer finds nothing to append to and says so)
        } else if (j.kind == kBase) {
            e->ix.tokens = j.snap.tokens;
            e->ix.imgs = j.snap.imgs;
            e->ix.pos = j.snap.pos;
            e->ix.points.clear();
            for (const Point& p : j.snap.points) e->ix.points.push_back(p.pos);
        } else {
            e->ix.tokens.resize((size_t) j.rec.base_pos);
            e->ix.tokens.insert(e->ix.tokens.end(), j.rec.tokens.begin(), j.rec.tokens.end());
            e->ix.imgs = j.rec.imgs;
            e->ix.pos = j.rec.pos;
            std::vector<int64_t> keep;
            for (int64_t p : e->ix.points)
                if (p <= j.rec.base_pos) keep.push_back(p);
            for (const Point& p : j.rec.points) {
                keep.erase(std::remove(keep.begin(), keep.end(), p.pos), keep.end());
                keep.push_back(p.pos);
            }
            std::sort(keep.begin(), keep.end());
            if (keep.size() > kMaxPoints) keep.erase(keep.begin(), keep.end() - (long) kMaxPoints);
            e->ix.points = keep;
        }
        if (e) e->used = now_s();
        queued += j.snap.data.size() + j.data.size();
        q.push_back(std::move(j));
        cv.notify_all();
    }
    void drop_locked(const std::string& name, const char* why, uint64_t bytes, uint64_t tokens) {
        ents.erase(std::remove_if(ents.begin(), ents.end(), [&](const Entry& e) { return e.name == name; }), ents.end());
        std::remove(path(name).c_str());
        sess_note("deleted", tokens, bytes, 0, why);
    }
    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (q.empty()) return;
                j = std::move(q.front());
                q.pop_front();
                active = j.name;
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            uint64_t bytes = 0, end = 0;
            bool ok = false;
            int64_t tokens = 0;
            if (j.kind == kBase) {
                tokens = j.snap.pos;
                ok = write_base(path(j.name), id, segs, j.snap, bytes, err);
                end = bytes;
            } else {
                tokens = j.rec.pos;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    const Entry* e = find(j.name);
                    end = e ? e->ix.end : 0;
                }
                const uint64_t e0 = end;
                ok = end > 0 && append_turn(path(j.name), id, segs, j.rec, end, err);
                bytes = end - e0;
                if (!ok && err.empty()) err = "the file is gone";
            }
            bool compacted = false;
            uint64_t state = 0;
            if (ok) {
                state = payload_bytes(segs, 0, tokens);
                // the log grew past twice what it holds: written again whole (read back, one base record)
                if (j.kind == kTurn && end > 2 * state + (64ull << 20)) {
                    Snap s;
                    uint64_t b2 = 0;
                    std::string e2;
                    if (read(path(j.name), id, segs, s, e2, lim) && write_base(path(j.name), id, segs, s, b2, e2)) {
                        end = b2;
                        compacted = true;
                    }
                }
            }
            const double ms = folder_ms(t0);
            std::unique_lock<std::mutex> lk(mu);
            active.clear();
            queued -= std::min<uint64_t>(queued, j.snap.data.size() + j.data.size());
            if (!ok) {
                std::fprintf(stderr, "saguaro serve: session dir: could not save %s (%s)\n", j.name.c_str(), err.c_str());
                sess_note("write_failed", (uint64_t) tokens, 0, ms, "io");
                drop_locked(j.name, "unreadable", 0, (uint64_t) tokens);
            } else {
                Entry* e = find(j.name);
                if (e) {
                    e->ix.end = end;
                    e->ix.state = state;
                    e->used = now_s();
                }
                if (j.kind == kBase || compacted)
                    sess_note("wrote", (uint64_t) tokens, end, ms + j.capture_ms, "background");
                else
                    sess_note("turn_saved", (uint64_t) tokens, bytes, ms + j.capture_ms, j.why.c_str());
                // the folder's bounds: the least recently used files first (never the one just written), any too old;
                // the cap from the disk as it is now (space freed meanwhile is used, space taken by others given back)
                cap_locked();
                const double t = now_s();
                for (size_t i = 0; i < ents.size();) {
                    if (ents[i].name != j.name && t - ents[i].used > max_age_s) {
                        const std::string n = ents[i].name;
                        drop_locked(n, "age", ents[i].ix.end, ents[i].ix.tokens.size());
                    } else {
                        ++i;
                    }
                }
                for (;;) {
                    uint64_t b = 0;
                    for (const Entry& x : ents) b += x.ix.end;
                    if (b <= max_bytes && ents.size() <= max_files) break;
                    int lru = -1;
                    for (size_t i = 0; i < ents.size(); ++i) {
                        if (ents[i].name == j.name) continue;
                        bool queued_here = false;
                        for (const Job& o : q) queued_here |= o.name == ents[i].name;
                        if (!queued_here && (lru < 0 || ents[i].used < ents[(size_t) lru].used)) lru = (int) i;
                    }
                    if (lru < 0) break;
                    const std::string n = ents[(size_t) lru].name;
                    drop_locked(n, "lru", ents[(size_t) lru].ix.end, ents[(size_t) lru].ix.tokens.size());
                }
            }
            json_locked();
            cv.notify_all();
        }
    }
    /// Every queued save written, up to `seconds` (the exit): true when all landed.
    bool flush(double seconds) {
        std::unique_lock<std::mutex> lk(mu);
        const bool all = cv.wait_for(lk, std::chrono::duration<double>(seconds), [&] { return q.empty() && active.empty(); });
        if (!all) std::fprintf(stderr, "saguaro serve: session dir: %zu saves still queued at the exit: skipped\n", q.size());
        return all;
    }
    void stop(double seconds) {
        const bool all = flush(seconds);
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            if (!all) q.clear();
            cv.notify_all();
        }
        if (th.joinable()) {
            if (all) th.join();
            else th.detach();
        }
    }
};

}  // namespace strata::qwen35::sess
