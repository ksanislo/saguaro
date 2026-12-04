// src/ik2/metal/ik2_metal_convs.hpp - saguaro-ik2-metal's conversations past the one the engine holds: a displaced one
// parks in RAM (its budget from the free memory at park time), every turn is saved to --session-dir by a writer thread,
// and a request finds the conversation that continues it furthest by its tokens (the server sends no key).
//
// A conversation (q4s::Snap, the Qwen4 Metal engine's file format and folder): its tokens up to its deepest restore
// point P, the rows below P that later positions never touch (the full visits' K / V, the drafter's full-context
// layer) as `state`, and its restore points (each the engine's point, then the drafter's) as `points`.
#pragma once

#include "../../metal/qwen4/q4_saves.hpp"
#include "ik2_metal_draft.hpp"
#include "ik2_metal_engine.hpp"

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#include <memory>
#include <string>
#include <vector>

namespace ik2 {
namespace metal {

// what the memory holds that a park can take: free, inactive and purgeable pages (macOS gives those back first)
inline uint64_t avail_bytes() {
#ifndef __APPLE__
    return (uint64_t) sysconf(_SC_AVPHYS_PAGES) * (uint64_t) sysconf(_SC_PAGESIZE);   // (the CPU tests elsewhere)
#else
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &n) != KERN_SUCCESS) return 0;
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);
    return ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count + vs.speculative_count) * page;
#endif
}

// the restore point the serve loop keeps beside the live state (ik2_metal_main.cpp)
struct LivePoint {
    Engine::Snap e;
    std::vector<uint8_t> d;
    bool resume = false;
    size_t bytes() const { return e.b.size() + d.size(); }
};

struct Convs {
    struct Opts {
        int64_t cache_mib = -1;          // -1 auto (the free memory at park time less floor_mib), 0 no parking
        int64_t floor_mib = 3072;        // (auto) kept free: the mapped model's pages and the system's
        int64_t min_tokens = 1024;       // shorter conversations are neither parked nor saved
        std::string dir;                 // --session-dir ("" none)
        int64_t dir_gib = 64;            // the folder's cap; half the free disk when that is less
        size_t dir_files = 64;
    };
    struct Parked {
        q4s::Snap snap;
        std::string file;
        uint64_t used = 0;
        uint64_t bytes() const { return snap.bytes(); }
    };

    Opts o;
    Engine* eng = nullptr;
    Drafter* dr = nullptr;
    std::vector<Parked> parked;
    uint64_t parked_bytes = 0, clock = 0;
    std::unique_ptr<q4s::Folder> folder;
    std::string live_file;        // the live conversation's file in the folder ("" a new one at its next save)
    int64_t live_saved_at = -1;   // (its deepest point when it was last queued: an unchanged one is not saved again)
    int64_t pending_at = -1;      // (the deepest rows a queued save streams from the live buffers; -1 none)

    bool open(Engine& e, Drafter* d, const std::string& ident, int ctx, std::string& err) {
        eng = &e, dr = d;
        if (o.dir.empty()) return true;
        folder = std::make_unique<q4s::Folder>();
        folder->dir = o.dir, folder->ident = ident, folder->ctx = (uint32_t) ctx;
        folder->max_files = o.dir_files, folder->max_bytes = (uint64_t) o.dir_gib << 30;
        folder->quiet = true;
        if (!folder->open(err)) { folder.reset(); return false; }
        std::fprintf(stderr, "ik2-metal: session dir %s: %zu saved conversations\n", o.dir.c_str(), folder->size());
        return true;
    }

    // the live conversation (tokens hist, points pts) as a Snap at its deepest point; false: nothing worth keeping
    bool capture(const std::vector<int>& hist, const std::vector<LivePoint>& pts, q4s::Snap& sn, bool rows = true) {
        if (pts.empty() || pts.back().e.pos < o.min_tokens) return false;
        const int P = pts.back().e.pos;
        eng->sync();
        sn.tokens.assign(hist.begin(), hist.begin() + P);
        sn.state.clear();
        if (rows) gather([&](auto&& f) { eng->rows_walk(P, f); }, sn.state);
        if (rows && dr) gather([&](auto&& f) { dr->rows_walk(P, f); }, sn.state, sn.state.size());
        sn.points.clear();
        for (const LivePoint& q : pts) {
            q4s::Point x;
            x.pos = q.e.pos;
            x.rs.reserve(q.bytes());
            x.rs = q.e.b;
            x.rs.insert(x.rs.end(), q.d.begin(), q.d.end());
            sn.points.push_back(std::move(x));
        }
        return true;
    }

    // every piece of a conversation's rows below P: the engine's, then the drafter's
    template <class F> void rows(int P, F&& f) {
        eng->rows_walk(P, f);
        if (dr) dr->rows_walk(P, f);
    }
    uint64_t rows_bytes(int P) { uint64_t n = 0; rows(P, [&](uint8_t*, size_t b) { n += b; }); return n; }

    // a Snap into the engine at its point `at` (its rows already in place where in_place): hist and pts as they were
    // there; false (the state unknown): reset it
    bool load(const q4s::Snap& sn, int64_t at, std::vector<int>& hist, std::vector<LivePoint>& pts, bool in_place = false) {
        const int P = (int) sn.tokens.size();
        bool ok = in_place || scatter([&](auto&& f) { rows(P, f); }, sn.state.data(), sn.state.size());
        pts.clear();
        for (const q4s::Point& x : sn.points) {
            if (!ok || x.pos > at) break;
            LivePoint q;
            const size_t n = eng->snap_bytes((int) x.pos);
            if (x.rs.size() < n) { ok = false; break; }
            q.e.pos = (int) x.pos;
            q.e.b.assign(x.rs.begin(), x.rs.begin() + (long) n);
            q.d.assign(x.rs.begin() + (long) n, x.rs.end());
            pts.push_back(std::move(q));
        }
        ok = ok && !pts.empty() && pts.back().e.pos == at;
        if (ok) {
            eng->snap_load(pts.back().e);
            if (dr) {
                size_t dn = 0;
                dr->snap_walk((int) at, [&](uint8_t*, size_t b) { dn += b; });
                ok = dn == pts.back().d.size();
                if (ok) dr->snap_load(pts.back().d, (int) at);
            }
        }
        if (!ok) {
            eng->reset();
            hist.clear(), pts.clear();
            return false;
        }
        hist.assign(sn.tokens.begin(), sn.tokens.begin() + at);
        return true;
    }

    static int64_t place(const q4s::Snap& sn, const std::vector<int>& ids) {
        return q4s::place_in(sn.tokens, q4s::point_pos(sn.points), {}, -1, ids, {});
    }

    // the furthest place a parked (where >= 0: its index) or saved conversation (name) continues ids from; 0 none
    int64_t best(const std::vector<int>& ids, int& where, std::string& name) {
        int64_t at = 0;
        where = -1, name.clear();
        for (size_t i = 0; i < parked.size(); ++i) {
            const int64_t p = place(parked[i].snap, ids);
            if (p > at) at = p, where = (int) i;
        }
        if (folder) {
            int64_t fa = 0;
            const std::string n = folder->best(ids, {}, fa);
            if (fa > at) at = fa, where = -1, name = n;
        }
        return at;
    }

    // the live conversation into RAM (it is about to be replaced); the least recently used go for the room
    void park(const std::vector<int>& hist, const std::vector<LivePoint>& pts) {
        if (o.cache_mib == 0) return;
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t need = 0;
        if (pts.empty() || pts.back().e.pos < o.min_tokens) return;
        {
            const int P = pts.back().e.pos;
            eng->rows_walk(P, [&](uint8_t*, size_t b) { need += b; });
            if (dr) dr->rows_walk(P, [&](uint8_t*, size_t b) { need += b; });
            for (const LivePoint& q : pts) need += q.bytes();
        }
        const uint64_t floor = (uint64_t) o.floor_mib << 20, avail = avail_bytes();
        auto room = [&](uint64_t freed) -> bool {
            if (o.cache_mib > 0) return parked_bytes - freed + need <= ((uint64_t) o.cache_mib << 20);
            return need + floor <= avail + freed;   // (what an eviction gives back counts once it is freed)
        };
        if (!room(parked_bytes)) {   // (not even with every parked one gone: none is dropped for it)
            std::fprintf(stderr, "ik2-metal: conversation cache: no room to park %d tokens (%.0f MB; %.0f MB free, %.0f "
                         "MB kept free)\n", pts.back().e.pos, need / 1e6, avail / 1e6, floor / 1e6);
            return;
        }
        uint64_t freed = 0;
        while (!room(freed) && !parked.empty()) {
            size_t old = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[old].used) old = i;
            freed += parked[old].bytes();
            std::fprintf(stderr, "ik2-metal: conversation cache: dropped a %zu-token conversation (the room)\n",
                         parked[old].snap.tokens.size());
            parked.erase(parked.begin() + (long) old);
        }
        parked_bytes -= std::min(parked_bytes, freed);
        Parked p;
        try {
            if (!capture(hist, pts, p.snap)) return;
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "ik2-metal: conversation cache: no memory for the copy; not parked\n");
            return;
        }
        p.file = live_file, p.used = ++clock;
        parked_bytes += p.bytes();
        std::fprintf(stderr, "ik2-metal: conversation cache: parked %zu tokens (%.0f MB) in %.0f ms; %zu parked, %.0f MB\n",
                     p.snap.tokens.size(), p.bytes() / 1e6, q4s::ms_since(t0), parked.size() + 1, parked_bytes / 1e6);
        parked.push_back(std::move(p));
    }

    // the conversation at `where` / `name` into the engine at `at`; false: it did not load (the engine reset)
    bool take(int where, const std::string& name, int64_t at, std::vector<int>& hist, std::vector<LivePoint>& pts,
              int ctx, const char*& from) {
        const auto t0 = std::chrono::steady_clock::now();
        settle_below(0);   // (the live buffers are about to change: a save streaming from them ends first)
        eng->sync();
        q4s::Snap sn;
        std::string file;
        bool in_place = false;
        if (where >= 0) {
            Parked p = std::move(parked[(size_t) where]);
            parked.erase(parked.begin() + where);
            parked_bytes -= std::min(parked_bytes, p.bytes());
            sn = std::move(p.snap), file = p.file, from = "parked in RAM";
        } else {
            std::string err;
            bool touched = false;   // (the rows read straight into the buffers: no copy of GBs in RAM)
            auto get = [&](std::FILE* f, uint64_t n, size_t ntok) {
                if (n != rows_bytes((int) ntok)) return false;
                touched = true;
                bool ok = true;
                rows((int) ntok, [&](uint8_t* a, size_t b) { ok = ok && std::fread(a, 1, b, f) == b; });
                return ok;
            };
            if (!folder->fetch(name, ctx, sn, err, get)) {
                std::fprintf(stderr, "ik2-metal: session dir: %s: %s\n", name.c_str(), err.c_str());
                if (touched) eng->reset(), hist.clear(), pts.clear();
                return false;
            }
            in_place = sn.state.empty();
            file = name, from = "saved on disk";
        }
        const double read_ms = q4s::ms_since(t0);
        if (!load(sn, at, hist, pts, in_place)) {
            std::fprintf(stderr, "ik2-metal: a conversation %s did not load; read again\n", from);
            live_file.clear(), live_saved_at = -1;
            return false;
        }
        live_file = file, live_saved_at = (int64_t) sn.tokens.size();
        std::fprintf(stderr, "ik2-metal: restored %lld tokens %s in %.0f ms (%.0f ms of it the read)\n", (long long) at,
                     from, q4s::ms_since(t0), read_ms);
        return true;
    }

    // a new conversation (read from the start, or another taken): the next save makes its own file
    void new_live() { live_file.clear(), live_saved_at = -1; }

    // --session-dir: the live conversation after a turn, queued for the writer (its cap from the free disk now)
    void save_turn(const std::vector<int>& hist, const std::vector<LivePoint>& pts) {
        // (a resume's point is not saved: the next turn goes back before it, to the point the last save holds)
        if (!folder || pts.empty() || pts.back().resume || pts.back().e.pos == live_saved_at) return;
        const auto t0 = std::chrono::steady_clock::now();
        q4s::Folder::Job j;   // (tokens and points copied; the rows streamed from the live buffers by the writer)
        try {
            if (!capture(hist, pts, j.snap, false)) return;
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "ik2-metal: session dir: no memory to copy the conversation; not saved\n");
            return;
        }
        const int P = pts.back().e.pos;
        j.state_n = rows_bytes(P);
        j.put_state = [this, P](std::FILE* f) {
            bool ok = true;
            rows(P, [&](uint8_t* a, size_t b) { ok = ok && std::fwrite(a, 1, b, f) == b; });
            return ok;
        };
        pending_at = std::max<int64_t>(pending_at, P);
        std::error_code ec;
        const auto sp = std::filesystem::space(o.dir, ec);
        {
            std::lock_guard<std::mutex> lk(folder->mu);
            uint64_t held = 0;
            for (const auto& e : folder->idx) held += e.bytes;
            const uint64_t cap = (uint64_t) o.dir_gib << 30;
            folder->max_bytes = ec ? cap : std::min<uint64_t>(cap, held + sp.available / 2);
        }
        if (live_file.empty()) live_file = q4s::Folder::new_name();
        live_saved_at = pts.back().e.pos;
        j.name = live_file, j.why = "turn", j.capture_ms = q4s::ms_since(t0);
        std::fprintf(stderr, "ik2-metal: session dir: turn of %zu tokens queued (%.0f MB, %.0f MB of it copied in %.0f "
                     "ms)\n", j.snap.tokens.size(), (j.snap.bytes() + j.state_n) / 1e6, j.snap.bytes() / 1e6,
                     j.capture_ms);
        folder->push(std::move(j));
    }

    // the live rows below x are about to change: a save still streaming them is written first
    void settle_below(int64_t x) {
        if (!folder || pending_at < 0 || x >= pending_at) return;
        const auto t0 = std::chrono::steady_clock::now();
        folder->settle();
        pending_at = -1;
        const double ms = q4s::ms_since(t0);
        if (ms > 50) std::fprintf(stderr, "ik2-metal: session dir: waited %.0f ms for a save to be written\n", ms);
    }

    void stop(double s) { if (folder) folder->stop(s); }
};

}  // namespace metal
}  // namespace ik2
