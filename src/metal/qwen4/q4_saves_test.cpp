// q4_saves_test: saguaro-qwen4-metal's saved conversations on a CPU (no model): the file round trip, the refusals (another
// model, a torn file, too long for the context), the restore-point rules, and the --session-dir folder (index, queued
// saves, a restart's index, LRU bounds), and the picture layout (version 2 files, the matching rule).  Exit 0 when every
// check passes.
#include "q4_saves.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}

q4s::Snap snap_of(int n, int seed) {
    q4s::Snap s;
    for (int i = 0; i < n; ++i) s.tokens.push_back(1000 + i);
    s.state.resize(4096 + (size_t) n);
    for (size_t i = 0; i < s.state.size(); ++i) s.state[i] = (uint8_t) (i * 7 + (size_t) seed);
    q4s::Point p;
    p.pos = n / 2;
    p.rs.assign(333, (uint8_t) seed);
    s.points.push_back(p);
    return s;
}

/// A conversation with two pictures (cells 10..21 a 4x3 grid, 40..45 a 2x3 one), its points at 30 and 60.
q4s::Snap pic_snap(int n, int seed) {
    q4s::Snap s = snap_of(n, seed);
    q4s::Pic a, b;
    a.start = 10; a.n = 12; a.nx = 4; a.ny = 3; a.key = 0xabc;
    b.start = 40; b.n = 6; b.nx = 2; b.ny = 3; b.key = 0xdef;
    for (const q4s::Pic& p : {a, b})
        for (int64_t i = 0; i < p.n; ++i) s.tokens[(size_t) (p.start + i)] = 248056;
    s.pics = {a, b};
    s.points.clear();
    for (int64_t x : {30, 60}) {
        q4s::Point p;
        p.pos = x;
        p.rs.assign(77, (uint8_t) x);
        s.points.push_back(p);
    }
    return s;
}

std::vector<char> slurp(const std::string& f) {
    std::vector<char> b;
    if (std::FILE* in = std::fopen(f.c_str(), "rb")) {
        char t[4096];
        for (size_t k; (k = std::fread(t, 1, sizeof t, in)) > 0;) b.insert(b.end(), t, t + k);
        std::fclose(in);
    }
    return b;
}
void spit(const std::string& f, const std::vector<char>& b) {
    std::FILE* out = std::fopen(f.c_str(), "wb");
    std::fwrite(b.data(), 1, b.size(), out);
    std::fclose(out);
}
template<class T> void app(std::vector<char>& b, T v) { b.insert(b.end(), (const char*) &v, (const char*) &v + sizeof v); }

}  // namespace

int main() {
    char tmpl[] = "/tmp/q4saves-XXXXXX";
    const std::string dir = mkdtemp(tmpl);
    const std::string id = "model=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf size=123 head=00ff kv=q8_0 vocab=248320 state=4";

    // ---- the file
    {
        const q4s::Snap s = snap_of(100, 3);
        uint64_t bytes = 0;
        std::string err;
        const std::string f = dir + "/a.q4mconv";
        check(q4s::write_file(f, id, 32768, s, bytes, err) && bytes > s.state.size(), "write a conversation");
        q4s::Snap r;
        check(q4s::read_file(f, id, 32768, r, err), "read it back");
        check(r.tokens == s.tokens && r.state == s.state && r.points.size() == 1 && r.points[0].pos == 50 &&
                  r.points[0].rs == s.points[0].rs, "the round trip is exact (tokens, state, points)");
        q4s::Head h;
        check(q4s::read_index(f, h, err) && h.tokens == s.tokens && h.points == std::vector<int64_t>{50} && h.ctx == 32768,
              "the index reads the head alone");
        const std::string other = "model=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf size=123 head=00ff kv=f16 vocab=248320 state=4";
        check(!q4s::read_file(f, other, 32768, r, err) && err.find("kv=q8_0") != std::string::npos &&
                  err.find("kv=f16") != std::string::npos, "another K/V type is refused, the reason names it");
        check(!q4s::read_file(f, id, 64, r, err) && err.find("context") != std::string::npos, "too long for the context: refused");
        // a torn write: the file cut short
        std::FILE* in = std::fopen(f.c_str(), "rb");
        std::vector<char> all((size_t) bytes);
        std::fread(all.data(), 1, all.size(), in);
        std::fclose(in);
        const std::string g = dir + "/torn.q4mconv";
        std::FILE* out = std::fopen(g.c_str(), "wb");
        std::fwrite(all.data(), 1, all.size() - 100, out);
        std::fclose(out);
        check(!q4s::read_file(g, id, 32768, r, err) && !q4s::read_index(g, h, err), "a torn file is refused");
        out = std::fopen(g.c_str(), "wb");
        std::fwrite("hello", 1, 5, out);
        std::fclose(out);
        check(!q4s::read_file(g, id, 32768, r, err) && err.find("not a") != std::string::npos, "another file: refused");
        std::remove(g.c_str());
        std::remove(f.c_str());
    }

    // ---- places and points
    {
        const std::vector<int32_t> held{1, 2, 3, 4, 5, 6};
        check(q4s::best_place(held, 6, {}, {1, 2, 3, 4, 5, 6, 7}) == 6, "the end continues a longer prompt");
        check(q4s::best_place(held, 6, {}, {1, 2, 3, 4, 5, 6}) == 0, "the same tokens leave nothing to read: not a place");
        check(q4s::best_place(held, 6, {2, 4}, {1, 2, 3, 4, 9, 9}) == 4, "a diverging prompt goes on from the highest point");
        check(q4s::best_place(held, 6, {2, 4}, {1, 2, 9}) == 2, "... or a lower one");
        check(q4s::best_place(held, 6, {2, 4}, {9}) == 0, "nothing shared: none");
        const int32_t IM = 248045;
        const std::vector<int32_t> p{IM, 1, 2, IM, 3, 4, IM, 5};
        check(q4s::turn_cut(p, 0, IM) == 6, "the turn point: the prompt's last turn token");
        check(q4s::turn_cut(p, 6, IM) == -1, "none past the place the read starts");
        std::vector<q4s::Point> pts;
        for (int64_t x : {10, 30, 20, 50, 40, 30}) {
            q4s::Point a;
            a.pos = x;
            q4s::add_point(pts, std::move(a));
        }
        check(q4s::point_pos(pts) == std::vector<int64_t>({20, 30, 40, 50}), "points: ascending, the highest four, no twins");
        check(q4s::identity_diff(id, id).empty(), "the same identity");
    }

    // ---- pictures: the version 2 layout, the files before it, the matching rule
    {
        std::string err;
        const std::string f1 = dir + "/text.q4mconv", f2 = dir + "/pics.q4mconv";
        // an older build's file, written by hand in version 1's layout: still read, no pictures
        const q4s::Snap t = snap_of(100, 5);
        std::vector<char> old;
        old.insert(old.end(), q4s::kMagic, q4s::kMagic + 8);
        app(old, (uint32_t) 1);
        app(old, (uint32_t) id.size());
        old.insert(old.end(), id.begin(), id.end());
        app(old, (uint32_t) 32768);
        app(old, (uint64_t) t.tokens.size());
        for (int32_t x : t.tokens) app(old, x);
        app(old, (uint32_t) 1);
        app(old, (int64_t) t.points[0].pos);
        app(old, (uint64_t) t.points[0].rs.size());
        old.insert(old.end(), t.points[0].rs.begin(), t.points[0].rs.end());
        app(old, (uint64_t) t.state.size());
        old.insert(old.end(), t.state.begin(), t.state.end());
        old.insert(old.end(), q4s::kTrail, q4s::kTrail + 8);
        spit(f1, old);
        q4s::Snap r;
        check(q4s::read_file(f1, id, 32768, r, err) && r.tokens == t.tokens && r.state == t.state && r.pics.empty(),
              "an older build's file (version 1) reads, with no pictures");
        uint64_t bytes = 0;
        check(q4s::write_file(f1, id, 32768, t, bytes, err) && slurp(f1) == old, "a text-only save is version 1, byte for byte");
        const q4s::Snap s = pic_snap(100, 6);
        check(q4s::write_file(f2, id, 32768, s, bytes, err), "write a conversation with pictures");
        const std::vector<char> b2 = slurp(f2);
        uint32_t ver = 0;
        std::memcpy(&ver, b2.data() + 8, 4);
        check(ver == 2 && bytes == old.size() + 4 + 2 * 32 - (16 + 333) + 2 * (16 + 77), "... as version 2 (32 bytes a picture)");
        check(q4s::read_file(f2, id, 32768, r, err) && r.pics == s.pics && r.tokens == s.tokens && r.state == s.state &&
                  r.points.size() == 2 && r.points[1].rs == s.points[1].rs, "the picture layout round trips");
        q4s::Head h;
        check(q4s::read_index(f2, h, err) && h.pics == s.pics, "the index reads the pictures with the head");
        std::vector<char> bad = b2;
        const size_t at_pics = 8 + 4 + 4 + id.size() + 4 + 8 + 400 + 4;   // the first picture
        int32_t nx = 5;
        std::memcpy(bad.data() + at_pics + 16, &nx, 4);   // 5 x 3 is not its 12 cells
        spit(f2 + ".bad", bad);
        check(!q4s::read_file(f2 + ".bad", id, 32768, r, err) && err.find("pictures") != std::string::npos,
              "a picture whose grid is not its cells: refused");
        bad = b2;
        ver = 3;
        std::memcpy(bad.data() + 8, &ver, 4);
        spit(f2 + ".bad", bad);
        check(!q4s::read_file(f2 + ".bad", id, 32768, r, err) && err.find("version 3") != std::string::npos,
              "a later version: refused, the reason names it");
        std::remove((f2 + ".bad").c_str());

        // the matching rule (live, parked, saved): the same pictures at the same cells, else the last point before the first
        // that differs
        std::vector<int32_t> ask = s.tokens;
        ask.push_back(9);
        const std::vector<int64_t> pp{30, 60};
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, s.pics) == 100, "the same pictures: the whole conversation");
        std::vector<q4s::Pic> w = s.pics;
        w[1].key = 0x123;
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, w) == 30, "the second picture differs: the point before it");
        w = s.pics;
        w[0].key = 0x123;
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, w) == 0, "the first differs: nothing before it to reuse");
        w = s.pics;
        w[1].nx = 3; w[1].ny = 2;
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, w) == 30, "the same key, another grid: differs");
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, {}) == 0, "a request without the pictures: none");
        w = s.pics;
        q4s::Pic x;
        x.start = 98; x.n = 4; x.nx = 2; x.ny = 2; x.key = 1;
        w.push_back(x);
        check(q4s::place_in(s.tokens, pp, s.pics, -1, ask, w) == 60, "a request picture across the end: the point below");
        check(q4s::place_in(s.tokens, pp, {}, -1, ask, s.pics) == 0, "held as text, asked as pictures: none");
        check(q4s::place_in(s.tokens, pp, s.pics, 100, s.tokens, s.pics) == 100, "a cut answer continues exactly");

        // the folder indexes the pictures and matches by them, before and after a restart
        const std::string fd = dir + "/picdir";
        const std::string n = q4s::Folder::new_name();
        {
            q4s::Folder F;
            F.dir = fd;
            F.ident = id;
            F.quiet = true;
            check(F.open(err), "a folder for pictures opens");
            F.push({n, "main", pic_snap(100, 6), 0});
            int64_t a = 0;
            check(F.best(ask, s.pics, a) == n && a == 100, "a queued picture save is found with its pictures");
            F.stop(10);
        }
        {
            q4s::Folder F;
            F.dir = fd;
            F.ident = id;
            F.quiet = true;
            check(F.open(err) && F.size() == 1, "a restart indexes the picture file");
            int64_t a = 0;
            check(F.best(ask, s.pics, a) == n && a == 100, "the same pictures: the whole saved conversation");
            w = s.pics;
            w[1].key = 0x55;
            check(F.best(ask, w, a) == n && a == 30, "another second picture: its point before it");
            q4s::Snap got;
            check(F.fetch(n, 32768, got, err) && got.pics == s.pics, "the file reads back with its pictures");
            F.stop(1);
        }
        std::remove(f1.c_str());
        std::remove(f2.c_str());
    }

    // ---- the picture tower in the identity (F4): a conversation that HOLDS pictures is bound to the tower (the
    // mmproj file's name + size), so after a swap those conversations are read again instead of continued on the old
    // tower's picture state; a text-only conversation carries no tower and stays reusable across the swap; an old
    // picture file (no tower field) reads as before.
    {
        std::string err;
        uint64_t bytes = 0;
        const q4s::Snap pic = pic_snap(100, 6);
        const q4s::Snap text = snap_of(100, 5);
        const std::string tower_file = dir + "/mmproj-F16.gguf";
        {
            std::FILE* out = std::fopen(tower_file.c_str(), "wb");
            std::fwrite("GGUF", 1, 4, out);
            std::fclose(out);
        }
        const std::string T1 = q4s::vision_identity(tower_file);
        check(T1 == "mmproj=mmproj-F16.gguf mmproj_size=4", "vision_identity: the tower file's name + size");
        check(q4s::vision_identity("").empty() && q4s::vision_identity(dir + "/nope.gguf").empty(),
              "vision_identity: no path or a missing file: none");
        const std::string T2 = "mmproj=mmproj-BF16.gguf mmproj_size=907542944";   // another tower

        // a picture conversation saved with tower T1
        const std::string pf = dir + "/tower-pic.q4mconv";
        check(q4s::write_file(pf, id, 32768, pic, bytes, err, T1), "a picture conversation writes with its tower");
        q4s::Snap r;
        check(q4s::read_file(pf, id, 32768, r, err, T1) && r.pics == pic.pics, "the same tower reuses it");
        check(!q4s::read_file(pf, id, 32768, r, err, T2) && err.find("picture tower") != std::string::npos,
              "another tower does not reuse it: its pictures are read again");
        q4s::Head h;
        check(q4s::read_index(pf, h, err) && h.ident.find("mmproj=") != std::string::npos,
              "the picture file's identity carries the tower");

        // a text-only conversation: no tower field, reusable across any tower (and none)
        const std::string tf = dir + "/tower-text.q4mconv";
        check(q4s::write_file(tf, id, 32768, text, bytes, err, T1), "a text-only save (the tower is not written for it)");
        q4s::Head ht;
        check(q4s::read_index(tf, ht, err) && ht.ident == id, "a text-only file's identity carries no tower");
        check(q4s::read_file(tf, id, 32768, r, err, T1) && q4s::read_file(tf, id, 32768, r, err, T2) &&
                  q4s::read_file(tf, id, 32768, r, err), "a text-only conversation is reusable across a tower swap");

        // an old picture file (written before the tower joined the identity: no tower field) reads as before
        const std::string of = dir + "/tower-old.q4mconv";
        check(q4s::write_file(of, id, 32768, pic, bytes, err), "an old-style picture file writes (no tower given)");
        q4s::Head ho;
        check(q4s::read_index(of, ho, err) && ho.ident == id, "the old picture file carries no tower field");
        check(q4s::read_file(of, id, 32768, r, err, T1) && r.pics == pic.pics,
              "an old picture file (no tower field) reads as before, under any tower");

        // the folder leaves a picture file saved with a tower alone when this engine has none - not indexed, not
        // removed, and said once (the line is not gated on the engine's own tower, as q36's is: F4 review nit 5) -
        // and indexes it when the engine's tower is the file's.
        const std::string tdir = dir + "/towerrdir";
        {
            q4s::Folder F0;
            F0.dir = tdir;
            F0.ident = id;
            F0.quiet = true;
            check(F0.open(err), "the tower folder opens (Folder::open makes it)");
            F0.stop(1);
            const std::string p1 = tdir + "/fp.q4mconv";
            check(q4s::write_file(p1, id, 32768, pic, bytes, err, T1), "a picture file saved with tower T1");
            q4s::Folder F1;
            F1.dir = tdir;
            F1.ident = id;
            F1.quiet = true;
            check(F1.open(err) && F1.size() == 0,
                  "an engine started without a tower does not index a picture file saved with one");
            q4s::Head h1;
            check(q4s::read_index(p1, h1, err), "... and leaves the file alone");
            F1.stop(1);
            q4s::Folder F2;
            F2.dir = tdir;
            F2.ident = id;
            F2.tower = T1;
            F2.quiet = true;
            check(F2.open(err) && F2.size() == 1, "the same tower indexes it");
            F2.stop(1);
        }
        std::remove(pf.c_str());
        std::remove(tf.c_str());
        std::remove(of.c_str());
        std::remove(tower_file.c_str());
    }

    // ---- the folder
    {
        const std::string fd = dir + "/sessions";
        std::string err;
        {
            q4s::Folder F;
            F.dir = fd;
            F.ident = id;
            F.quiet = true;
            F.max_files = 2;
            check(F.open(err) && F.size() == 0, "an empty folder opens");
            const std::string a = q4s::Folder::new_name(), b = q4s::Folder::new_name(), c = q4s::Folder::new_name();
            F.push({a, "main", snap_of(40, 1), 0});
            int64_t at = 0;
            std::vector<int32_t> ask = snap_of(40, 1).tokens;
            ask.push_back(7);
            check(F.best(ask, {}, at) == a && at == 40, "a queued save is found at once");
            q4s::Snap got;
            check(F.fetch(a, 32768, got, err) && got.tokens.size() == 40, "... and read whole");
            F.push({b, "main", snap_of(60, 2), 0});
            F.stop(10);
        }
        {
            q4s::Folder F;
            F.dir = fd;
            F.ident = id;
            F.quiet = true;
            F.max_files = 2;
            check(F.open(err) && F.size() == 2, "a restart indexes the files written");
            std::vector<int32_t> ask = snap_of(60, 2).tokens;
            ask.resize(35);
            ask.push_back(-5);
            int64_t at = 0;
            const std::string n = F.best(ask, {}, at);
            check(!n.empty() && at == 30, "a diverging prompt finds a saved point");
            q4s::Snap got;
            check(F.fetch(n, 32768, got, err) && got.state == snap_of(60, 2).state, "the file reads back exact");
            F.push({q4s::Folder::new_name(), "main", snap_of(80, 3), 0});
            F.stop(10);
            check(F.size() == 2, "past max_files the least recently used file goes");
        }
        {
            q4s::Folder F;
            F.dir = fd;
            F.ident = "model=other size=1 head=0";
            F.quiet = true;
            check(F.open(err) && F.size() == 0, "another model's files are left out of the index");
            F.stop(1);
        }
    }
    std::string rm = "rm -rf '" + dir + "'";
    std::system(rm.c_str());
    std::printf("q4_saves_test: %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
