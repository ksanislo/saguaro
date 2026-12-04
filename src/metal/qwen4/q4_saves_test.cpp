// q4_saves_test: saguaro-qwen4-metal's saved conversations on a CPU (no model): the file round trip, the refusals (another
// model, a torn file, too long for the context), the restore-point rules, and the --session-dir folder (index, queued
// saves, a restart's index, LRU bounds).  Exit 0 when every check passes.
#include "q4_saves.hpp"

#include <cstdio>
#include <cstdlib>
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
            check(F.best(ask, at) == a && at == 40, "a queued save is found at once");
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
            const std::string n = F.best(ask, at);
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
