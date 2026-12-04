// tests/ik2_metal_convs_test.cpp - saguaro-ik2-metal's kept conversations on the CPU ops (no GPU): a conversation
// parked in RAM while another runs, then taken back, and one saved to a session folder and read back by a second
// engine (a restart) - each going on to the same logits, bit for bit, as the whole prompt read from scratch.
#include "../src/ik2/metal/ik2_metal_convs.hpp"
#include "ik2_synth_model.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

using namespace ik2::metal;

struct Rig {
    ik2::gguf::File f;
    Ik2Config c;
    CpuOps ops;
    Engine eng;
    std::vector<int> hist;
    std::vector<LivePoint> pts;
    bool load(const std::string& path) {
        std::string err;
        return f.open(path, err) && parse_config(f, c, err) && eng.load(f, c, 40, ops, err);
    }
    void read(const std::vector<int>& ids, size_t from) {   // ids[from..] read, a point at its end
        eng.prompt(ids.data() + from, (int) (ids.size() - from));
        hist.assign(ids.begin(), ids.end());
        pts.emplace_back();
        eng.snap_save(pts.back().e);
    }
    std::vector<float> logits() { return std::vector<float>(eng.head_logits(), eng.head_logits() + eng.n_rows()); }
};

std::vector<float> scratch(const std::string& path, const std::vector<int>& ids) {
    Rig r;
    if (!r.load(path)) return {};
    r.eng.prompt(ids.data(), (int) ids.size());
    return r.logits();
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string path = (fs::temp_directory_path() / "ik2_metal_convs_synth.gguf").string();
    const std::string dir = (fs::temp_directory_path() / "ik2_metal_convs_sessions").string();
    fs::remove_all(dir);
    std::string err;
    ik2_synth::write_model(path, err);
    if (!err.empty()) { std::printf("FAIL synth: %s\n", err.c_str()); return 1; }
    std::vector<int> a(20), b(18), q = {3, 9, 27, 17, 5};
    for (int i = 0; i < 20; ++i) a[(size_t) i] = (i * 7 + 1) % 64;
    for (int i = 0; i < 18; ++i) b[(size_t) i] = (i * 5 + 2) % 64;
    std::vector<int> aq = a;
    aq.insert(aq.end(), q.begin(), q.end());
    const std::vector<float> want = scratch(path, aq);

    {   // parked in RAM: A read, B displaces it (A parked), A's next turn takes it back
        Rig r;
        expect(r.load(path), "load");
        Convs cv;
        cv.o.min_tokens = 1, cv.o.cache_mib = 64;
        expect(cv.open(r.eng, nullptr, "test", 40, err), "open (no folder)");
        r.read(a, 0);
        cv.park(r.hist, r.pts);
        expect(cv.parked.size() == 1 && cv.parked[0].snap.tokens.size() == 20, "A parked at its point");
        r.eng.reset(), r.pts.clear();
        r.read(b, 0);
        r.eng.prompt(std::vector<int>(12, 11).data(), 12);   // (an answer: the rings wrap)
        int where = -1;
        std::string name;
        expect(cv.best(aq, where, name) == 20 && where == 0, "A's next turn finds A parked at 20");
        const char* from = "";
        expect(cv.take(where, name, 20, r.hist, r.pts, 40, from) && r.eng.pos() == 20, "taken back at 20");
        r.eng.prompt(q.data(), 5);
        expect(r.logits() == want, "parked: the same logits as read from scratch");
        expect(cv.parked.empty() && cv.parked_bytes == 0, "the park is empty after");
    }
    {   // saved: A's turn saved to the folder; a second engine (a restart) reads it back
        {
            Rig r;
            expect(r.load(path), "load");
            Convs cv;
            cv.o.min_tokens = 1, cv.o.dir = dir;
            expect(cv.open(r.eng, nullptr, "test", 40, err), "open the folder");
            r.read(a, 0);
            r.eng.prompt(std::vector<int>(12, 11).data(), 12);
            cv.save_turn(r.hist, r.pts);
            cv.stop(30);
        }
        Rig r;
        expect(r.load(path), "load again");
        Convs cv;
        cv.o.min_tokens = 1, cv.o.dir = dir;
        expect(cv.open(r.eng, nullptr, "test", 40, err) && cv.folder && cv.folder->size() == 1, "the folder holds A");
        int where = -1;
        std::string name;
        expect(cv.best(aq, where, name) == 20 && where < 0 && !name.empty(), "A's next turn finds A saved at 20");
        const char* from = "";
        expect(cv.take(where, name, 20, r.hist, r.pts, 40, from), "read back at 20");
        r.eng.prompt(q.data(), 5);
        expect(r.logits() == want, "saved: the same logits as read from scratch");
        Convs other;
        other.o.dir = dir;
        expect(other.open(r.eng, nullptr, "another model", 40, err) && other.folder->size() == 0,
               "another identity's files are not offered");
    }
    fs::remove_all(dir);
    std::printf("ik2_metal_convs_test: %d checks, %d failed%s\n", g_checks, g_fail, g_fail ? " - FAILED" : "");
    return g_fail ? 1 : 0;
}
