// models/ik2/tests/ik2_tower_test.cpp - the picture tower's encode over the fake reader (tests/ik2_fake_vision.cpp,
// ik2-pictures-144): the seat's whole contract on CPU - the IMG1 blob's pictures to the reader one at a time (each
// a BMP with the blob's pixels), its SVE1 records joined in prompt order, its refusals said by name, the READY
// width check against the model's, the backend the loop tells it (set_gpu) and release() / release_idle()'s card
// going back.  No GPU, no model, no card: the reader is the fake's, the blob is written here.
#if defined(__APPLE__)
#include <mach-o/dyld.h>   // _NSGetExecutablePath
#endif
#include "ik2/ik2_tower.hpp"

#include "saguaro/sched/img1.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

using namespace saguaro::model;
namespace fam = saguaro::model::ik2;

static int g_fail = 0, g_checks = 0;
static void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what.c_str());
}
static bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

namespace {

// the fake reader beside this binary (the CMake target ik2_fake_vision, built before this one)
std::string fake_path() {
    char buf[4096];
#if defined(__APPLE__)
    uint32_t size = sizeof(buf);
    if (::_NSGetExecutablePath(buf, &size) != 0) return {};
#else
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = 0;
#endif
    return (std::filesystem::path(buf).parent_path() / "ik2_fake_vision").string();
}

// one IMG1 blob of `n` pictures of 2 x 2 pixels (the seat's contract: img1.hpp's format, serve/img1.py's)
std::string write_blob(const std::string& path, int n) {
    std::vector<uint8_t> b;
    auto push = [&](const void* p, size_t bytes) {
        const uint8_t* q = (const uint8_t*) p;
        b.insert(b.end(), q, q + bytes);
    };
    const int32_t magic = 0x31474d49;   // "IMG1"
    push(&magic, 4), push(&n, 4);
    for (int i = 0; i < n; ++i) {
        const int64_t start = 100 * i;
        const int32_t w = 2, h = 2;
        push(&start, 8), push(&w, 4), push(&h, 4);
        const std::vector<uint8_t> px(2 * 2 * 3, (uint8_t) (40 + i));
        push(px.data(), px.size());
    }
    FILE* f = std::fopen(path.c_str(), "wb");
    const bool ok = f && std::fwrite(b.data(), 1, b.size(), f) == b.size();
    if (f) std::fclose(f);
    return ok ? path : std::string();
}

}  // namespace

int main() {
    const std::string fake = fake_path();
    expect(!fake.empty() && std::filesystem::is_regular_file(fake), "the fake reader is beside this binary");
    if (g_fail) {
        std::printf("ik2_tower_test: %d checks, %d failed\n", g_checks, g_fail);
        return 1;
    }
    const std::string dir = std::filesystem::temp_directory_path().string();
    const std::string blob = write_blob(dir + "/ik2_tower_test.img1", 2);
    expect(!blob.empty(), "the blob is written");
    // the mmproj: any regular file the tower's constructor accepts (nothing reads it here - the fake does)
    const std::string mmproj = dir + "/ik2_tower_test.mmproj";
    { FILE* f = std::fopen(mmproj.c_str(), "wb"); std::fwrite("x", 1, 1, f); std::fclose(f); }

    // (the encode: two pictures, the reader's two records joined in prompt order - the fake's rows say which
    //  picture each record is (1 and 2 for the first, 3 and 4 for the second), so the join's order is the
    //  pictures' order)
    {
        fam::Ik2Tower::Config c;
        c.exe = fake, c.mmproj = mmproj, c.n_embd = 4;
        fam::Ik2Tower t(c);
        expect(!t.on_gpu() && !t.resident(), "nothing stands before the first encode (Q9)");
        const std::string out = dir + "/ik2_tower_test.out";
        std::string err;
        expect(t.encode(blob, out, err), "the encode runs: " + err);
        std::vector<saguaro::sched::Sve1Record> recs;
        expect(saguaro::sched::sve1_read(out, recs, err), "the answer reads as SVE1: " + err);
        expect(recs.size() == 2, "one record per picture, in prompt order");
        if (recs.size() == 2) {
            expect(recs[0].n_tokens == 2 && recs[0].nx == 1 && recs[0].ny == 2 && recs[0].n_embd == 4 &&
                       recs[1].n_tokens == 2 && recs[1].n_embd == 4,
                   "the records' headers are the reader's");
            expect(recs[0].rows == std::vector<float>({1, 1, 1, 1, 2, 2, 2, 2}) &&
                       recs[1].rows == std::vector<float>({3, 3, 3, 3, 4, 4, 4, 4}),
                   "the join keeps the pictures' order");
        }
        expect(t.on_gpu() == false, "the encode ran where the loop told it (CPU here)");
        // (the reader's refusal: the fake refuses an image whose path says "fail" - the tower's encode says so
        //  by the reader's words, and the request it belongs to ends with it, never with wrong numbers)
        err.clear();
        expect(!t.encode(blob, dir + "/ik2_tower_fail.out", err) && has(err, "refuses"), "the reader's ERR is the answer's: " + err);
        // (the loop tells the tower the backend: set_gpu(true) starts the next encode's program on the card -
        //  the fake takes --gpu as any argument and reads either way - and on_gpu() reports where it ran)
        t.set_gpu(true);
        err.clear();
        expect(t.encode(blob, out, err) && t.on_gpu(), "the next encode runs where the loop told it: " + err);
        expect(t.resident(), "a program on the card stands there (resident)");
        // (release() ends it: its weights, buffers and context go with it; the next encode starts it again -
        //  QFN's lifecycle, qfn_tower.cpp:86-97)
        t.release();
        expect(!t.resident(), "release() ends the program");
        err.clear();
        expect(t.encode(blob, out, err), "the next encode starts the program again: " + err);
        // (release_idle(): the card goes back after the idle time - the quiet point's call, host_loop.cpp's
        //  tower_room; idle_s 0 here, so it goes back at once)
        c.idle_s = 0;
        fam::Ik2Tower idle(c);
        idle.set_gpu(true);
        err.clear();
        expect(idle.encode(blob, out, err) && idle.resident(), "the idle tower's encode runs: " + err);
        expect(idle.release_idle(), "release_idle() gives the card back after the idle time");
        expect(!idle.resident(), "... and the program is gone");
    }
    // (the READY handshake checks the width against the model's: a reader of another model's width is refused
    //  by name, before any picture is sent - ik2_tower.cpp's start)
    {
        fam::Ik2Tower::Config c;
        c.exe = fake, c.mmproj = mmproj, c.n_embd = 5;
        fam::Ik2Tower t(c);
        std::string err;
        expect(!t.encode(blob, dir + "/ik2_tower_wide.out", err) && has(err, "4 wide, the model's 5"),
               "the READY width is the model's: " + err);
    }
    std::printf("ik2_tower_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}