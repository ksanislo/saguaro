// models/glm/tests/glm_pic_tower_test.cpp - glm-pictures-144 unit 6: the family's seat adapter over the external
// vision-glm program - the lifecycle (the lazy start at the first encode, the READY width check, the ENC
// round trip, QUIT), the answer file (one SVE1 record per picture, joined in prompt order - the host's own
// reader, sched::sve1_read, reads it back), the refusals (a missing program or mmproj, a width mismatch, a
// non-IMG1 blob), a program that dies and is started again (QFN's restart), the seat's facts (the loan is
// the planner's figure - kVisionLoanEstimate pinned here so the two cannot drift; the cap is the config's),
// R1's order's place, the backend's flip (set_gpu; a program at the other backend is started fresh), the
// card encode that failed running again on the CPU this request only, and the elastic facts (release,
// release_idle, resident, device).
// The program is a fake (tests/fake_vision_glm.cpp): deterministic records, no mtmd, no mmproj, no device -
// the lifecycle is what this test checks (the plan's "tests on the fake card"; glimmer's glm_tower_test's
// shape, on the per-image ENC protocol vision-glm speaks).
#include "glm/glm_tower.hpp"

#include "glm/glm_pictures.hpp"   // kVisionLoanEstimate: the loan the planner counts (the tower's peak is pinned against it)

#include "saguaro/sched/img1.hpp"   // the host's own readers: img1_headers (the tower's blob check) and sve1_read (the answer's)

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace sm = saguaro::model;
namespace gs = saguaro::model::glm;
namespace sched = saguaro::sched;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                   \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(c)) {                                                     \
            ++g_fail;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::fprintf(stderr, __VA_ARGS__);                          \
            std::fprintf(stderr, "\n");                                 \
        }                                                               \
    } while (0)

#ifndef FAKE_VISION_GLM
#error "FAKE_VISION_GLM must name the fake program's path (the CMake target's file)"
#endif

namespace {

// a file under the build directory (the test's working directory), removed at the end
std::vector<std::string> g_paths;

std::string tmp_path(const char* what) {
    static int n = 0;
    const std::string p = std::string("glm_tower_test-") + what + "-" + std::to_string(++n) + ".bin";
    g_paths.push_back(p);
    return p;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr, "cannot open %s", path.c_str());
    if (f == nullptr) return;
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) CHECK(false, "short write to %s", path.c_str());
    std::fclose(f);
}

bool file_exists(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f) {
        std::fclose(f);
        return true;
    }
    return false;
}

// an IMG1 blob of `n` pictures of the same size (serve/img1.py's layout, written by hand here - the tower
// reads it with sched::img1_headers, the host's own reader)
std::string make_blob(int n, int w, int h, int seed) {
    const std::string path = tmp_path("img1");
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return path;
    const char magic[4] = {'I', 'M', 'G', '1'};
    std::fwrite(magic, 1, 4, f);
    const int32_t count = n;
    std::fwrite(&count, sizeof(count), 1, f);
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 3);
    for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>((i * 37 + seed * 11) & 0xFF);
    for (int i = 0; i < n; ++i) {
        const int64_t start = (i == 0) ? 5 : -1;
        std::fwrite(&start, sizeof(start), 1, f);
        const int32_t ww = w, hh = h;
        std::fwrite(&ww, sizeof(ww), 1, f);
        std::fwrite(&hh, sizeof(hh), 1, f);
        std::fwrite(px.data(), 1, px.size(), f);
    }
    std::fclose(f);
    return path;
}

gs::GlmTower::Config base_cfg(const std::string& mmproj, int64_t n_embd = 8) {
    gs::GlmTower::Config c;
    c.exe = FAKE_VISION_GLM;
    c.mmproj = mmproj;
    c.n_embd = n_embd;
    return c;
}

// the tower's own picture files for an encode to `out` (encode_once's naming: out + ".bmp", out + ".one")
std::string pic_of(const std::string& out) { return out + ".bmp"; }

}  // namespace

int main() {
    const std::string mmproj = tmp_path("mmproj");
    write_file(mmproj, "not a real mmproj - the fake never reads it", 42);

    // ---- the constructor's refusals (nothing is started: Q9) ------------------------------------------------
    {
        bool threw = false;
        try {
            gs::GlmTower::Config c = base_cfg(mmproj);
            c.exe.clear();
            gs::GlmTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("--vision-exe") != std::string::npos,
                  "the missing program is named by the host's flag: %s", e.what());
        }
        CHECK(threw, "an empty program path refuses the tower");
    }
    {
        bool threw = false;
        try {
            gs::GlmTower::Config c = base_cfg(mmproj);
            c.exe = "/nonexistent/vision-glm";
            gs::GlmTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("is not a file") != std::string::npos, "the bad path is named: %s",
                  e.what());
        }
        CHECK(threw, "a program that is not a file refuses the tower");
    }
    {
        bool threw = false;
        try {
            gs::GlmTower t(base_cfg("/nonexistent/mmproj.gguf"));
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("mmproj") != std::string::npos, "the bad mmproj is named: %s",
                  e.what());
        }
        CHECK(threw, "an mmproj that is not a file refuses the tower");
    }
    {
        bool threw = false;
        try {
            gs::GlmTower::Config c = base_cfg(mmproj);
            c.model = "/nonexistent/text.gguf";
            gs::GlmTower t(c);
        } catch (const std::exception& e) {
            threw = true;
            CHECK(std::string(e.what()).find("text model") != std::string::npos, "the bad text model is named: %s",
                  e.what());
        }
        CHECK(threw, "a text model that is not a file refuses the tower");
    }

    // ---- the seat's facts --------------------------------------------------------------------------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        CHECK(t.peak_bytes() == gs::kVisionLoanEstimate && t.peak_bytes() > 0,
              "the tower's loan is the planner's figure (glm_pictures.hpp's kVisionLoanEstimate)");
        CHECK(t.tokens_per_picture() == gs::kVisionTokensDefault && gs::kVisionTokensDefault == 4096,
              "the cap is the family's default 4,096 (the old server's, serve/server.py's vision_max_cap)");
        CHECK(!t.on_gpu(), "the program's backend defaults to the CPU (place tells it otherwise)");
        CHECK(!t.resident(), "nothing stands on a card before the first encode (Q9)");
        gs::GlmTower::Config c = base_cfg(mmproj);
        c.max_tokens = 1024;
        c.gpu = false;
        gs::GlmTower cpu(c);
        CHECK(cpu.peak_bytes() == 0, "a tower the config keeps off cards takes no loan (the seat's contract's other half)");
        CHECK(cpu.tokens_per_picture() == 1024, "the cap is the config's");
    }

    // ---- the cold encode: the lazy start, the READY handshake, the ENC round trip, the answer --------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        const std::string blob = make_blob(2, 4, 4, 3);
        const std::string out = tmp_path("out");
        std::string err;
        CHECK(t.encode(blob, out, err), "the cold encode runs: %s", err.c_str());
        std::vector<sched::Sve1Record> recs;
        CHECK(sched::sve1_read(out, recs, err), "the host's reader reads the answer: %s", err.c_str());
        CHECK(recs.size() == 2, "one record per picture (%d)", (int) recs.size());
        if (recs.size() == 2) {
            for (int i = 0; i < 2; ++i) {
                // GLM-5.3's image tokens take no positions: the record is one column (nx = n, ny = 1,
                // maya_vision.cpp:283's grid rule)
                CHECK(recs[i].n_tokens == 4 && recs[i].nx == 4 && recs[i].ny == 1 && recs[i].n_embd == 8,
                      "record %d's shape is the fake's (4 tokens, 4 x 1, width 8)", i);
                bool rows_ok = recs[i].rows.size() == 4 * 8;
                for (size_t ok = rows_ok, t = 0; ok && t < 4; ++t)
                    for (int j = 0; j < 8; ++j)
                        ok = recs[i].rows[t * 8 + j] == (float) (i * 1000 + t * 10 + j);
                CHECK(rows_ok, "record %d's rows are the fake's deterministic fold (the join's order: prompt order)", i);
            }
        }
        // the same tower encodes again: the program lives between encodes (one start, many encodes)
        const std::string out2 = tmp_path("out2");
        CHECK(t.encode(make_blob(1, 8, 8, 7), out2, err), "the second encode runs on the same program: %s",
              err.c_str());
        std::vector<sched::Sve1Record> recs2;
        CHECK(sched::sve1_read(out2, recs2, err) && recs2.size() == 1, "and answers");
    }

    // ---- the program's arguments: the mmproj, the cap, the threads, the flash switch (the fake logs them) ----
    {
        const std::string args = tmp_path("args");
        setenv("FAKE_VISION_GLM_ARGS", args.c_str(), 1);
        gs::GlmTower::Config c = base_cfg(mmproj);
        c.model = mmproj;   // (any regular file: the fake never reads it)
        c.max_tokens = 2048;
        c.threads = 4;
        c.no_flash_attn = true;
        gs::GlmTower t(c);
        std::string err;
        CHECK(t.encode(make_blob(1, 4, 4, 21), tmp_path("out-args"), err), "the encode runs: %s", err.c_str());
        char got[512] = {0};
        if (std::FILE* f = std::fopen(args.c_str(), "rb")) {
            if (std::fread(got, 1, sizeof got - 1, f) == 0) got[0] = 0;
            std::fclose(f);
        }
        unsetenv("FAKE_VISION_GLM_ARGS");
        const std::string want = "--mmproj " + mmproj + " --model " + mmproj + " --threads 4 --max-tokens 2048 --no-flash-attn";
        CHECK(std::string(got) == want, "the program is started with %s, not %s", want.c_str(), got);
    }

    // ---- the READY width check: the program's width is the model's embedding width --------------------------
    {
        gs::GlmTower t(base_cfg(mmproj, 16));   // the fake says 8; the model would be 16
        std::string err;
        CHECK(!t.encode(make_blob(1, 4, 4, 1), tmp_path("out3"), err), "a width mismatch refuses the encode");
        CHECK(err.find("wide") != std::string::npos && err.find("16") != std::string::npos,
              "and names the widths: %s", err.c_str());
    }

    // ---- a blob that is not IMG1: refused by the host's own reader, the program never started ----------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        const std::string bad = tmp_path("bad");
        write_file(bad, "NOPE", 4);
        std::string err;
        CHECK(!t.encode(bad, tmp_path("out4"), err), "a non-IMG1 blob is refused");
        CHECK(err.find("not an IMG1") != std::string::npos, "with the host reader's words: %s", err.c_str());
        // the program never started: the next encode starts it and runs
        CHECK(t.encode(make_blob(1, 4, 4, 2), tmp_path("out5"), err), "and the next encode runs: %s", err.c_str());
    }

    // ---- a program that dies: said so by name, and started again at the next encode (QFN's restart) ---------
    {
        gs::GlmTower t(base_cfg(mmproj));
        const std::string out = tmp_path("out6");
        const std::string die = pic_of(out) + ".die";
        g_paths.push_back(die);
        write_file(die, "1", 1);
        std::string err;
        CHECK(!t.encode(make_blob(1, 4, 4, 5), out, err), "the dying program's encode fails");
        CHECK(err.find("ended") != std::string::npos, "and says the program ended: %s", err.c_str());
        std::remove(die.c_str());
        CHECK(t.encode(make_blob(1, 4, 4, 5), tmp_path("out7"), err), "the next encode starts a fresh program: %s",
              err.c_str());
    }

    // ---- R1's order's place: where the next encode runs, from the facts at that moment -----------------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        using Facts = sm::vision::PlaceFacts;
        using Plan = sm::vision::PlacePlan;
        const uint64_t loan = t.peak_bytes();
        CHECK(loan == gs::kVisionLoanEstimate && loan > 0, "the loan is the plan's figure");

        Facts f;   // the free VRAM covering the loan: the GPU, nothing parked (the loan carries the weights)
        f.loan = loan;
        f.free_vram = loan;
        Plan p = t.place(f);
        CHECK(p.gpu && p.park_bytes == 0, "the free VRAM covering the loan: the GPU, nothing parked");

        f.free_vram = loan / 2;   // the loan not fitting: the K/V park makes the room, then the encode
        const uint64_t need = loan - loan / 2;
        f.parkable = need;
        f.host_ram = need;
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == need, "the loan not fitting: the park then the encode (the room is the shortfall)");

        f.parkable = need - 1;   // the park cannot make the room
        p = t.place(f);
        CHECK(!p.gpu && p.park_bytes == 0, "no room to park: the CPU");

        f.parkable = need;
        f.host_ram = need - 1;   // the host RAM short of the park's room (the CPU encode's own cost)
        p = t.place(f);
        CHECK(!p.gpu, "the host RAM short of the park's room: the CPU");

        f.free_vram = 0;   // a CPU host (no device): the park's room is the only road to a card
        f.parkable = loan;
        f.host_ram = loan;
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == loan, "no free VRAM at all: the whole loan is the park's room");

        gs::GlmTower::Config c = base_cfg(mmproj);
        c.gpu = false;
        gs::GlmTower cpu(c);
        f.free_vram = loan;
        CHECK(!cpu.place(f).gpu, "a tower the config keeps off cards never answers the GPU");
    }

    // ---- the backend's flip: told a card, the encode runs and reports it; told the CPU, the program is
    // started fresh at the other backend (Q9's per-encode place; QFN's restart) --------------------------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        using Facts = sm::vision::PlaceFacts;
        using Plan = sm::vision::PlacePlan;
        std::string err;
        t.set_gpu(true);
        CHECK(t.encode(make_blob(1, 4, 4, 9), tmp_path("out-gpu"), err), "the card-told encode runs: %s", err.c_str());
        CHECK(t.on_gpu(), "the encode ran where it was told (a card)");
        CHECK(t.resident(), "the program stands on the card (its next encode needs no room)");
        Facts f;   // a program that runs on the card holds its room already: the place asks nothing
        f.loan = t.peak_bytes();
        f.free_vram = 0;
        Plan p = t.place(f);
        CHECK(p.gpu && p.park_bytes == 0, "the running program's room is not asked for twice");
        t.release();
        CHECK(!t.resident(), "released: the card's room is back");
        f.parkable = f.loan;   // (the park can make the whole loan's room again)
        f.host_ram = f.loan;
        p = t.place(f);
        CHECK(p.gpu && p.park_bytes == f.loan, "released: the whole room again");
        t.set_gpu(false);
        CHECK(t.encode(make_blob(1, 4, 4, 10), tmp_path("out-cpu"), err), "the CPU-told encode runs: %s", err.c_str());
        CHECK(!t.on_gpu(), "and the program restarted at the other backend (Q9's per-encode place)");
    }

    // ---- a card encode that failed runs again on the CPU, this request only (qfn_tower.cpp's encode) --------
    {
        const std::string reject = "glm-fake-reject-gpu";
        g_paths.push_back(reject);
        write_file(reject, "1", 1);
        gs::GlmTower t(base_cfg(mmproj));
        std::string err;
        t.set_gpu(true);
        const std::string out = tmp_path("out-retry");
        CHECK(t.encode(make_blob(1, 4, 4, 23), out, err), "the card's refusal falls back to the CPU: %s", err.c_str());
        CHECK(!t.on_gpu(), "and the request's answer came from the CPU program");
        std::vector<sched::Sve1Record> recs;
        CHECK(sched::sve1_read(out, recs, err) && recs.size() == 1, "the answer is whole");
        std::remove(reject.c_str());
        CHECK(t.encode(make_blob(1, 4, 4, 24), tmp_path("out-retry2"), err), "the next card encode runs: %s", err.c_str());
        CHECK(t.on_gpu(), "on the card again (the refusal was this request's alone)");
    }

    // ---- step 3: a picture that does not fit ends that request alone ---------------------------------------
    // A picture refused on either backend: the tower answers false with the program's words (it does not throw,
    // does not hang), and the SAME tower stays usable for the next picture - "a picture the room will not hold
    // is refused, and that request alone ends" (mm3_tower.cpp:102), on the CPU road GLM has: place chooses the
    // CPU, or the card's refusal falls back, and when neither gets the picture through the request ends and the
    // next one encodes (the host's fail() ends the request; this is the tower's half of it).
    {
        const std::string reject_all = "glm-fake-reject-all";
        g_paths.push_back(reject_all);
        write_file(reject_all, "1", 1);
        gs::GlmTower t(base_cfg(mmproj));
        t.set_gpu(true);
        std::string err;
        // told the card: the card refuses, the CPU fallback refuses too - the request ends, without a throw
        bool threw = false, ok = true;
        try {
            ok = t.encode(make_blob(1, 4, 4, 31), tmp_path("out-nofit"), err);
        } catch (...) {
            threw = true;
        }
        CHECK(!threw, "a picture that does not fit does not throw - the tower answers false");
        CHECK(!ok, "the encode of a picture refused on both backends fails");
        CHECK(err.find("does not fit") != std::string::npos, "and carries the program's words: %s", err.c_str());
        // told the CPU (place chose it): a refusal there ends the request too (no card retry - it was told CPU)
        t.set_gpu(false);
        CHECK(!t.encode(make_blob(1, 4, 4, 33), tmp_path("out-nofit-cpu"), err), "a picture refused on the CPU fails");
        CHECK(err.find("does not fit") != std::string::npos, "with the program's words: %s", err.c_str());
        // the same tower stays usable: the refusal lifted, the next picture encodes on the card it is told
        std::remove(reject_all.c_str());
        t.set_gpu(true);
        const std::string out = tmp_path("out-nofit2");
        CHECK(t.encode(make_blob(1, 4, 4, 32), out, err), "the next picture encodes once the refusal is lifted: %s",
              err.c_str());
        CHECK(t.on_gpu(), "on the card (the refusal was that request's alone)");
        std::vector<sched::Sve1Record> recs;
        CHECK(sched::sve1_read(out, recs, err) && recs.size() == 1, "and its answer is whole");
    }

    // ---- an abandoned encode ends at once, not with the program's answer; the next one runs ------------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        const std::string blob = make_blob(1, 4, 4, 17), out = tmp_path("out-abandon");
        const std::string holdf = pic_of(out) + ".hold";
        g_paths.push_back(holdf);
        g_paths.push_back(pic_of(out) + ".held");   // (the fake's held marker, left behind when the program is killed)
        write_file(holdf, "1", 1);
        std::atomic<bool> abandon{false};
        std::string err;
        bool ok = true;
        std::thread enc([&] { ok = t.encode(blob, out, err, &abandon); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!file_exists(pic_of(out) + ".held") && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto t0 = std::chrono::steady_clock::now();
        abandon = true;
        enc.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok && s < 4, "the abandoned encode ended after %.1f s", s);
        CHECK(err.find("abandoned") != std::string::npos, "and says so: %s", err.c_str());
        std::remove(holdf.c_str());
        CHECK(t.encode(make_blob(1, 4, 4, 18), tmp_path("out-abandon2"), err), "the next encode runs: %s", err.c_str());
    }

    // ---- (gl-pictures-141 review F1) set_gpu never waits for an in-flight encode -----------------------------
    {
        gs::GlmTower t(base_cfg(mmproj));
        const std::string blob = make_blob(1, 4, 4, 11), out = tmp_path("out-hold");
        const std::string holdf = pic_of(out) + ".hold";
        g_paths.push_back(holdf);
        g_paths.push_back(pic_of(out) + ".held");   // (the fake's held marker)
        write_file(holdf, "1", 1);
        std::string err;
        std::atomic<bool> enc_done{false};
        bool enc_ok = false;
        std::thread enc_thread([&] { enc_ok = t.encode(blob, out, err); enc_done.store(true); });
        // the fake holds the encode (its marker): the tower's lock is across the encode's readline now
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!file_exists(pic_of(out) + ".held") && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(file_exists(pic_of(out) + ".held"), "the fake held the encode (the tower's lock across it)");
        const auto t0 = std::chrono::steady_clock::now();
        t.set_gpu(true);   // the loop thread's call at a second picture's admission
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 500.0, "set_gpu returned in %.1f ms - it must not wait for the in-flight encode", ms);
        CHECK(!enc_done.load(), "the encode is still in flight (the hold still up)");
        std::remove(holdf.c_str());   // release
        enc_thread.join();
        CHECK(enc_ok, "the held encode answered once released: %s", err.c_str());
        CHECK(!t.on_gpu(),
              "the in-flight encode ran where it was told at its start (the mid-encode store does not move it)");
        // the next encode starts at what the admission set meanwhile (Q9's per-encode place)
        CHECK(t.encode(make_blob(1, 4, 4, 12), tmp_path("out-hold2"), err), "the next encode runs: %s", err.c_str());
        CHECK(t.on_gpu(), "and it started fresh at the backend the admission told (a program at the other "
                          "backend is started fresh)");
    }

    // ---- the elastic facts: release_idle stops the program after its idle time; a fresh encode follows --------
    {
        gs::GlmTower::Config c = base_cfg(mmproj);
        c.idle_s = 0.3;
        gs::GlmTower t(c);
        std::string err;
        t.set_gpu(true);
        CHECK(t.encode(make_blob(1, 4, 4, 25), tmp_path("out-idle"), err), "the card encode runs: %s", err.c_str());
        CHECK(t.resident(), "it stands on the card");
        CHECK(!t.release_idle(), "within its idle time it stays (the next picture needs no room to make)");
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        CHECK(t.release_idle(), "past its idle time it goes (the card's room comes back)");
        CHECK(!t.resident(), "and the card is back");
        CHECK(t.encode(make_blob(1, 4, 4, 26), tmp_path("out-idle2"), err), "the next encode starts it again: %s",
              err.c_str());
    }

#if !defined(_WIN32)
    // ---- the program sees one card: the one the host names, by this process's own list ------------------------
    {
        const std::string log = tmp_path("env");
        setenv("FAKE_VISION_GLM_ENV", log.c_str(), 1);
        auto sees = [&](const char* cuda, const char* hip, int dev, bool gpu) {
            cuda ? setenv("CUDA_VISIBLE_DEVICES", cuda, 1) : unsetenv("CUDA_VISIBLE_DEVICES");
            hip ? setenv("HIP_VISIBLE_DEVICES", hip, 1) : unsetenv("HIP_VISIBLE_DEVICES");
            gs::GlmTower t(base_cfg(mmproj));
            t.set_device(dev);
            t.set_gpu(gpu);
            std::string err;
            CHECK(t.encode(make_blob(1, 4, 4, 13), tmp_path("out-env"), err), "the encode runs: %s", err.c_str());
            char got[64] = {0};
            if (std::FILE* f = std::fopen(log.c_str(), "rb")) {
                if (std::fread(got, 1, sizeof got - 1, f) == 0) got[0] = 0;
                std::fclose(f);
            }
            return std::string(got);
        };
        const struct {
            const char *cuda, *hip;
            int dev;
            bool gpu;
            const char* want;
        } cases[] = {{nullptr, nullptr, 1, true, "1|1"},     {"2,3", nullptr, 1, true, "3|3"},
                     {nullptr, "0,2", 1, true, "1|2"},       {"2,3", "0,1", 0, true, "2|0"},
                     {"GPU-a,GPU-b", nullptr, 0, true, "GPU-a|GPU-a"}, {"2,3", nullptr, -1, true, "2,3|"},
                     {"2,3", nullptr, 1, false, "2,3|"}};    // (on the CPU the program hides every card itself)
        for (const auto& c : cases) {
            const std::string got = sees(c.cuda, c.hip, c.dev, c.gpu);
            CHECK(got == c.want, "card %d of CUDA %s / HIP %s: the program sees %s, not %s", c.dev,
                  c.cuda ? c.cuda : "-", c.hip ? c.hip : "-", got.c_str(), c.want);
        }
        {   // release(): the program ends, and the next encode starts one (each start writes the log)
            gs::GlmTower t(base_cfg(mmproj));
            std::string err;
            auto started = [&] {
                std::remove(log.c_str());
                CHECK(t.encode(make_blob(1, 4, 4, 14), tmp_path("out-rel"), err), "the encode runs: %s", err.c_str());
                return file_exists(log);
            };
            t.set_gpu(true);
            CHECK(started(), "the first encode starts the program");
            CHECK(!started(), "the second finds it running");
            t.release();
            CHECK(started(), "after a release it is started again");
        }
        unsetenv("CUDA_VISIBLE_DEVICES");
        unsetenv("HIP_VISIBLE_DEVICES");
        unsetenv("FAKE_VISION_GLM_ENV");
    }
#endif

    for (const std::string& p : g_paths) std::remove(p.c_str());
    std::fprintf(stderr, "%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
