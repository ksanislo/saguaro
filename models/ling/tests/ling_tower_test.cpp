// models/ling/tests/ling_tower_test.cpp - LingTower's place() (ling-pictures-144 unit 5): R1's order as a pure
// function of the facts (QfnTower::place, models/qfn/qfn_tower.cpp:99-112).  A request the facts place off the
// card ends that request only - the encode refuses it by name - so the tower keeps no state of it, and the next
// request, with the room it needs now, is placed on the card again (REVIEW-RESULT F1: the old guard on
// want_gpu_ latched every later picture request off after one refusal, until the host restarted).  And
// on_gpu() (REVIEW-RESULT F3): where the LAST encode ran, reset at every encode's start - a refusal leaves it
// false.
// No card, no encode that loads the tower: place() reads the facts and the backend flag alone, and the two
// encodes below refuse before the tower loads.
#include "ling/ling_vision_host.hpp"

#include "saguaro/model/model.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace fs = std::filesystem;
namespace lg = saguaro::model::ling;
namespace vis = saguaro::model::vision;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

static bool has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }

// A made-up mmproj in tools/ling/convert_mmproj.py's shape (the clip.vision.* keys, Ling-3.2-air's numbers -
// the same file ling_spec_test's mmproj() writes): the tower's constructor reads the geometry and nothing else.
struct Gguf {
    std::string kv;
    uint64_t n_kv = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()), s += v; }
    void u32(const std::string& k, uint32_t v) { str(kv, k), put<uint32_t>(kv, 4), put(kv, v), ++n_kv; }
    void f32(const std::string& k, float v) { str(kv, k), put<uint32_t>(kv, 6), put(kv, v), ++n_kv; }
    void write(const fs::path& p) const {
        std::string o;
        put<uint32_t>(o, 0x46554747u), put<uint32_t>(o, 3), put(o, (uint64_t) 0), put(o, n_kv);
        o += kv;
        o.resize((o.size() + 31) / 32 * 32, '\0');
        std::ofstream(p, std::ios::binary) << o;
    }
};

static Gguf mmproj() {
    Gguf g;
    g.u32("clip.vision.block_count", 27), g.u32("clip.vision.embedding_length", 1152);
    g.u32("clip.vision.feed_forward_length", 4304), g.u32("clip.vision.attention.head_count", 16);
    g.u32("clip.vision.patch_size", 16), g.u32("clip.vision.spatial_merge_size", 2);
    g.u32("clip.vision.temporal_patch_size", 2), g.u32("clip.vision.num_position_embeddings", 2304);
    g.u32("clip.vision.projection_dim", 2560), g.f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.f32("clip.vision.rope_theta", 10000.0f), g.u32("clip.vision.min_pixels", 4096);
    g.u32("clip.vision.max_pixels", 4194304), g.u32("clip.vision.image_token_id", 157157);
    g.u32("clip.vision.vision_start_token_id", 157158), g.u32("clip.vision.vision_end_token_id", 157159);
    return g;
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("ling_tower_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const std::string mm = (dir / "tiny-mmproj.gguf").string();
    mmproj().write(mm);

    lg::LingTower tower(mm);   // (the constructor reads the geometry; no card, no tower load)
    const uint64_t loan = tower.peak_bytes();
    CHECK(loan > 0);

    // the free VRAM fits the loan: the card, nothing parked
    {
        vis::PlaceFacts f;
        f.loan = loan, f.free_vram = loan * 2;
        const vis::PlacePlan p = tower.place(f);
        CHECK(p.gpu && p.park_bytes == 0);
    }

    // the loan does not fit but the park and the RAM cover it: the card, the park makes the room
    {
        vis::PlaceFacts f;
        f.loan = loan, f.free_vram = loan / 2;
        f.parkable = loan - f.free_vram, f.host_ram = loan - f.free_vram;
        const vis::PlacePlan p = tower.place(f);
        CHECK(p.gpu && p.park_bytes == loan - loan / 2);
    }

    // the park falls short (or the RAM is unknown): no room to make - off the card, and the encode refuses it
    {
        vis::PlaceFacts f;
        f.loan = loan, f.free_vram = loan / 2;
        f.parkable = loan / 2 - 1, f.host_ram = loan - f.free_vram;
        CHECK(!tower.place(f).gpu);
        f.parkable = loan - f.free_vram, f.host_ram = 0;
        CHECK(!tower.place(f).gpu);
    }

    // REVIEW-RESULT F1: a request the facts placed off the card ends that request only.  The encoder thread
    // told the tower the backend the loop's place answered (host_loop.cpp's run_tower, set_gpu), and the
    // encode refused the job by name - the tower stands as it stood.  The next request, with the room it needs
    // now, is placed on the card again: place() reads the facts alone, never the per-request state.  (Without
    // the fix this is the check that fails: the guard on want_gpu_ answers gpu=false here, and every later
    // picture request is refused the same way until the host restarts.)
    {
        tower.set_gpu(false);   // (the last request's place answered the CPU; its encode refused by name)
        vis::PlaceFacts f;
        f.loan = loan, f.free_vram = loan * 2;
        const vis::PlacePlan p = tower.place(f);
        CHECK(p.gpu && p.park_bytes == 0);
        // ... and the flag's other direction: the tower told the card, but the facts now say no room - off
        tower.set_gpu(true);
        f.free_vram = 0, f.parkable = 0, f.host_ram = 0;
        CHECK(!tower.place(f).gpu);
    }

    // REVIEW-RESULT F3: on_gpu() answers where the LAST encode ran - reset at every encode's start, set true
    // only by a completed one.  A refusal (the facts placed the job off the card) and a blob that is not there
    // both leave it false; the old never-reset member still answered true after a first success plus any later
    // refusal.  A completed encode is the card test's ground (no card here); these two touch no card and no file.
    {
        CHECK(!tower.on_gpu());
        tower.set_gpu(false);
        std::string err;
        CHECK(!tower.encode((dir / "nowhere.img1").string(), (dir / "nowhere.sve").string(), err));
        CHECK(has(err, "only on a card"));
        CHECK(!tower.on_gpu());
        tower.set_gpu(true);
        err.clear();
        CHECK(!tower.encode((dir / "nowhere.img1").string(), (dir / "nowhere.sve").string(), err));
        CHECK(!err.empty() && has(err, "cannot be opened"));
        CHECK(!tower.on_gpu());
    }

    fs::remove_all(dir);
    std::printf("ling_tower_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}