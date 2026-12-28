// models/glm/tests/glm_pictures_test.cpp - glm-pictures-144 unit 6, step 2: the family's picture helpers, pure
// (glm_pictures.hpp - no device, no engine, no pack).  What step 2 seats and what it does not:
//   * seat_image_rows - the read's pictures as the engine's image rows (Glm5Model::set_image_rows' contract):
//     one absolute position a row (the picture's span, [pos, pos + n), the IMG1 record's `start`), the rows
//     contiguous in prompt order (one n_embd row a position, generate.cpp:5790's cur_img_rows), and the two
//     refusals by name (a picture's rows not the model's width; a picture that carries none).  This is the
//     whole of the family's seating logic; prefill() hands it ctx.pictures and the engine splices the rows at
//     the image tokens' places (glm_prefill.cu:4690's View), which needs the engine and so is the manager's
//     card check (the REPORT names it) - as is the draft path's interleaving gap (glm_mtp_rows.cu:887).
//   * the loan and the cap's figures (kVisionLoanEstimate, kVisionTokensDefault), pinned so the planner, the
//     tower and the test cannot drift (the glimmer glm_tower_test's pin's shape).
// The fail-without-change proof: seat_image_rows stubbed to refuse -> the seating checks fail; restored -> all pass.
#include "glm/glm_pictures.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace sm = saguaro::model;
namespace gs = saguaro::model::glm;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                \
    do {                                                             \
        ++g_checks;                                                  \
        if (!(c)) {                                                  \
            ++g_fail;                                                \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);\
            std::fprintf(stderr, __VA_ARGS__);                       \
            std::fprintf(stderr, "\n");                              \
        }                                                            \
    } while (0)

namespace {

// One picture's rows: n rows of n_embd floats, row t's column j = base + t * 100 + j (so the join's order
// and the per-row identity are both checkable).
std::vector<float> make_rows(int base, int n, int n_embd) {
    std::vector<float> rows((size_t) n * (size_t) n_embd);
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < n_embd; ++j) rows[(size_t) t * (size_t) n_embd + (size_t) j] = (float) (base + t * 100 + j);
    return rows;
}

sm::PictureRows pic(int64_t pos, int n, int n_embd, const std::vector<float>& rows) {
    sm::PictureRows p;
    p.pos = pos;
    p.n = n;
    p.n_embd = n_embd;
    p.rows = rows.empty() ? nullptr : rows.data();
    return p;
}

}  // namespace

int main() {
    // ---- the figures the planner, the tower and this test share (pinned; the drift's proof) ------------------
    {
        CHECK(gs::kVisionLoanEstimate == (uint64_t) 2 * 1024 * 1024 * 1024 && gs::kVisionLoanEstimate > 0,
              "the loan is 2 GiB (mmproj-BF16 weights + work buffers + the old server's 256 MiB slack)");
        CHECK(gs::kVisionTokensDefault == 4096, "the cap's default is the old server's 4,096");
    }

    // ---- the tuning's defaults and the config's / environment's roads (vision_tuning_of) ----------------------
    {
        unsetenv("SAGUARO_GLM_VISION_MAX_TOKENS");
        unsetenv("SAGUARO_GLM_VISION_THREADS");
        unsetenv("SAGUARO_GLM_VISION_GPU");
        unsetenv("SAGUARO_GLM_VISION_NO_FA");
        unsetenv("SAGUARO_GLM_VISION_IDLE_S");
        sm::ModelConfig cfg;
        const gs::VisionTuning t = gs::vision_tuning_of(cfg);
        CHECK(t.max_tokens == 4096 && t.threads == 0 && t.gpu && !t.no_flash_attn && t.idle_s == 30,
              "the defaults: 4096 tokens, the program's own threads, a card allowed, flash on, 30 s idle");
        cfg.settings["max_tokens"] = "2048";
        cfg.settings["threads"] = "4";
        cfg.settings["gpu"] = "0";
        cfg.settings["no_flash_attn"] = "true";
        cfg.settings["idle_s"] = "5";
        const gs::VisionTuning u = gs::vision_tuning_of(cfg);
        CHECK(u.max_tokens == 2048 && u.threads == 4 && !u.gpu && u.no_flash_attn && u.idle_s == 5,
              "the config's settings name every knob");
        // the settings beat the environment; the environment beats the default
        setenv("SAGUARO_GLM_VISION_MAX_TOKENS", "1024", 1);
        sm::ModelConfig e;
        CHECK(gs::vision_tuning_of(e).max_tokens == 1024, "the environment names the cap when the config does not");
        e.settings["max_tokens"] = "512";
        CHECK(gs::vision_tuning_of(e).max_tokens == 512, "and the config's setting beats the environment");
        // a setting the program cannot use is clamped, not refused (the cap's bounds)
        e.settings["max_tokens"] = "999999";
        CHECK(gs::vision_tuning_of(e).max_tokens == 65536, "the cap clamps to its upper bound");
        e.settings["max_tokens"] = "1";
        CHECK(gs::vision_tuning_of(e).max_tokens == 64, "and to its lower bound");
        unsetenv("SAGUARO_GLM_VISION_MAX_TOKENS");
    }

    // ---- seat_image_rows: the rows at the prompt's place, in prompt order ------------------------------------
    {
        // two pictures: the first 2 rows at positions 10..11, the second 1 row at position 20; the rows
        // contiguous in prompt order (the engine's set_image_rows' contract)
        const std::vector<float> r0 = make_rows(1000, 2, 2), r1 = make_rows(5000, 1, 2);
        std::vector<sm::PictureRows> pics = {pic(10, 2, 2, r0), pic(20, 1, 2, r1)};
        std::vector<int64_t> pos;
        std::vector<float> rows;
        std::string err;
        CHECK(gs::seat_image_rows(pics, 2, pos, rows, err), "two pictures seat: %s", err.c_str());
        CHECK(pos.size() == 3, "one position a row (%d)", (int) pos.size());
        if (pos.size() == 3) {
            // flat ascending within each picture, the pictures in prompt order
            CHECK(pos[0] == 10 && pos[1] == 11 && pos[2] == 20, "the positions are the pictures' spans, in order");
        }
        CHECK(rows.size() == 6, "n_embd floats a row, contiguous (%d)", (int) rows.size());
        if (rows.size() == 6) {
            // r0's two rows then r1's one, each row's two floats as make_rows wrote them
            const float want[6] = {1000, 1001, 1100, 1101, 5000, 5001};
            bool same = true;
            for (int i = 0; i < 6; ++i) same = same && rows[(size_t) i] == want[i];
            CHECK(same, "the rows are contiguous in prompt order, each picture's rows whole");
        }
    }

    // ---- seat_image_rows: the refusals, by name ---------------------------------------------------------------
    {
        const std::vector<float> r = make_rows(7, 2, 3);   // 3-wide rows
        std::vector<sm::PictureRows> pics = {pic(5, 2, 3, r)};
        std::vector<int64_t> pos;
        std::vector<float> rows;
        std::string err;
        CHECK(!gs::seat_image_rows(pics, 2, pos, rows, err), "rows a different width than the model refuse");
        CHECK(err.find("3") != std::string::npos && err.find("2") != std::string::npos &&
                  err.find("wide") != std::string::npos,
              "and name both widths: %s", err.c_str());
        CHECK(pos.empty() && rows.empty(), "a refused seat leaves nothing behind");
    }
    {
        const std::vector<float> r = make_rows(7, 2, 2);
        std::vector<sm::PictureRows> pics = {pic(5, 0, 2, r)};   // a picture with no rows
        std::vector<int64_t> pos;
        std::vector<float> rows;
        std::string err;
        CHECK(!gs::seat_image_rows(pics, 2, pos, rows, err), "a picture that carries no rows refuses");
        CHECK(err.find("no rows") != std::string::npos, "and says so: %s", err.c_str());
    }
    {
        sm::PictureRows p = pic(5, 2, 2, {});   // rows == nullptr
        std::vector<sm::PictureRows> pics = {p};
        std::vector<int64_t> pos;
        std::vector<float> rows;
        std::string err;
        CHECK(!gs::seat_image_rows(pics, 2, pos, rows, err), "a picture whose rows pointer is null refuses");
    }

    // ---- seat_image_rows: a text read (no pictures) seats nothing and clears --------------------------------
    {
        std::vector<sm::PictureRows> pics;
        std::vector<int64_t> pos = {1, 2, 3};   // stale from a previous seat
        std::vector<float> rows = {9, 9, 9, 9, 9, 9};
        std::string err;
        CHECK(gs::seat_image_rows(pics, 2, pos, rows, err), "an empty set seats: %s", err.c_str());
        CHECK(pos.empty() && rows.empty(), "and clears what was there (the engine's empty call clears the last prompt's)");
    }

    std::fprintf(stderr, "%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
