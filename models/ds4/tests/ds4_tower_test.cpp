// models/ds4/tests/ds4_tower_test.cpp - the DS4 family's seat adapter over the engine's vision tower
// (ds4-pictures-144 unit 6; models/ds4/ds4_tower.cpp): the IMG1 reader, the SVE1 records the tower answers, the
// BF16 <-> f32 round trip, a refused picture (and its partial file gone), and the facts the seat reports - all
// against a FAKE span encoder (the fake card: the seated callback Ds4Model seats over Model::encode_image).  The
// tower is pure (no engine, no device), so this is CPU only: no GPU, no engine, as the declaration's test beside.
#include "ds4/ds4_tower.hpp"

#include "saguaro/sched/img1.hpp"   // the host's SVE1 reader: the tower's answer is read back the way the host reads it

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>   // getpid (macOS: nothing else brings it)
#endif

namespace fs = std::filesystem;
using namespace saguaro::model::ds4;

static int g_failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

// A test root under the temp directory (the pack test's pattern), one per process.
static const std::string kRoot =
    (fs::temp_directory_path() / ("ds4_tower_test_" + std::to_string((long) ::getpid()))).string();

static std::string tmp(const std::string& name) { return kRoot + "/" + name; }

// ---- the test geometry: a small tower, the fake encoder answering n_tokens rows of kDim half words ----------

static const int kDim = 8;                 // the engine's embedding width (the span's rows' width)
static const uint64_t kPeak = 123456789;   // the pack's booked loan (vision_room_max of the pack's geometry)
static const int kTokens = 64;             // the pack's tokens a picture carries at most (the geometry's max_tokens)

// The fake span encoder (the fake card).  It answers `n_tokens` rows of `dim` BF16 half words filled with a
// pattern (0x3F80 + i: BF16 values near 1.0, so the f32 rows are ordinary floats), or refuses (`fail`), or
// answers a span that is not a whole number of rows (`bad_size`).  `calls` counts the encodes it ran.
struct FakeEncoder {
    int n_tokens = 4;
    int dim = kDim;
    bool fail = false;
    bool bad_size = false;
    int calls = 0;
    Ds4SpanEncoder seat() {
        return [this](const uint8_t* rgb, int width, int height, std::vector<uint16_t>& span, std::string& err) {
            (void) rgb;
            (void) width;
            (void) height;
            ++calls;
            if (fail) {
                err = "fake: the picture was refused";
                return false;
            }
            const size_t n = bad_size ? (size_t) n_tokens * (size_t) dim + 1 : (size_t) n_tokens * (size_t) dim;
            span.resize(n);
            for (size_t i = 0; i < n; ++i) span[i] = (uint16_t) (0x3F80 + (i & 0x7F));
            return true;
        };
    }
};

// One IMG1 picture record the test writes.
struct Img1Pic {
    int64_t start;
    int width, height;
    std::vector<uint8_t> rgb;   // empty: write the header only (the pixels-less cases)
};

// Write an IMG1 blob: the magic, the count, then each picture's header and (if its rgb is not empty) its pixels.
static bool write_img1(const std::string& path, const std::vector<Img1Pic>& pics) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const int32_t magic = kDs4Img1Magic;
    const int32_t count = (int32_t) pics.size();
    f.write((const char*) &magic, 4);
    f.write((const char*) &count, 4);
    for (const Img1Pic& p : pics) {
        f.write((const char*) &p.start, 8);
        f.write((const char*) &p.width, 4);
        f.write((const char*) &p.height, 4);
        if (!p.rgb.empty()) f.write((const char*) p.rgb.data(), (std::streamsize) p.rgb.size());
    }
    return (bool) f;
}

// Write raw bytes to a file (the malformed-IMG1 cases).
static bool write_raw(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write((const char*) data, (std::streamsize) n);
    return (bool) f;
}

static std::vector<uint8_t> rgb_fill(int w, int h) { return std::vector<uint8_t>((size_t) w * (size_t) h * 3, 0x80); }

// ---- the BF16 <-> f32 pair (the seat's rows round trip; ds4_tower.hpp) --------------------------------------

static void test_bf16() {
    // the widening: BF16 is the f32's high half, so 0x3F80 is 1.0f and 0x4000 is 2.0f
    CHECK(ds4_bf16_to_f32(0x3F80) == 1.0f);
    CHECK(ds4_bf16_to_f32(0x4000) == 2.0f);
    CHECK(ds4_bf16_to_f32(0x0000) == 0.0f);
    CHECK(ds4_bf16_to_f32(0xBF80) == -1.0f);
    // a value that came from BF16 round trips exactly (the seat's rows: the tower widens, the seat narrows)
    const uint16_t safe[] = {0x0000, 0x8000, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x7F80, 0xFF80,
                             0x0001, 0x1234, 0xABCD, 0x7F7F, 0xFF7F, 0x007F};
    for (uint16_t bf : safe) CHECK(ds4_f32_to_bf16(ds4_bf16_to_f32(bf)) == bf);
}

// ---- the IMG1 reader (the family's copy, ds4_tower.hpp) ------------------------------------------------------

static void test_img1_read() {
    // a valid blob: two pictures, pixels included
    {
        const std::string path = tmp("ok.img1");
        std::vector<Img1Pic> pics = {{100, 2, 2, rgb_fill(2, 2)}, {200, 3, 1, rgb_fill(3, 1)}};
        CHECK(write_img1(path, pics));
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(ds4_img1_read(path, out, err));
        CHECK(out.size() == 2);
        if (out.size() == 2) {
            CHECK(out[0].start == 100 && out[0].width == 2 && out[0].height == 2);
            CHECK(out[0].rgb.size() == 2 * 2 * 3);
            CHECK(out[1].start == 200 && out[1].width == 3 && out[1].height == 1);
            CHECK(out[1].rgb.size() == 3 * 1 * 3);
            CHECK(out[0].rgb[0] == 0x80);
        }
        std::remove(path.c_str());
    }
    // not IMG1: short header (empty file)
    {
        const std::string path = tmp("short.img1");
        CHECK(write_raw(path, "", 0));
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        CHECK(!err.empty());
        std::remove(path.c_str());
    }
    // not IMG1: wrong magic
    {
        const std::string path = tmp("magic.img1");
        const int32_t bad = 0x12345678, count = 1;
        CHECK(write_raw(path, &bad, 4));
        {   // append the count so the failure is the magic, not the short header
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write((const char*) &count, 4);
        }
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        CHECK(err.find("magic") != std::string::npos);
        std::remove(path.c_str());
    }
    // not IMG1: a count past the limit (claims 0 pictures)
    {
        const std::string path = tmp("count.img1");
        const int32_t magic = kDs4Img1Magic, count = 0;
        CHECK(write_raw(path, &magic, 4));
        {
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write((const char*) &count, 4);
        }
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        std::remove(path.c_str());
    }
    // not IMG1: a side past the limit (the pixels check comes before the pixels are read, so no big file)
    {
        const std::string path = tmp("side.img1");
        const int32_t magic = kDs4Img1Magic, count = 1;
        const int64_t start = 0;
        const int32_t w = kDs4Img1MaxSide + 1, h = 1;
        CHECK(write_raw(path, &magic, 4));
        {
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write((const char*) &count, 4);
            f.write((const char*) &start, 8);
            f.write((const char*) &w, 4);
            f.write((const char*) &h, 4);
        }
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        std::remove(path.c_str());
    }
    // not IMG1: more pixels than the limit (8192 x 8192 > 4194304; the check precedes the read)
    {
        const std::string path = tmp("pixels.img1");
        const int32_t magic = kDs4Img1Magic, count = 1;
        const int64_t start = 0;
        const int32_t w = kDs4Img1MaxSide, h = kDs4Img1MaxSide;
        CHECK(write_raw(path, &magic, 4));
        {
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write((const char*) &count, 4);
            f.write((const char*) &start, 8);
            f.write((const char*) &w, 4);
            f.write((const char*) &h, 4);
        }
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        std::remove(path.c_str());
    }
    // not IMG1: the pixels are short (the header claims 2x2, the file stops after one byte)
    {
        const std::string path = tmp("trunc.img1");
        const int32_t magic = kDs4Img1Magic, count = 1;
        const int64_t start = 0;
        const int32_t w = 2, h = 2;
        const uint8_t one = 0x80;
        CHECK(write_raw(path, &magic, 4));
        {
            std::ofstream f(path, std::ios::binary | std::ios::app);
            f.write((const char*) &count, 4);
            f.write((const char*) &start, 8);
            f.write((const char*) &w, 4);
            f.write((const char*) &h, 4);
            f.write((const char*) &one, 1);
        }
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(path, out, err));
        std::remove(path.c_str());
    }
    // a file that is not there
    {
        std::vector<Ds4Pic> out;
        std::string err;
        CHECK(!ds4_img1_read(tmp("does-not-exist.img1"), out, err));
        CHECK(!err.empty());
    }
}

// ---- the facts the seat reports (peak_bytes / tokens_per_picture / place / on_gpu / device) ------------------

static void test_facts() {
    FakeEncoder fake;
    Ds4Tower on_card(fake.seat(), kDim, kPeak, kTokens, 0);
    CHECK(on_card.peak_bytes() == kPeak);
    CHECK(on_card.tokens_per_picture() == kTokens);
    CHECK(on_card.on_gpu());
    CHECK(on_card.device() == 0);
    const saguaro::model::vision::PlacePlan plan = on_card.place(saguaro::model::vision::PlaceFacts{});
    CHECK(plan.gpu);            // (the engine's card, no park: a picture the room will not hold is refused)
    CHECK(plan.park_bytes == 0);

    FakeEncoder off;
    Ds4Tower no_card(off.seat(), kDim, kPeak, kTokens, -1);
    CHECK(!no_card.on_gpu());   // (-1: the engine's tower is not on a card this process numbers)
    CHECK(no_card.device() == -1);
}

// ---- one picture: the SVE1 record the tower answers, read back the way the host reads it --------------------

static void test_encode_one() {
    const std::string blob = tmp("one.img1"), out = tmp("one.sve");
    std::vector<Img1Pic> pics = {{42, 2, 2, rgb_fill(2, 2)}};
    CHECK(write_img1(blob, pics));
    FakeEncoder fake;   // n_tokens = 4, dim = kDim
    Ds4Tower tower(fake.seat(), kDim, kPeak, kTokens, 0);
    std::string err;
    CHECK(tower.encode(blob, out, err));
    CHECK(err.empty());
    CHECK(fake.calls == 1);
    // the host's reader: one record, the span's tokens in a row (nx = n_tokens, ny = 1), the rows widened from BF16
    std::vector<saguaro::sched::Sve1Record> recs;
    std::string rerr;
    CHECK(saguaro::sched::sve1_read(out, recs, rerr));
    CHECK(recs.size() == 1);
    if (recs.size() == 1) {
        const saguaro::sched::Sve1Record& r = recs[0];
        CHECK(r.n_tokens == fake.n_tokens);
        CHECK(r.nx == fake.n_tokens);
        CHECK(r.ny == 1);
        CHECK(r.n_embd == kDim);
        CHECK(r.rows.size() == (size_t) fake.n_tokens * (size_t) kDim);
        for (size_t i = 0; i < r.rows.size(); ++i)
            CHECK(r.rows[i] == ds4_bf16_to_f32((uint16_t) (0x3F80 + (i & 0x7F))));
    }
    std::remove(blob.c_str());
    std::remove(out.c_str());
}

// ---- two pictures: one record each, in prompt order ---------------------------------------------------------

static void test_encode_two() {
    const std::string blob = tmp("two.img1"), out = tmp("two.sve");
    std::vector<Img1Pic> pics = {{10, 2, 2, rgb_fill(2, 2)}, {30, 1, 3, rgb_fill(1, 3)}};
    CHECK(write_img1(blob, pics));
    FakeEncoder fake;
    Ds4Tower tower(fake.seat(), kDim, kPeak, kTokens, 0);
    std::string err;
    CHECK(tower.encode(blob, out, err));
    CHECK(fake.calls == 2);
    std::vector<saguaro::sched::Sve1Record> recs;
    std::string rerr;
    CHECK(saguaro::sched::sve1_read(out, recs, rerr));
    CHECK(recs.size() == 2);
    for (const saguaro::sched::Sve1Record& r : recs) {
        CHECK(r.n_tokens == fake.n_tokens);
        CHECK(r.nx == fake.n_tokens);
        CHECK(r.ny == 1);
        CHECK(r.n_embd == kDim);
    }
    std::remove(blob.c_str());
    std::remove(out.c_str());
}

// ---- a refused picture: false, and the partial file gone (the request alone ends) ---------------------------

static void test_encode_refused() {
    const std::string blob = tmp("refused.img1"), out = tmp("refused.sve");
    std::vector<Img1Pic> pics = {{10, 2, 2, rgb_fill(2, 2)}};
    CHECK(write_img1(blob, pics));
    FakeEncoder fake;
    fake.fail = true;
    Ds4Tower tower(fake.seat(), kDim, kPeak, kTokens, 0);
    std::string err;
    CHECK(!tower.encode(blob, out, err));
    CHECK(err.find("refused") != std::string::npos);
    CHECK(!fs::exists(out));   // (the partial file is removed: a refused encode leaves no usable answer)
    std::remove(blob.c_str());
}

// ---- a span that is not a whole number of rows: refused, and the file gone ----------------------------------

static void test_encode_bad_size() {
    const std::string blob = tmp("badsize.img1"), out = tmp("badsize.sve");
    std::vector<Img1Pic> pics = {{10, 2, 2, rgb_fill(2, 2)}};
    CHECK(write_img1(blob, pics));
    FakeEncoder fake;
    fake.bad_size = true;
    Ds4Tower tower(fake.seat(), kDim, kPeak, kTokens, 0);
    std::string err;
    CHECK(!tower.encode(blob, out, err));
    CHECK(!err.empty());
    CHECK(!fs::exists(out));
    std::remove(blob.c_str());
}

// ---- an abandoned encode: false before the file is opened, no usable answer -------------------------------------------------------------------------

static void test_encode_abandon() {
    const std::string blob = tmp("abandon.img1"), out = tmp("abandon.sve");
    std::vector<Img1Pic> pics = {{10, 2, 2, rgb_fill(2, 2)}};
    CHECK(write_img1(blob, pics));
    FakeEncoder fake;
    Ds4Tower tower(fake.seat(), kDim, kPeak, kTokens, 0);
    const std::atomic<bool> abandon{true};
    std::string err;
    CHECK(!tower.encode(blob, out, err, &abandon));
    CHECK(fake.calls == 0);          // (abandoned before the first picture: the encoder never runs)
    CHECK(!fs::exists(out));
    std::remove(blob.c_str());
}

// ---- no encoder seated: refused by name ---------------------------------------------------------------------

static void test_no_encoder() {
    const std::string blob = tmp("noenc.img1"), out = tmp("noenc.sve");
    std::vector<Img1Pic> pics = {{10, 2, 2, rgb_fill(2, 2)}};
    CHECK(write_img1(blob, pics));
    Ds4Tower tower(Ds4SpanEncoder{}, kDim, kPeak, kTokens, 0);   // (the empty function: nothing seated)
    std::string err;
    CHECK(!tower.encode(blob, out, err));
    CHECK(err.find("no encoder") != std::string::npos);
    std::remove(blob.c_str());
}

int main() {
    std::filesystem::create_directories(kRoot);
    test_bf16();
    test_img1_read();
    test_facts();
    test_encode_one();
    test_encode_two();
    test_encode_refused();
    test_encode_bad_size();
    test_encode_abandon();
    test_no_encoder();
    std::error_code ec;
    std::filesystem::remove_all(kRoot, ec);
    if (g_failures != 0) {
        std::fprintf(stderr, "ds4_tower_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ds4_tower_test: ok\n");
    return 0;
}