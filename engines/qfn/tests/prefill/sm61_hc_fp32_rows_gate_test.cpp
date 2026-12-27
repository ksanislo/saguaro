// sm61_hc_fp32_rows: which cards and chunks it takes, and when it stands down for the expert cache
// (saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp).  Header-only, no GPU.  Built twice: as the CUDA build sees the rules, and with
// SAGUARO_USE_HIP, where no card is taken.  The same questions are then put to rules with one mistake each; a mistake the
// questions miss fails the test too.
#include "saguaro_qfn/core/expert_cache.hpp"
#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>

namespace hc = strata::prefill::hc_fp32;
constexpr int64_t MiB = 1 << 20, GiB = 1 << 30, D = 8192;

struct Rules {
    std::function<bool(bool, bool, int)> card;
    std::function<bool(int64_t, int64_t, int64_t, int64_t, bool)> chunk;
    std::function<int64_t(int64_t, int64_t)> bytes;
    std::function<int64_t(const hc::Room&, int64_t)> slots;
    std::function<bool(const hc::Room&, int64_t)> fits;
};

// the engine's own sizing (generate.cpp's auto cache): what is left in whole slots, capped
static int64_t engine_slots(const hc::Room& r, int64_t taken) {
    const int64_t s = (r.free_b - taken - r.keep_b) / r.slot_b;
    return s < 0 ? 0 : s > r.cap ? r.cap : s;
}

[[maybe_unused]] static int wrong(const Rules& u, bool say) {
    int bad = 0;
    auto want = [&](bool ok, const char* what) { if (!ok) { ++bad; if (say) std::printf("FAIL %s\n", what); } };
    // Gemm::bf16's rule for its FP32 path (bf16_path() == 2, SAGUARO_PRE75_BUILD)
    want(u.card(true, true, 61), "a P40, the setting on");
    want(u.card(true, true, 60), "a P100, the setting on");
    want(!u.card(false, true, 61), "the setting off");
    want(!u.card(true, false, 61), "a build without the Pascal path");
    for (int cc : {-1, 0, 70, 72, 75, 80, 86, 89, 90, 120}) want(!u.card(true, true, cc), "a card with another BF16 path, or none known");
    for (int64_t T : {1, 300, 4096, 8192}) want(u.chunk(T, 8192, D, D, false), "a chunk up to the buffer's rows");
    want(!u.chunk(8193, 8192, D, D, false), "a chunk of one row more than the buffer");
    want(!u.chunk(0, 8192, D, D, false), "no rows");
    want(!u.chunk(4096, 0, D, D, false), "no buffer");
    want(!u.chunk(4096, 8192, D, D + 64, false), "padded rows");
    want(!u.chunk(4096, 8192, D, D, true), "a BF16X2 low part");
    want(u.bytes(8192, D) == 256 * MiB, "8192 rows of 8192 values are 256 MiB");
    want(u.bytes(1024, 10240) == 40 * MiB, "1024 rows of 10240 values are 40 MiB");
    // the expert cache.  Sizes of the two-P40 split: 2.58 MB a slot, 22 x 256 and 18 x 256 experts
    const int64_t slot = 2580480, extra = 256 * MiB;
    const hc::Room p40{19 * GiB + 800 * MiB, 1 * GiB, slot, 5632};        // every expert resident, gigabytes to spare
    want(u.fits(p40, extra), "every expert resident and room to spare");
    const hc::Room full{12 * GiB, 1 * GiB, slot, 5632};                    // fewer slots than experts: each byte is a slot's
    want(!u.fits(full, extra), "a cache below every expert");
    want(u.slots(p40, 0) == 5632 && u.slots(p40, extra) == 5632, "the slot count of a capped cache");
    want(u.slots(full, 0) == engine_slots(full, 0), "the slot count of a full card");
    const int64_t edge = 1 * GiB + 5632 * slot;                            // exactly every expert
    want(u.fits({edge + extra, 1 * GiB, slot, 5632}, extra), "exactly the buffer to spare");
    want(!u.fits({edge + extra - 1, 1 * GiB, slot, 5632}, extra), "one byte short of the buffer");
    want(!u.fits({edge, 1 * GiB, slot, 5632}, extra), "nothing to spare");
    want(!u.fits({512 * MiB, 1 * GiB, slot, 5632}, extra), "less than the reserve is free");
    // the rule in one sentence, over a sweep: taken exactly when the engine's own sizing gives the same count and has the bytes
    int64_t taken = 0, off = 0;
    bool same = true;
    for (int64_t f = 0; f <= 24 * GiB; f += 37 * MiB)
        for (int64_t cap : {(int64_t) 4608, (int64_t) 5632, (int64_t) 10240}) {
            const hc::Room r{f, 1 * GiB, slot, cap};
            const bool should = engine_slots(r, 0) == engine_slots(r, extra) && f - extra >= r.keep_b;
            same = same && u.fits(r, extra) == should;
            (should ? taken : off) += 1;
        }
    want(same && taken > 50 && off > 50, "the slot count is unchanged wherever it is taken, and it is taken wherever it can be");
    return bad;
}

int main() {
#if defined(SAGUARO_USE_HIP)
    bool taken = false;   // in an AMD build only the card is asked: it is never taken
    for (int cc : {0, 60, 61, 70, 90}) taken = taken || hc::takes_card(true, true, cc);
    std::printf("sm61_hc_fp32_rows_gate_test (AMD): %s\n", taken ? "FAIL" : "OK");
    return taken;
#else
    const int bad = wrong({hc::takes_card, hc::takes_chunk, hc::buffer_bytes, hc::slots, hc::fits}, true);
    int missed = 0;
    const Rules right{[](bool s, bool b, int cc) { return s && b && cc > 0 && cc < 70; },
                      [](int64_t T, int64_t rows, int64_t d, int64_t ldx, bool lo) { return T > 0 && T <= rows && ldx == d && !lo; },
                      [](int64_t rows, int64_t d) { return rows * d * 4; }, engine_slots,
                      [](const hc::Room& r, int64_t x) { return r.free_b - x >= r.keep_b && engine_slots(r, x) == engine_slots(r, 0); }};
    if (wrong(right, true)) { std::printf("FAIL the questions refuse a right rule\n"); ++missed; }
    auto with = [&](auto change) { Rules r = right; change(r); return r; };
    struct { const char* what; Rules r; } mistakes[] = {
        {"asks only whether the bytes are free", with([](Rules& r) { r.fits = [](const hc::Room& m, int64_t x) { return m.free_b >= x; }; })},
        {"asks only whether the bytes are free beside the reserve", with([](Rules& r) { r.fits = [](const hc::Room& m, int64_t x) { return m.free_b - m.keep_b >= x; }; })},
        {"takes the buffer from the reserve", with([](Rules& r) { r.fits = [](const hc::Room& m, int64_t x) { return engine_slots(m, 0) == m.cap && m.free_b - m.cap * m.slot_b >= x; }; })},
        {"gives up one slot", with([](Rules& r) { r.fits = [](const hc::Room& m, int64_t x) { return m.free_b - x >= m.keep_b && engine_slots(m, x) + 1 >= engine_slots(m, 0); }; })},
        {"always stands down", with([](Rules& r) { r.fits = [](const hc::Room&, int64_t) { return false; }; })},
        {"counts slots without the cap", with([](Rules& r) { r.slots = [](const hc::Room& m, int64_t x) { return (m.free_b - x - m.keep_b) / m.slot_b; }; })},
        {"sizes the buffer as BF16", with([](Rules& r) { r.bytes = [](int64_t n, int64_t d) { return n * d * 2; }; })},
        {"writes one row past the buffer", with([](Rules& r) { r.chunk = [](int64_t T, int64_t rows, int64_t d, int64_t ldx, bool lo) { return T > 0 && T <= rows + 1 && ldx == d && !lo; }; })},
        {"takes padded rows", with([](Rules& r) { r.chunk = [](int64_t T, int64_t rows, int64_t, int64_t, bool lo) { return T > 0 && T <= rows && !lo; }; })},
        {"drops the low part", with([](Rules& r) { r.chunk = [](int64_t T, int64_t rows, int64_t d, int64_t ldx, bool) { return T > 0 && T <= rows && ldx == d; }; })},
        {"takes Turing", with([](Rules& r) { r.card = [](bool s, bool b, int cc) { return s && b && cc > 0 && cc < 80; }; })},
        {"takes a card it could not ask", with([](Rules& r) { r.card = [](bool s, bool b, int cc) { return s && b && cc < 70; }; })},
        {"ignores its own setting", with([](Rules& r) { r.card = [](bool, bool b, int cc) { return b && cc > 0 && cc < 70; }; })},
    };
    for (const auto& m : mistakes) {
        const int n = wrong(m.r, false);
        std::printf("a rule that %s: %s\n", m.what, n ? "caught" : "MISSED");
        missed += n == 0;
    }
    std::printf("sm61_hc_fp32_rows_gate_test: %s (%d wrong answers, %d mistakes missed)\n", bad || missed ? "FAIL" : "OK", bad, missed);
    return bad || missed;
#endif
}
