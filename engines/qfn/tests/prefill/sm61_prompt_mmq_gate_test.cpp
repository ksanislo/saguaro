// Which cards and which products the setting sm61_prompt_mmq takes (saguaro_qfn/prefill/sm61_prompt_mmq.hpp).  Everything
// else must come back as "not mine" and go to mul_mat_q.  No GPU.
#include "saguaro_qfn/prefill/sm61_prompt_mmq.hpp"

#include <cstdio>
#include <initializer_list>

using namespace strata::prefill::mmq;
using namespace strata::prefill::mmq::sm61;

static int failed = 0;
#define CHECK(x) \
    do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failed; } } while (0)

static Product call(int type, int64_t w_rows, int64_t w_cols, int n, int64_t max_rows) {
    Product p;
    p.type = type; p.w_rows = w_rows; p.w_cols = w_cols; p.n = n; p.max_rows = max_rows;
    p.total_rows = n * max_rows; p.ld_dst = w_rows;
    return p;
}
template <class F> static Product with(Product p, F change) { change(p); return p; }

int main() {
    // the card: compute 6.1 and 30 SMs, nothing near it; the version as ggml stores it, 610, which the engine passes on
    CHECK(takes_card(610, 30));
    CHECK(!takes_card(61, 30) && !takes_card(6, 30) && !takes_card(6100, 30));   // written any other way
    CHECK(!takes_card(610, 28));   // GTX 1080 Ti
    CHECK(!takes_card(610, 20));   // GTX 1080
    CHECK(!takes_card(600, 56));   // P100
    CHECK(!takes_card(600, 30) && !takes_card(620, 30) && !takes_card(700, 30) && !takes_card(750, 30));
    CHECK(!takes_card(0, 0));     // the query failed

    // Qwen4's experts, and shapes of no model I know: only the divisibility counts
    CHECK(pick(call(kQ6_K, 1024, 2048, 16, 1000)) == Kernel::Q6_K);
    CHECK(pick(call(kQ6_K, 2048, 512, 16, 1000)) == Kernel::Q6_K);
    CHECK(pick(call(kQ5_K, 1024, 2048, 16, 1000)) == Kernel::Q5_K);
    CHECK(pick(call(kQ4_K, 1024, 2048, 16, 1000)) == Kernel::Q4_K);
    CHECK(pick(call(kQ6_K, 128, 256, 1, 1000)) == Kernel::Q6_K);
    CHECK(pick(call(kQ5_K, 1920, 5120, 3, 1000)) == Kernel::Q5_K);

    // Q8_0: several experts take the wide kernel; one matrix takes the one that needs less time on 30 SMs x 2 blocks
    CHECK(pick(call(kQ8_0, 2048, 512, 16, 1000)) == Kernel::Q8_0_96);
    CHECK(pick(call(kQ8_0, 8192, 2048, 1, 10000)) == Kernel::Q8_0_96);
    CHECK(pick(call(kQ8_0, 512, 2048, 1, 1000)) == Kernel::Q8_0_96);   // 1 round of blocks against 2
    CHECK(pick(call(kQ8_0, 256, 2048, 1, 1000)) == Kernel::Q8_0_64);   // 1 round either way
    CHECK(pick(call(kQ8_0, 512, 2048, 1, 64)) == Kernel::Q8_0_64);

    const Product ok = call(kQ6_K, 1024, 2048, 16, 1000), ok8 = call(kQ8_0, 1024, 2048, 16, 1000);
    // the experts read in place: the K-quants, not Q8_0
    const WeightTab tab;
    CHECK(pick(with(ok, [&](Product& p) { p.tab = &tab; })) == Kernel::Q6_K);
    CHECK(pick(with(ok8, [&](Product& p) { p.tab = &tab; })) == Kernel::None);

    for (const Product& good : {ok, ok8, call(kQ5_K, 1024, 2048, 16, 1000), call(kQ4_K, 1024, 2048, 16, 1000)}) {
        const auto refused = [&](auto change) { return pick(with(good, change)) == Kernel::None; };
        CHECK(pick(good) != Kernel::None);
        CHECK(refused([](Product& p) { p.w_rows = 1024 + 64; }));   // a tile is 128 weight rows (Q8_0) or two of 64
        CHECK(refused([](Product& p) { p.w_cols = 640; }));         // whole blocks of 256 values
        CHECK(refused([](Product& p) { p.n = kGatherGroupMax + 1; }));
        CHECK(refused([](Product& p) { p.n = 0; }));
        CHECK(refused([](Product& p) { p.max_rows = 0; }));
        CHECK(refused([](Product& p) { static const float s = 1; p.y_scale = &s; }));
        for (int other : {2 /* Q4_0 */, 6 /* Q5_0 */, 7 /* Q5_1 */, 21 /* IQ3_S */, -1})
            CHECK(refused([&](Product& p) { p.type = other; }));

        // only where mul_mat_q would take its 64-token tile: of 8, 16 .. 48, 64 it picks the narrowest with the
        // fewest tiles
        for (int64_t rows : {1, 8, 48, 65, 80, 96, 129, 144})
            CHECK(refused([&](Product& p) { p.max_rows = rows; }));
        for (int64_t rows : {49, 64, 97, 128, 1000}) CHECK(!refused([&](Product& p) { p.max_rows = rows; }));
        // opt_rows, the count the tile is chosen for, decides when it is set and smaller than max_rows
        CHECK(refused([](Product& p) { p.opt_rows = 40; }));
        CHECK(!refused([](Product& p) { p.max_rows = 65; p.opt_rows = 64; }));
        CHECK(refused([](Product& p) { p.max_rows = 65; p.opt_rows = 1000; }));
    }

    // the K kernels address their output with 32 bits: one float too many is not theirs (and no reason to stop)
    CHECK(pick(with(ok, [](Product& p) { p.total_rows = 1 << 20; p.ld_dst = 2047; })) == Kernel::Q6_K);
    CHECK(pick(with(ok, [](Product& p) { p.total_rows = 1 << 20; p.ld_dst = 2048; })) == Kernel::None);

    if (failed) std::fprintf(stderr, "%d checks failed\n", failed);
    else std::puts("sm61_prompt_mmq gate: ok");
    return failed ? 1 : 0;
}
