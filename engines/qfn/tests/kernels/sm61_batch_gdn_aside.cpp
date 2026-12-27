// sm61_batch_gdn steps aside while one of the switches that pick other recurrence kernels is in use: SAGUARO_GDN_SPLIT=1,
// SAGUARO_GDN_COMMIT_SPLIT=0, SAGUARO_DBG_GDN=1.  One process asks one question, because every answer is kept from its first
// use.  Compiled by tools/test_sm61_batch_gdn_aside.py with the host code of sm61_batch_gdn.cu and verify_kernels.cu itself
// (a kernel launch only counts); no card and no CUDA needed.
//
//   sm61_batch_gdn_aside WHEN taken|aside [NAME VALUE]      exit 0: as said; 1: not; 2: the test itself is wrong
//
// WHEN the switch gets its value (the engine sets some of its own switches after main has begun):
//   start          it is in the environment the process was given (NAME is not set here)
//   main           set in main, before anything asked: a value read before main misses it
//   after-stock    set after today's launches have run: a value they keep for themselves must not answer for this one
//   after-first    set after the first window: the answer stays what it was, as it is for every switch here
//   stock          the same for today's commit over all layers: set after sm61_batch_gdn asked, before the first commit
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace k = strata::kernels;
namespace bg = strata::kernels::batch_gdn;

int g_launches = 0;   // the stand-in for a kernel launch adds one

namespace {

constexpr int S = 128, HK = 16, HV = 32, C = S * (2 * HK + HV);
float f[4];   // no kernel runs, so nothing is read or written through these
int32_t keep = 1;

// -1 refused with nothing launched, n > 0 taken with n launches, 0 anything else
template <class F> int run(F call) {
    g_launches = 0;
    const bool took = call();
    return took ? g_launches : g_launches ? 0 : -1;
}
k::GdnGroups two_slots() {
    k::GdnGroups g;
    g.n = 2;
    for (int i = 0; i < 2; ++i) { g.state[i] = f; g.keep[i] = &keep; g.first[i] = i; g.ntok[i] = 1; }
    return g;
}
/// 1: all three functions took the window, 0: all three refused it, -1: they disagree (or launched and said no)
int recurrence() {
    const k::GdnGroups g = two_slots();
    const int c = run([&] { return bg::conv(g, 0, f, f, f, C, 2 * HK, 1e-6f, nullptr); });
    const int s = run([&] { return bg::step(g, f, C, f, f, f, f, 1e-6f, f, HK, HV, nullptr); });
    const int m = run([&] { return bg::commit(g, 0, 0, f, 0, f, 0, f, f, 0, C, HK, HV, 3, nullptr); });
    const bool on = bg::on();
    return on && c == 1 && s == 1 && m == 2 ? 1 : !on && c == -1 && s == -1 && m == -1 ? 0 : -1;
}
int stock_commit() {   // 1: today's commit over all layers was launched, 0: refused
    const int m = run([&] { return k::gdn_commit_layers(f, 0, 0, f, 0, f, 0, f, f, 0, C, HK, HV, 1, 3, &keep, nullptr); });
    return m == 2 ? 1 : m == -1 ? 0 : -1;
}
void stock_steps() {   // today's launches of a window and of a commit, so that each has read its switches
    k::gdn_step_norm_multi(f, f, C, f, f, f, f, 1e-6f, f, HK, HV, 1, nullptr, nullptr);
    k::gdn_step_norm_multi(f, f, C, f, f, f, f, 1e-6f, f, HK, HV, 2, &keep, nullptr, 2);
}
bool is(const char* got, const char* a) { return std::strcmp(got, a) == 0; }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) return 2;
    const char* when = argv[1];
    const int want = is(argv[2], "taken") ? 1 : is(argv[2], "aside") ? 0 : 2;
    const auto set = [&] { if (argc == 5) setenv(argv[3], argv[4], 1); };
    auto sw = strata::core::kernel_switches();
    sw.sm61_batch_gdn = sw.gdn_p40 = true;
    strata::core::publish_kernel_switches(sw);

    int got = 2;
    if (is(when, "start")) got = recurrence();
    else if (is(when, "main")) { set(); got = recurrence(); }
    else if (is(when, "after-stock")) {
        if (stock_commit() != 1) return 2;
        stock_steps();
        set();
        got = recurrence();
    } else if (is(when, "after-first")) {
        const int first = recurrence();
        set();
        got = recurrence() == first ? first : -1;
    } else if (is(when, "stock")) {
        const bool taken = recurrence() == 1;
        set();
        got = taken ? stock_commit() : -1;
    } else return 2;
    std::printf("%s: %s\n", when, got == 1 ? "taken" : got == 0 ? "stepped aside" : "neither (the functions disagree, or the answer changed)");
    return want == 2 || got == 2 ? 2 : got == want ? 0 : 1;
}
