// pipe_auto_test: `--prefill-pipe auto`'s estimator (include/strata/prefill/pipe_auto.hpp) on synthetic stage-chunk
// timings shaped like real PCs, and the b/a chunk rule it feeds.  Pure, no GPU.
#include "strata/prefill/pipe_auto.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace pa = strata::prefill::pipe_auto;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

namespace {
struct Rig {
    const char* name;
    int stages;
    double b, a, e;    // per stage-chunk: ms, ms a token, ms a token per 1K of depth
    int64_t cap;       // the buffers' chunk (`prompt chunk auto`)
};

// the pipeline's time (ms) for an n-token prompt at depth `pos0` in chunks of c: each chunk's slowest stage once per
// chunk plus the fill / drain of the others - the model pipeline_chunk minimizes, here with the true b, a, e
double pipe_ms(const Rig& g, int64_t n, int64_t pos0, int64_t c) {
    double sum = 0, worst = 0;
    for (int64_t c0 = 0; c0 < n; c0 += c) {
        const double t = std::min(c, n - c0), d = (double) (pos0 + c0) / 1024.0 + t / 2048.0;
        const double s = g.b + g.a * t + g.e * t * d;
        sum += s;
        worst = std::max(worst, s);
    }
    return sum + (g.stages - 1) * worst;
}

// the chunks a `--prefill-pipe 1` run reads (before auto has settled): today's count, evened out on the 256 grid
std::vector<int64_t> even_chunks(int64_t n, int64_t cap) {
    const int64_t k = (n + cap - 1) / cap;
    const int64_t c = k <= 1 ? cap : std::min(cap, (((n + k - 1) / k) + 255) / 256 * 256);
    std::vector<int64_t> out;
    for (int64_t c0 = 0; c0 < n; c0 += c) out.push_back(std::min(c, n - c0));
    return out;
}

// feed `reads` prompt reads of the rig to `est` (agent-like: fresh prompts 600..24K, follow-ups at depth), `slow` of
// the stage-chunks slowed 1.3-2.5x (a decode beside them), the rest +-3 % noise; chunks via `chunker`
template <class Chunker>
void feed(pa::Estimator& est, const Rig& g, int reads, double slow, uint32_t seed, Chunker chunker) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0, 1);
    std::normal_distribution<double> noise(0, 0.03);
    for (int r = 0; r < reads; ++r) {
        const int64_t n = 600 + (int64_t) (u(rng) * 23400);
        const int64_t pos0 = u(rng) < 0.5 ? 0 : (int64_t) (u(rng) * 60000);
        int64_t c0 = 0;
        for (int64_t c : chunker(n, pos0)) {
            for (int s = 0; s < g.stages; ++s) {
                const double d = (pos0 + c0 + 0.5 * c) / 1024.0;
                double ms = (g.b + g.a * c + g.e * c * d) * (1 + noise(rng));
                if (u(rng) < slow) ms *= 1.3 + 1.2 * u(rng);
                if (c >= 512) est.add(s, (double) c, d, ms);
            }
            c0 += c;
        }
        est.read_done();
    }
}

// does the estimate plan as well as the truth?  The true pipeline time of the chunks each picks, worst over prompts
double worst_loss(const Rig& g, const pa::Estimator& est) {
    double worst = 0;
    for (int64_t n : {2048, 4096, 6369, 8192, 12000, 17700, 32768}) {
        for (int64_t pos0 : {0, 40000}) {
            const double d = (pos0 + 0.5 * n) / 1024.0;
            const int64_t truth = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(g.b / (g.a + g.e * d)));
            const int64_t mine = pa::chunk_for_ratio(n, g.cap, g.stages, std::llround(est.ratio_at(d)));
            const double loss = pipe_ms(g, n, pos0, mine) / pipe_ms(g, n, pos0, truth) - 1;
            if (loss > 0.005)
                std::printf("pipe_auto_test:   %s: %lld tokens at %lld: %lld-token chunks, the truth's %lld (+%.2f %%: the "
                            "rule's 3 %% keep-today margin)\n", g.name, (long long) n, (long long) pos0, (long long) mine,
                            (long long) truth, 100 * loss);
            worst = std::max(worst, loss);
        }
    }
    return worst;
}
}  // namespace

int main() {
    char what[256];
    // the b/a rule (moved here from Prefill::pipeline_chunk): the chunks the live 4 x T4 logs show
    expect(pa::chunk_for_ratio(4860, 6144, 4, 1536) == 1792, "4 T4, b/a 1536: a 4860-token read in 1792-token chunks");
    expect(pa::chunk_for_ratio(4096, 6144, 4, 1536) == 2048, "4 T4, b/a 1536: 4096 in 2048");
    expect(pa::chunk_for_ratio(6369, 6144, 4, 1536) == 2304, "4 T4, b/a 1536: 6369 in 2304 (bench/qfn-pipe)");
    expect(pa::chunk_for_ratio(6369, 6144, 4, 6144) == 3328, "4 T4, b/a 6144: 6369 in 3328 (bench/qfn-pipe)");
    {
        const int64_t c = pa::chunk_for_ratio(8192, 8192, 2, 500);
        std::snprintf(what, sizeof what, "2 P40, b/a 500: an 8K read in ~2K chunks as issue #4 saw (got %lld)", (long long) c);
        expect(c >= 1792 && c <= 2048, what);
    }
    expect(pa::chunk_for_ratio(8192, 8192, 1, 500) == 8192, "one stage: nothing to pipeline");

    // the fit: exact data recovers b, a, e
    {
        std::vector<pa::Obs> o;
        for (double c : {512.0, 1024.0, 2048.0, 4096.0, 8192.0, 3000.0})
            for (double d : {1.0, 20.0}) o.push_back({c, d, 150 + 0.3 * c + 0.00135 * c * d});
        const pa::Fit f = pa::fit(o);
        std::snprintf(what, sizeof what, "exact data: b %.2f a %.4f e %.6f", f.b, f.a, f.e);
        expect(f.ok && std::fabs(f.b - 150) < 1 && std::fabs(f.a - 0.3) < 1e-3 && std::fabs(f.e - 0.00135) < 1e-4, what);
    }
    // sizes too alike: no fit (b and a cannot be told apart)
    {
        std::vector<pa::Obs> o;
        for (int i = 0; i < 20; ++i) o.push_back({2048.0 + (i % 3) * 64, 1.0, 150 + 0.3 * 2048});
        expect(!pa::fit(o).ok, "one chunk size: no estimate");
        pa::Estimator est;
        for (const pa::Obs& x : o) est.add(0, x.tokens, x.depth_k, x.ms);
        expect(!est.settled(), "one chunk size: the estimator does not settle (the seed stays)");
    }

    // rigs: issue #4's 2 x P40 (every expert in VRAM; ~150 ms gather a chunk, ~0.3 ms a token, the indexer's growth
    // from its 548K read), and two 4 x T4 shapes whose b/a is the live configs' (1536 Q4, 6144 Q8 - synthetic: the
    // live numbers came from a chunk sweep, not from per-chunk timings)
    // issue #4's measured sweep (2 x P40, Qwen4 Q8_0, every expert in VRAM; an ~8K read at each pipe through
    // strata_tune): the pipeline model k b + n a + (S - 1)(b + a C) fitted to the 1-chunk (678 tok/s) and 2-chunk
    // (883) reads gives b 147 ms (his timers: the gather ~150 ms a chunk) and a 0.719 ms a token a card - and then
    // predicts the other three within 4 %.  Its b/a is ~205: what auto would settle at on his box.
    {
        const double b = (12288.0 * 8192 / 678 * 1000 / 16384 - 8192.0 / 883 * 1000) / (12288.0 * 2 / 16384 - 3);
        const double a = (8192.0 / 678 * 1000 - 2 * b) / 16384;
        struct { int64_t c; double tok_s; } sweep[] = {{2048, 984}, {2304, 982}, {2816, 960}, {4096, 883}, {8192, 678}};
        const Rig p40{"2 x P40 (sweep fit)", 2, b, a, 0.0, 8192};
        double worst = 0;
        for (const auto& x : sweep) {
            const double pred = 8192.0 / pipe_ms(p40, 8192, 0, x.c) * 1000;
            worst = std::max(worst, std::fabs(pred / x.tok_s - 1));
            std::printf("pipe_auto_test: issue #4 sweep: %lld-token chunks measured %4.0f tok/s, the model %4.0f\n",
                        (long long) x.c, x.tok_s, pred);
        }
        std::snprintf(what, sizeof what, "issue #4: b %.0f ms a %.3f ms (b/a %.0f) reproduce his sweep within 4 %% (%.1f %%)",
                      b, a, b / a, 100 * worst);
        expect(b > 120 && b < 180 && worst < 0.04, what);
        // what the rule plans with that b/a for an 8K read, and how it compares with his best measured (984 tok/s)
        const int64_t c = pa::chunk_for_ratio(8192, 8192, 2, std::llround(b / a));
        const double pred = 8192.0 / pipe_ms(p40, 8192, 0, c) * 1000;
        std::printf("pipe_auto_test: issue #4: b/a %.0f plans an 8K read in %lld-token chunks, the model %.0f tok/s "
                    "(his best, --prefill-pipe 500: 984 measured)\n", b / a, (long long) c, pred);
        expect(c >= 1024 && c <= 2048, "issue #4: the measured b/a plans 1K-2K chunks for an 8K read");
    }

    const Rig rigs[] = {
        {"2 x P40 (issue #4)", 2, 150.0, 0.30, 0.00135, 8192},
        {"2 x P40 (sweep fit)", 2, 147.0, 0.719, 0.00135, 8192},
        {"4 x T4, Q4-like", 4, 96.0, 0.0625, 0.0004, 6144},
        {"4 x T4, Q8-like", 4, 400.0, 0.065, 0.0004, 6144},
    };
    for (const Rig& g : rigs) {
        pa::Estimator est;
        int reads = 0;
        while (!est.settled() && reads < 200) {
            feed(est, g, 1, 0.10, 1000 + reads, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            ++reads;
        }
        const double truth = g.b / g.a;
        std::snprintf(what, sizeof what, "%s: settles within 30 reads of pipe 1 (took %d)", g.name, reads);
        expect(est.settled() && reads <= 30, what);
        // more reads, now in the chunks the estimate plans (the engine's own loop)
        feed(est, g, 60, 0.10, 7, [&](int64_t n, int64_t pos0) {
            const int64_t c = pa::chunk_for_ratio(n, g.cap, g.stages,
                                                  std::llround(est.ratio_at((pos0 + 0.5 * n) / 1024.0)));
            std::vector<int64_t> out;
            for (int64_t c0 = 0; c0 < n; c0 += c) out.push_back(std::min(c, n - c0));
            return out;
        });
        double r0 = 0, eps = 0;
        est.combined(r0, eps);
        const double loss = worst_loss(g, est);
        std::printf("pipe_auto_test: %-20s true b/a %6.0f  fitted %6.0f (%+5.1f %%)  in force %6.0f  depth term %.4f "
                    "(true %.4f)  worst plan loss %.2f %%  (%lld chunks, %lld reads)\n",
                    g.name, truth, r0, 100 * (r0 / truth - 1), est.r0(), eps, g.e / g.a, 100 * loss,
                    (long long) est.observations(), (long long) est.reads());
        std::snprintf(what, sizeof what, "%s: fitted b/a %.0f within 15 %% of %.0f", g.name, r0, truth);
        expect(std::fabs(r0 / truth - 1) < 0.15, what);
        std::snprintf(what, sizeof what, "%s: b/a in force %.0f within 15 %% of %.0f", g.name, est.r0(), truth);
        expect(std::fabs(est.r0() / truth - 1) < 0.15, what);
        // (pipeline_chunk keeps today's chunks unless a plan is 3 % better: an estimate a hair off near that edge
        //  may keep them where the truth would not, which costs up to that margin, no more)
        std::snprintf(what, sizeof what, "%s: the planned chunks cost at most 4 %% over the truth's (%.2f %%)", g.name,
                      100 * loss);
        expect(loss < 0.04, what);
    }

    // a saved value: in force at once, then the EWMA walks it to this PC's (saved 1536 on a P40 pair: ~500)
    {
        const Rig& g = rigs[0];
        pa::Estimator est;
        est.load(1536, 0);
        expect(est.settled() && std::fabs(est.r0() - 1536) < 1e-9, "a saved value is in force from the start");
        int moves = 0, reads = 0;
        double last = est.r0();
        for (; reads < 60 && std::fabs(est.r0() / 500 - 1) > 0.2; ++reads) {
            feed(est, g, 1, 0.05, 50 + reads, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            if (est.r0() != last) { ++moves; last = est.r0(); }
        }
        std::snprintf(what, sizeof what, "saved 1536 on a P40 pair: within 20 %% of 500 after %d reads, %d moves (now %.0f)",
                      reads, moves, est.r0());
        expect(std::fabs(est.r0() / 500 - 1) <= 0.2 && reads <= 40, what);
        std::printf("pipe_auto_test: saved 1536 -> %.0f after %d reads in %d moves of the value in force\n", est.r0(),
                    reads, moves);
        // steady state (converged): the value in force holds still on noise - a prompt's chunks do not wobble
        feed(est, g, 40, 0.10, 600, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
        double held = est.r0();
        int moved = 0;
        for (int i = 0; i < 60; ++i) {
            feed(est, g, 1, 0.10, 900 + i, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
            if (est.r0() != held) { ++moved; held = est.r0(); }
        }
        std::snprintf(what, sizeof what, "steady state: the value in force moved %d times in 60 reads (now %.0f)", moved,
                      est.r0());
        expect(moved <= 1 && std::fabs(est.r0() / 500 - 1) < 0.15, what);
    }
    // heavy interference: 30 % of the chunks slowed by a decode beside them
    {
        const Rig& g = rigs[0];
        pa::Estimator est;
        feed(est, g, 80, 0.30, 4242, [&](int64_t n, int64_t) { return even_chunks(n, g.cap); });
        std::snprintf(what, sizeof what, "30 %% of chunks slowed: b/a %.0f within 20 %% of 500", est.r0());
        expect(est.settled() && std::fabs(est.r0() / 500 - 1) < 0.2, what);
    }

    if (g_fail) { std::fprintf(stderr, "pipe_auto_test: %d failure(s)\n", g_fail); return 1; }
    std::printf("pipe_auto_test: OK\n");
    return 0;
}
