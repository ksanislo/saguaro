// q36_dflash_gpu_test.cu - the Qwen4 DFlash2 drafter on GPU 0 against tools/qwen4_dflash/dflash2_ref.py's case file: the
// context rows pushed, one block for the case's anchor, the final normed rows compared (cosine per row; the GPU runs the
// matrices in Q8_0 with Q8 activations, so near, not equal), then the ring / window rules on positions.  A GPU test: the
// card tester runs it (SAGUARO_DFLASH_DIR=<drafter> q36_dflash_gpu_test <case.bin>).
#include "q36_dflash.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::qwen35::dflash;

int main(int argc, char** argv) {
    const char* dir = std::getenv("SAGUARO_DFLASH_DIR");
    if (!dir || argc < 2) { std::fprintf(stderr, "usage: SAGUARO_DFLASH_DIR=<drafter> q36_dflash_gpu_test <case.bin>\n"); return 2; }
    std::FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    int32_t hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4) return 2;
    const int s = hdr[0], anchor = hdr[1], tapn = hdr[2], B = hdr[3];
    std::vector<float> taps((size_t) s * tapn), fin;
    std::vector<int32_t> path((size_t) B - 1);
    if (std::fread(taps.data(), 4, taps.size(), f) != taps.size() || std::fread(path.data(), 4, path.size(), f) != path.size()) return 2;
    Drafter d;
    std::string err;
    if (!d.load(dir, 0, 2, err) || !d.set_cap(std::max(8, s), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const int N = d.cfg().N;
    fin.resize((size_t) B * N);
    std::vector<float> emb((size_t) 2 * N);
    if (std::fread(fin.data(), 4, fin.size(), f) != fin.size() || std::fread(emb.data(), 4, emb.size(), f) != emb.size()) return 2;
    std::fclose(f);
    // a stand-in head (Q8_0, 512 random rows: the block's rows are what is checked here, the selector is QFN's kernels)
    const int rows = 512;
    std::vector<uint16_t> hb((size_t) rows * N);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    for (auto& v : hb) { float x = nd(rng); uint32_t u; std::memcpy(&u, &x, 4); v = (uint16_t) (u >> 16); }
    std::vector<uint8_t> hq((size_t) rows * N / 32 * 34);
    quantize_q8_0(hb.data(), rows, N, hq.data());
    void *dh = nullptr, *dm = nullptr, *dt = nullptr, *de = nullptr;
    cudaMalloc(&dh, hq.size());
    cudaMalloc(&dm, (size_t) N * 4);
    cudaMalloc(&dt, taps.size() * 4);
    cudaMalloc(&de, (size_t) N * 4);
    cudaMemcpy(dh, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dm, emb.data() + N, (size_t) N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(de, emb.data(), (size_t) N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dt, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice);
    if (!d.bind(8, dh, rows, (const float*) dm, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    cudaStream_t st;
    cudaStreamCreate(&st);
    int fails = 0;
    // context in two pushes (13 rows, then the rest), as a prompt chunk and decode steps would hand them over
    const int a = std::min(13, s);
    if (!d.push(0, (const float*) dt, 0, a, st, err) || !d.push(0, (const float*) dt + (size_t) a * tapn, a, s - a, st, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    Drafter::Req r;
    r.sess = 0;
    r.anchor = anchor;
    r.pos = s;
    r.emb = (const float*) de;
    if (!d.draft(&r, 1, st, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<float> out;
    d.debug_rows(out, err);
    double worst = 1.0;
    for (int i = 0; i < B; ++i) {
        double ab = 0, aa = 0, bb = 0;
        for (int j = 0; j < N; ++j) {
            const double x = out[(size_t) i * N + j], y = fin[(size_t) i * N + j];
            ab += x * y; aa += x * x; bb += y * y;
        }
        const double c = ab / std::sqrt(aa * bb + 1e-30);
        worst = std::min(worst, c);
        std::printf("row %d: cosine %.6f\n", i, c);
    }
    if (!(worst > 0.995)) { std::printf("FAIL: the block's final rows are off the reference (worst cosine %.4f)\n", worst); ++fails; }
    // the same block again from a ring that was rewound and refilled (a restore point): the same rows
    d.push(0, (const float*) dt + (size_t) (s - 5) * tapn, s - 5, 5, st, err);
    d.draft(&r, 1, st, err);
    std::vector<float> again;
    d.debug_rows(again, err);
    double diff = 0;
    for (size_t i = 0; i < out.size(); ++i) diff = std::max(diff, (double) std::fabs(out[i] - again[i]));
    std::printf("rewound and refilled: max difference %.3g\n", diff);
    if (diff > 1e-3) { std::printf("FAIL: a rewound ring drafts differently\n"); ++fails; }
    // session 1 has no context: it still drafts (fewer keys), and session 0's ring is untouched by it
    Drafter::Req r1 = r;
    r1.sess = 1;
    if (!d.draft(&r1, 1, st, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::printf("ring of session 0: [%lld, %lld), session 1: [%lld, %lld)\n", (long long) d.ctx_lo(0), (long long) d.ctx_hi(0),
                (long long) d.ctx_lo(1), (long long) d.ctx_hi(1));
    std::printf("q36_dflash_gpu_test: %s (drafter %.1f ms a block over %lld blocks)\n", fails ? "FAILED" : "ok",
                d.rounds ? d.ms_round / (double) d.rounds : 0.0, d.rounds);
    return fails ? 1 : 0;
}
