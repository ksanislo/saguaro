// tests/wide_gemv_test.cu - wide_gemv.cuh against a double reference: every row count's kernel, BF16 and F32, output counts
// off the block, guard values behind y; prints the time of one product.
#include "saguaro/kernels/wide_gemv.cuh"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return 77;
    int bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const auto up = [](const void* p, size_t b) { void* d = nullptr; if (cudaMalloc(&d, b) != cudaSuccess || cudaMemcpy(d, p, b, cudaMemcpyHostToDevice) != cudaSuccess) std::exit(2); return d; };
    struct Shape { int in, out; };
    for (const Shape sh : {Shape{2048, 4096}, Shape{4096, 2048}, Shape{96, 37}, Shape{1664, 130}})
        for (const bool bf16 : {true, false}) {
            const size_t nw = (size_t) sh.in * sh.out;
            std::vector<float> w(nw);
            std::vector<uint16_t> b(nw);
            for (size_t i = 0; i < nw; ++i) {
                const float v = 0.02f * g(rng);
                uint32_t u; std::memcpy(&u, &v, 4);
                b[i] = (uint16_t) (u >> 16);
                if (bf16) { u = (uint32_t) b[i] << 16; std::memcpy(&w[i], &u, 4); } else w[i] = v;
            }
            void* const dw = bf16 ? up(b.data(), nw * 2) : up(w.data(), nw * 4);
            for (const int rows : {1, 2, 4, 5, 16, 33, 512}) {
                std::vector<float> x((size_t) rows * sh.in), y((size_t) rows * sh.out + 64, -7.0f);
                for (float& v : x) v = 4.0f * g(rng);
                float* const dx = (float*) up(x.data(), x.size() * 4);
                float* const dy = (float*) up(y.data(), y.size() * 4);
                const auto one = [&] { return maya::kernels::wide_gemv(bf16, dw, dx, dy, sh.in, sh.out, rows, nullptr); };
                if (!one() || cudaDeviceSynchronize() != cudaSuccess) { std::printf("FAIL launch\n"); return 1; }
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < 20; ++k) one();
                cudaDeviceSynchronize();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
                cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
                double e = 0, s = 0;
                for (int r = 0; r < rows; r += rows > 40 ? 73 : 1)
                    for (int o = 0; o < sh.out; ++o) {
                        double d = 0;
                        for (int i = 0; i < sh.in; ++i) d += (double) w[(size_t) o * sh.in + i] * x[(size_t) r * sh.in + i];
                        const double q = y[(size_t) r * sh.out + o] - d;
                        e += q * q, s += d * d;
                    }
                bool ok = std::sqrt(e / s) < 1e-3;
                for (size_t i = (size_t) rows * sh.out; i < y.size(); ++i) ok = ok && y[i] == -7.0f;
                bad += !ok;
                std::printf("%s %s %4d x %4d, %3d rows: error %.1e, %.0f us\n", ok ? "ok  " : "FAIL", bf16 ? "BF16" : "F32 ", sh.out, sh.in, rows, std::sqrt(e / s), us);
                cudaFree(dx), cudaFree(dy);
            }
            cudaFree(dw);
        }
    return bad ? 1 : 0;
}
