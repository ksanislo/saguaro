// Why the K-quant kernels of sm61_prompt_mmq hold a shared-memory read in its place with inline assembly: left alone,
// the compiler gathers a token group's reads at the front of the loop, and all warps queue for them.  Times the kernel
// both ways, in turns, on one product of Qwen4's shape, and compares the outputs.
//
// A timing depends on the card and on what else runs there, so this is no test and ctest does not know it.  Run it by
// hand, on an idle P40, after a change of compiler or of the kernels:
//     sm61_prompt_mmq_reads_bench
// With CUDA 12.8 on a P40 at 125 W holding saves about 5.5 % for Q6_K, 1.5 % for Q5_K, 3 % for Q4_K.  Where it saves
// nothing in any format, the compiler has learned it and the assembly can go.  Exit 1: the outputs differ.
// Exit 77: no P40.
#include "../../src/prefill/sm61_prompt_mmq.cuh"
#include "../prefill/mul_mat_q_scalar.hpp"

#include "saguaro_qfn/core/mem_route.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

using namespace sm61_test;
using namespace strata::prefill;

static void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T> static T* upload(const std::vector<T>& v) {
    T* p;
    ck(strata::mem_route::routed_cudaMalloc((void**) &p, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

/// Prints what holding the reads saves; false where the outputs differ.
template <int TYPE> static bool compare(const char* name) {
    constexpr int n = 16, tokens = 500, total = n * tokens, rows = 1024, cols = 2048;
    constexpr int launches = 10, rounds = 15;
    std::mt19937 rng(61);
    std::vector<int32_t> bounds, ids;
    for (int z = 0; z <= n; ++z) bounds.push_back(z * tokens);
    for (int r = 0; r < total + 2048; ++r) ids.push_back(r);
    std::vector<float> x((size_t) total * cols);
    std::normal_distribution<float> normal;
    for (float& v : x) v = normal(rng);
    const std::vector<uint8_t> w = random_weights(TYPE, n * rows, cols, false, rng);
    std::vector<float> out[2];
    for (auto& o : out) o.resize((size_t) total * rows);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    mmq::Product p;
    p.type = TYPE; p.w_rows = rows; p.w_cols = cols; p.n = n;
    p.total_rows = total; p.max_rows = tokens; p.ld_dst = rows;
    p.w = upload(w); p.expert_bytes = w.size() / n;
    p.bounds = upload(bounds); p.ids = upload(ids); p.dst = upload(out[0]);
    float* dx = upload(x);
    void* xq;
    ck(strata::mem_route::routed_cudaMalloc(&xq, mmq::q8_bytes(total, cols)), "cudaMalloc");
    mmq::quantize(dx, nullptr, xq, TYPE, cols, cols, total, s);
    p.xq = xq;

    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    std::vector<float> ms[2];
    for (int r = 0; r < 2 * rounds; ++r) {
        const int held = (r + r / 2) % 2;   // 0 1 1 0 0 1 1 0 ...: a clock that drifts falls on both alike
        ck(cudaEventRecord(a, s), "event");
        for (int i = 0; i < launches; ++i) {
            if (held) mmq::sm61::launch_k<TYPE, true>(p, s);
            else mmq::sm61::launch_k<TYPE, false>(p, s);
        }
        ck(cudaGetLastError(), "launch");
        ck(cudaEventRecord(b, s), "event");
        ck(cudaStreamSynchronize(s), "run");
        float t;
        ck(cudaEventElapsedTime(&t, a, b), "time");
        if (r >= 4) ms[held].push_back(t / launches);
        if (r < 2)
            ck(cudaMemcpy(out[held].data(), p.dst, out[held].size() * 4, cudaMemcpyDeviceToHost), "download");
    }
    for (auto& v : ms) std::sort(v.begin(), v.end());
    const float held = ms[1][ms[1].size() / 2], moved = ms[0][ms[0].size() / 2];   // medians
    const bool same = std::memcmp(out[0].data(), out[1].data(), out[0].size() * 4) == 0;
    std::printf("%s: %.3f ms with the reads held, %.3f ms where the compiler puts them: held saves %.1f %%%s\n", name,
                held, moved, 100 * (1 - held / moved), same ? "" : ", OUTPUTS DIFFER");
    for (const void* q : std::initializer_list<const void*>{p.w, p.bounds, p.ids, p.dst, dx, p.xq}) cudaFree((void*) q);
    return same;
}

int main() {
    cudaDeviceProp d{};
    if (cudaGetDeviceProperties(&d, 0) != cudaSuccess || d.major != 6 || d.minor != 1 || d.multiProcessorCount != 30) {
        std::puts("needs a Tesla P40 as the first card: skipped");
        return 77;
    }
    const bool six = compare<mmq::sm61::kQ6_K>("Q6_K"), five = compare<mmq::sm61::kQ5_K>("Q5_K");
    const bool four = compare<mmq::sm61::kQ4_K>("Q4_K");
    return six && five && four ? 0 : 1;
}
