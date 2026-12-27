// src/prefill/sm61_hc_fp32_rows.cu - the setting sm61_hc_fp32_rows (include/saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp).
//
// No kernel of its own: the writers are kernels.cu's with their FP32 image, the product is Gemm::bf16 without X's
// conversion.  The AMD build keeps the stubs at the end.
#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"

#if !defined(__HIPCC__)
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/prefill/kernels.hpp"

#include <cuda_runtime.h>

namespace strata::prefill::hc_fp32 {
namespace {
constexpr int kFp32 = 2;   // kernels.hpp's f16img, Gemm::bf16's x_f16
uint16_t* rows(float* p) { return reinterpret_cast<uint16_t*>(p); }
}  // namespace

bool on() {
#if defined(SAGUARO_PRE75_BUILD)
    constexpr bool pre75 = true;
#else
    constexpr bool pre75 = false;
#endif
    const bool asked = strata::core::kernel_switches().sm61_hc_fp32_rows;
    if (!asked || !pre75) return false;
    static thread_local int dev = -1, cc = 0;
    int d = 0, major = 0, minor = 0;
    if (cudaGetDevice(&d) != cudaSuccess) return false;
    if (d != dev) {
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess;
        cc = ok ? 10 * major + minor : 0;
        dev = d;
    }
    return takes_card(asked, pre75, cc);
}

bool norm(const float* R, const float* w_norm, float eps, float* xn, float* xn32, int64_t T, void* stream) {
    if (!on()) return false;
    gr_norm(R, w_norm, eps, xn, rows(xn32), T, stream, nullptr, kFp32);
    return true;
}
bool norm_rs(const float* R, const float* w_norm, float eps, float* rs, float* xn32, int64_t T, void* stream) {
    if (!on()) return false;
    gr_norm_rs(R, w_norm, eps, rs, rows(xn32), T, stream, nullptr, 0, kFp32);
    return true;
}
bool write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs,
                   float* xn32, int64_t T, void* stream) {
    if (!on()) return false;
    gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, rows(xn32), T, stream, nullptr, 0, kFp32);
    return true;
}
bool write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l, const float* s_l,
                        const int* on_req, int mode, const float* w_norm_next, float eps, float* rs, float* xn32, int64_t T,
                        void* stream) {
    if (!on()) return false;
    gr_write_cvec_norm_rs(R, bo, inj, inj_ld, v_l, s_l, on_req, mode, w_norm_next, eps, rs, rows(xn32), T, stream, nullptr, 0,
                          kFp32);
    return true;
}
bool product(Gemm& gemm, const float* xn32, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, void*) {
    if (!on() || !gemm.bf16_widens_x()) return false;
    gemm.bf16(reinterpret_cast<const uint16_t*>(xn32), W, Y, T, N, K, ldy, 0.0f, 0, kFp32);
    return true;
}
}  // namespace strata::prefill::hc_fp32
#else
namespace strata::prefill::hc_fp32 {
bool on() { return false; }
bool norm(const float*, const float*, float, float*, float*, int64_t, void*) { return false; }
bool norm_rs(const float*, const float*, float, float*, float*, int64_t, void*) { return false; }
bool write_norm_rs(float*, const float*, const float*, int64_t, const float*, float, float*, float*, int64_t, void*) { return false; }
bool write_cvec_norm_rs(float*, const float*, const float*, int64_t, const float*, const float*, const int*, int, const float*, float,
                        float*, float*, int64_t, void*) { return false; }
bool product(Gemm&, const float*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, void*) { return false; }
}  // namespace strata::prefill::hc_fp32
#endif
