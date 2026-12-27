// sm61_hc_fp32_rows's calls in an AMD build: every one must be refused (exit 0).  Compiled by tools/test_sm61_hc_fp32_rows_amd.py
#include "saguaro_qfn/prefill/sm61_hc_fp32_rows.hpp"
int main() {
    namespace hc = strata::prefill::hc_fp32;
    float f = 0; int on = 1; uint16_t w = 0;
    alignas(strata::prefill::Gemm) char room[sizeof(strata::prefill::Gemm)];   // never touched: the stub refuses first
    auto& gemm = reinterpret_cast<strata::prefill::Gemm&>(room);
    if (hc::takes_card(true, true, 61)) return 1;
    if (hc::norm(&f, &f, 1e-6f, &f, &f, 1, nullptr) || hc::norm_rs(&f, &f, 1e-6f, &f, &f, 1, nullptr)) return 2;
    if (hc::write_norm_rs(&f, &f, &f, 4, &f, 1e-6f, &f, &f, 1, nullptr)) return 3;
    if (hc::write_cvec_norm_rs(&f, &f, &f, 4, &f, &f, &on, 0, &f, 1e-6f, &f, &f, 1, nullptr)) return 4;
    if (hc::product(gemm, &f, &w, &f, 1, 1, 1, 1, nullptr)) return 5;
    return 0;
}
