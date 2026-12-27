// sm61_batch_gdn's calls in an AMD build: every one must be refused (exit 0).  Compiled by tools/test_sm61_batch_gdn_amd.py
#include "saguaro_qfn/kernels/sm61_batch_gdn.hpp"
int main() {
    namespace bg = strata::kernels::batch_gdn;
    strata::kernels::GdnGroups g; g.n = 2; g.ntok[0] = 5; g.ntok[1] = 1;
    float f = 0;
    if (bg::on() || bg::takes_card(true, true, 6) || bg::takes_window(g.ntok, 2)) return 1;
    if (bg::conv(g, 0, &f, &f, &f, 8192, 32, 1e-6f, nullptr)) return 2;
    if (bg::step(g, &f, 8192, &f, &f, &f, &f, 1e-6f, &f, 16, 32, nullptr)) return 3;
    if (bg::commit(g, 1, 0, &f, 1, &f, 1, &f, &f, 1, 8192, 16, 32, 13, nullptr)) return 4;
    return 0;
}
