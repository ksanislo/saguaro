// sm61_batch_attn's calls in an AMD build: every one must be refused (exit 0).  Compiled by tools/test_sm61_batch_attn_amd.py
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"
int main() {
    namespace ba = strata::kernels::batch_attn;
    ba::Slots w; w.n = 2; w.ntok[0] = 5; w.first[1] = 5; w.ntok[1] = 1;
    strata::kernels::QsaShapes s = {}; s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 4;
    float f = 0; int i = 0;
    if (ba::on() || ba::takes_card(true, true, true, 6) || ba::takes_window(w.ntok, 2) || ba::takes_kv(1, false)) return 1;
    if (ba::scores(w, &f, &i, 1, s, &f, nullptr)) return 2;
    if (ba::fetch(w, &i, &i, 1, s, nullptr)) return 3;
    if (ba::attend(w, &f, &i, &i, 1, s, &f, &f, nullptr)) return 4;
    return 0;
}
