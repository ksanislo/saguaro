// src/kernels/cuda/sm61_batch_attn.cu - the setting sm61_batch_attn (include/saguaro_qfn/kernels/sm61_batch_attn.hpp).
//
// The kernels are attn_p40's, scores_p40's and kv_stream's own bodies, each beside the kernel it shares them with: here a row
// or a block finds its slot's keys, map and K/V in an array of the launch's parameters.  This file holds what is taken.
#include "saguaro_qfn/kernels/sm61_batch_attn.hpp"

#if defined(__HIPCC__)
namespace strata::kernels::batch_attn {
bool on() { return false; }
Refusal refusal(const Slots&, int64_t, const QsaShapes&) { return Refusal::kRows; }
bool scores(const Slots&, const float*, const int32_t*, int64_t, const QsaShapes&, float*, void*) { return false; }
bool fetch(const Slots&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, void*) { return false; }
bool attend(const Slots&, const float*, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, float*, void*) { return false; }
}  // namespace strata::kernels::batch_attn
#else
#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

namespace strata::kernels::batch_attn {

namespace {
bool int8_kv(const Slots& w) {   // by the pools, as attn_kv_mode reads them; every slot alike
    for (int i = 0; i < w.n; ++i) {
        const QsaAttnPools& p = w.pools[i];
        const bool q4 = p.k_q4 != nullptr || p.v_q4 != nullptr;
        if (!takes_kv(q4 ? kKvQ4 : p.k_q != nullptr && p.v_q != nullptr ? kKvInt8 : kKvF16, qsa_idx_fp16()) || p.page_table == nullptr) return false;
    }
    return true;
}
bool rows_ok(const Slots& w) {   // a slot's rows stand together: two groups of one slot would fetch over each other's blocks
    if (!takes_window(w.ntok, w.n)) return false;
    for (int i = 0; i < w.n; ++i)
        for (int j = 0; j < i; ++j)
            if (w.pooled[i] == w.pooled[j] && w.pools[i].page_table == w.pools[j].page_table) return false;
    return true;
}
bool takes(const Slots& w) { return on() && rows_ok(w) && int8_kv(w); }
}  // namespace

bool on() {
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0) {
        const auto& k = ::strata::core::kernel_switches();
        const bool asked = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        per_dev[dev] = takes_card(k.sm61_batch_attn, k.attn_p40, k.scores_p40, asked ? major : 0) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

Refusal refusal(const Slots& w, int64_t cap, const QsaShapes& s) {
    if (!rows_ok(w)) return Refusal::kRows;
    if (!int8_kv(w)) return Refusal::kKv;
    for (int i = 0; i < w.n; ++i)
        if (!takes_blocks(w.map[i].n_slots, w.ntok[i], cap, s.page_size)) return Refusal::kBlocks;
    return Refusal::kNone;
}

bool scores(const Slots& w, const float* q_idx, const int32_t* steps, int64_t max_blocks, const QsaShapes& s, float* out,
            void* stream) {
    if (!takes(w)) return false;
    QsaScoreRows r;
    for (int i = 0; i < w.n; ++i)
        for (int t = 0; t < w.ntok[i]; ++t, ++r.n) { r.pooled[r.n] = w.pooled[i]; r.dead[r.n] = w.dead[i]; }
    return qsa_block_scores_rows_p40(r, q_idx, steps, r.n, max_blocks, s, out, stream);
}

bool fetch(const Slots& w, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, void* stream) {
    if (!takes(w) || refusal(w, cap, s) != Refusal::kNone) return false;
    KvResolveSlot g[kMaxSlots];
    int n = 0;
    for (int i = 0; i < w.n; ++i)
        if (w.map[i].n_slots != 0) g[n++] = {w.map[i], w.pools[i], w.host[i], w.first[i], w.ntok[i]};
    return kv_stream_resolve_slots(g, n, kKvInt8, ids, steps, cap, s, stream);
}

bool attend(const Slots& w, const float* q, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
            float* scratch, float* attn, void* stream) {
    if (!takes(w)) return false;
    QsaAttnPoolsRows r;
    for (int i = 0; i < w.n; ++i)
        for (int t = 0; t < w.ntok[i]; ++t) r.p[r.n++] = w.pools[i];
    return qsa_decode_attn_rows_p40(q, r, ids, steps, cap, s, scratch, attn, r.n, stream);
}

}  // namespace strata::kernels::batch_attn
#endif
