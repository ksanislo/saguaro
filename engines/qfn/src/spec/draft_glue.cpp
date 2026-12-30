// src/spec/draft_glue.cpp - see include/saguaro_qfn/spec/draft_glue.hpp (P4 item 1's first unit: the spec/ slice moved
// verbatim out of engines/qfn/src/program/generate.cpp's file scope).
// qfn-drafts-145 (S6): df2_vram_note's implementation left this TU for the family seat (models/qfn/qfn_draft_glue.cpp -
// the host's --draft dflash2 failure path is the host's only strata::spec call, and spec/* stays compiled for the old
// program only until S10); the declaration stays in the header.  What remains is the old program's lookup-chain glue.
#include "saguaro_qfn/spec/draft_glue.hpp"

#include "saguaro_qfn/spec/draft_source.hpp"   // extra_draft_sources()'s registry

#include <algorithm>
#include <vector>

namespace strata::spec {

int chain_tail(const SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail) {
    const std::vector<int32_t>& h = sfx.history();
    const int keep = std::max(0, std::min((int) h.size(), 64 - n_pending));
    tail.assign(h.end() - keep, h.end());
    tail.insert(tail.end(), pending, pending + n_pending);
    return (int) tail.size();
}

void extra_sources_reset() {
    for (auto& src : strata::spec::extra_draft_sources()) src->reset();
}
void extra_sources_append(const int32_t* t, size_t n) {
    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);
}

}  // namespace strata::spec