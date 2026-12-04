// q36_split.hpp - the --split-gpus layer split balanced by a prompt read's cost (q36_engine.cu plan_split): a pipelined
// read runs every card at once, so the slowest card's part of a chunk sets the read's pace.  A layer's cost is its MACs a
// token - the weights it multiplies (the shared rows, top_k / n_expert of its experts) and, for a full-attention layer,
// its attention at a mid-context depth (the indexer's pooled keys and the selected cells, a MAC there costing att_w of a
// weight MAC: a gather-bound kernel, not a GEMM) - over the card's speed.  Pure C++ (no CUDA): q36_split_test.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q36split {

/// A model's shape as the split's cost model needs it.
struct Shape {
    int L = 0;                         ///< main-model layers
    std::vector<char> attn;            ///< per layer: full attention (else linear / GDN)
    std::vector<double> w_rest;        ///< per layer: non-expert weight parameters (MACs a token)
    std::vector<double> w_ex;          ///< per layer: routed experts' parameters (all experts)
    double share = 0;                  ///< top_k / n_expert
    int64_t n_head = 0, head_dim = 0;  ///< attention
    int64_t idx_heads = 0, idx_dim = 0, idx_block = 1, idx_top_k = 0;   ///< the indexer (0 heads: dense attention)
    double mtp = 0;                    ///< the MTP block's prompt MACs a token (0: none) - on the last card
    double first = 0;                  ///< the first card's extra MACs a token (embedding, PLE)
};

/// The attention MACs a token of a full-attention layer at depth `depth` cells: the indexer over the pooled keys and the
/// selected cells' QK + PV (dense attention: every cell).
inline double attn_macs(const Shape& s, double depth) {
    const double cells = s.idx_heads > 0 ? std::min(depth, (double) s.idx_top_k + (double) s.idx_block) : depth;
    const double idx = s.idx_heads > 0 ? (double) s.idx_heads * (double) s.idx_dim * depth / (double) std::max<int64_t>(1, s.idx_block) : 0.0;
    return 2.0 * (double) s.n_head * (double) s.head_dim * cells + idx;
}

/// Per layer prompt cost (weight-MAC equivalents a token) at depth `depth`, attention MACs weighted by att_w.
inline std::vector<double> layer_costs(const Shape& s, double depth, double att_w) {
    std::vector<double> c((size_t) s.L, 0.0);
    for (int l = 0; l < s.L; ++l)
        c[(size_t) l] = s.w_rest[(size_t) l] + s.share * s.w_ex[(size_t) l] + (s.attn[(size_t) l] ? att_w * attn_macs(s, depth) : 0.0);
    return c;
}

struct Plan {
    std::vector<int> cnt;   ///< layers per card
    double worst = 0;       ///< the slowest card's cost
    int moved = 0;          ///< layers moved off the even split (sum over the boundaries)
    bool ok = false;        ///< false: no split with every card's block fitting
};

/// The split of L layers over n cards that minimizes the slowest card's cost (`stage(d, a, b)`: card d running layers
/// [a, b), its extras and speed included), ties by the fewest layers moved off `even`; only blocks `fits(d, a, b)`
/// allows (VRAM); the first card at least first_min layers.
inline Plan balance(int n, int L, int first_min, const std::vector<int>& even,
                    const std::function<double(int, int, int)>& stage, const std::function<bool(int, int, int)>& fits) {
    const double inf = 1e300;
    std::vector<int> ev((size_t) n + 1, 0);
    for (int k = 0; k < n; ++k) ev[(size_t) k + 1] = ev[(size_t) k] + even[(size_t) k];
    std::vector<std::vector<double>> w((size_t) n + 1, std::vector<double>((size_t) L + 1, inf));
    std::vector<std::vector<int>> mv((size_t) n + 1, std::vector<int>((size_t) L + 1, 0));
    std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
    w[0][0] = 0;
    auto better = [](double c, int m, double bc, int bm) {
        const double tol = 1e-9 * std::max(1.0, std::fabs(bc));
        return c < bc - tol || (c <= bc + tol && m < bm);
    };
    for (int k = 1; k <= n; ++k)
        for (int j = k; j <= L - (n - k); ++j)
            for (int i = k - 1; i < j; ++i) {
                if (w[(size_t) k - 1][(size_t) i] >= inf || (k == 1 && j < first_min)) continue;
                if (!fits(k - 1, i, j)) continue;
                const double c = std::max(w[(size_t) k - 1][(size_t) i], stage(k - 1, i, j));
                const int m = mv[(size_t) k - 1][(size_t) i] + (k < n ? std::abs(j - ev[(size_t) k]) : 0);
                if (better(c, m, w[(size_t) k][(size_t) j], mv[(size_t) k][(size_t) j])) {
                    w[(size_t) k][(size_t) j] = c;
                    mv[(size_t) k][(size_t) j] = m;
                    from[(size_t) k][(size_t) j] = i;
                }
            }
    Plan p;
    if (w[(size_t) n][(size_t) L] >= inf) return p;
    p.cnt.assign((size_t) n, 0);
    for (int k = n, j = L; k > 0; --k) {
        const int i = from[(size_t) k][(size_t) j];
        p.cnt[(size_t) k - 1] = j - i;
        j = i;
    }
    p.worst = w[(size_t) n][(size_t) L];
    p.moved = mv[(size_t) n][(size_t) L];
    p.ok = true;
    return p;
}

/// The even split (the first card at least first_min, taken from the last cards).
inline std::vector<int> even_split(int n, int L, int first_min) {
    std::vector<int> even((size_t) n, 0);
    for (int l = 0; l < L; ++l) ++even[(size_t) (l * n / L)];
    if (even[0] < first_min) {
        int need = first_min - even[0];
        even[0] = first_min;
        for (int d = n - 1; d > 0 && need > 0; --d) {
            const int t = std::min(need, even[(size_t) d] - 1);
            even[(size_t) d] -= t;
            need -= t;
        }
    }
    return even;
}

/// A card's stage cost: its layers' costs, the first card's and the last card's extras, over its speed.
inline double stage_cost(const Shape& s, const std::vector<double>& lc, const std::vector<double>& speed, int n, int d, int a,
                         int b, double att_w, double depth) {
    double c = 0;
    for (int l = a; l < b; ++l) c += lc[(size_t) l];
    if (d == 0) c += s.first;
    if (d == n - 1 && s.mtp > 0) c += s.mtp + att_w * attn_macs(s, depth);   // (the MTP block: one attention layer more)
    return c / std::max(1e-9, speed[(size_t) d]);
}

/// What a card's part is, for the log: "2 attention + MTP + head" style.
inline std::string describe(const Shape& s, int n, int d, int a, int b) {
    int at = 0;
    for (int l = a; l < b; ++l) at += s.attn[(size_t) l] ? 1 : 0;
    std::string r = std::to_string(b - a) + " layers, " + std::to_string(at) + " attention";
    if (d == 0) r += " + embedding/PLE";
    if (d == n - 1) r += std::string(s.mtp > 0 ? " + MTP" : "") + " + head";
    return r;
}

}  // namespace q36split
