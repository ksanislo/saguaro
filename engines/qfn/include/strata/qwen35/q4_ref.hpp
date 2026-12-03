// include/strata/qwen35/q4_ref.hpp - CPU twins of the runtime driver's Qwen4 kernels (src/qwen35/q4_kernels.cuh), for
// tests/core/qwen4_runtime_test.cpp: the QSA cell selection as the kernel computes it (threshold, then whole blocks,
// the last one cut), llama.cpp's rule written out cell by cell (set_input_qsa + top-k over the expanded scores), and
// the hyper-connection mixer / combine.  Header-only, no GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::qwen35::q4ref {

/// The cells a query at position n_kv - 1 attends to, as k_idx_select picks them: every cell when n_kv <= the width
/// (budget + R - 1), else the incomplete tail plus the best whole blocks (ties: the lower block), the last block cut
/// to the remainder (its lowest cells).  `sc[b]` is complete block b's score.  Sorted ascending.
inline std::vector<int> select_cells(const std::vector<float>& sc, int n_kv, int R, int topk) {
    std::vector<int> out;
    const int width = std::min(n_kv, topk + R - 1);
    if (n_kv <= width) {
        for (int j = 0; j < n_kv; ++j) out.push_back(j);
        return out;
    }
    const int nb = n_kv / R, tail0 = nb * R, m = width - (n_kv - tail0), need = (m + R - 1) / R, rem = m % R;
    std::vector<int> order(nb);
    for (int b = 0; b < nb; ++b) order[b] = b;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    for (int i = 0; i < need; ++i) {
        const int b = order[i], n = (i == need - 1 && rem) ? rem : R;
        for (int j = 0; j < n; ++j) out.push_back(b * R + j);
    }
    for (int j = tail0; j < n_kv; ++j) out.push_back(j);
    std::sort(out.begin(), out.end());
    return out;
}

/// llama.cpp's rule, cell by cell (one sequence, text positions = cells): a cell of a complete block scores its block,
/// a tail cell 1e9; the top `width` cells (ties: the lower cell, the order QFN's select kernel keeps).  Sorted.
inline std::vector<int> llama_cells(const std::vector<float>& sc, int n_kv, int R, int topk) {
    const int width = std::min(n_kv, topk + R - 1);
    const int tail0 = (n_kv / R) * R;
    std::vector<float> cell(n_kv);
    for (int j = 0; j < n_kv; ++j) cell[j] = j >= tail0 ? 1e9f : sc[j / R];
    std::vector<int> idx(n_kv);
    for (int j = 0; j < n_kv; ++j) idx[j] = j;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cell[a] > cell[b]; });
    idx.resize(width);
    std::sort(idx.begin(), idx.end());
    return idx;
}

/// One token's hyper-connection mixer (llama.cpp build_hc_mix): X [hc][N], the norm gamma [hc][N], down [lr][hc N],
/// up [hc N][lr], inject [hc][hc N] (row-major, out x in).  Returns the mixed [N]; `inj` gets the [hc] scatter logits.
inline std::vector<float> hc_mix(const std::vector<float>& X, int hc, int N, const std::vector<float>& norm,
                                 const std::vector<float>& down, const std::vector<float>& up,
                                 const std::vector<float>& inject, int lr, float eps, std::vector<float>* inj) {
    const int H = hc * N;
    std::vector<float> xn(H), lo(lr), gate(H), out(N, 0.f);
    for (int c = 0; c < hc; ++c) {
        double s = 0;
        for (int i = 0; i < N; ++i) s += (double) X[c * N + i] * X[c * N + i];
        const float r = 1.0f / std::sqrt((float) (s / N) + eps);
        for (int i = 0; i < N; ++i) xn[c * N + i] = X[c * N + i] * r * norm[c * N + i];
    }
    for (int o = 0; o < lr; ++o) {
        double a = 0;
        for (int i = 0; i < H; ++i) a += (double) down[(size_t) o * H + i] * xn[i];
        const float v = (float) a / (float) hc;
        lo[o] = v / (1.0f + std::exp(-v));
    }
    for (int o = 0; o < H; ++o) {
        double a = 0;
        for (int i = 0; i < lr; ++i) a += (double) up[(size_t) o * lr + i] * lo[i];
        gate[o] = (float) a;
    }
    for (int i = 0; i < N; ++i) {
        float acc = 0.f;
        for (int c = 0; c < hc; ++c) acc += xn[c * N + i] / (1.0f + std::exp(-gate[c * N + i]));
        out[i] = acc / (float) hc;
    }
    if (inj) {
        inj->assign(hc, 0.f);
        for (int c = 0; c < hc; ++c) {
            double a = 0;
            for (int i = 0; i < H; ++i) a += (double) inject[(size_t) c * H + i] * xn[i];
            (*inj)[c] = (float) a;
        }
    }
    return out;
}

/// X[c][i] += blk[i] * 2 sigmoid(inj[c] / hc) (llama.cpp build_hc_combine).
inline void hc_combine(std::vector<float>& X, int hc, int N, const std::vector<float>& blk, const std::vector<float>& inj) {
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + std::exp(-inj[c] / (float) hc));
        for (int i = 0; i < N; ++i) X[c * N + i] += blk[i] * w;
    }
}

/// PLE's table rows for T tokens (llama.cpp llm_graph_input_ple::set_input): token i's n-gram windows over `prev`
/// (the earlier tokens, oldest first) and toks[0..i); an EOS or a missing predecessor cuts the window to EOS (the
/// token's own EOS does not).  out[i * n_heads + h] = mixed_n % vocab[h] + offs[h], h = (n - 2) * per_gram + g.  The
/// engine runs this on the host and the driver's ple_stage calls it; the test checks the cut rules.
inline void ple_rows(const int32_t* toks, int T, const std::vector<int32_t>& prev, int ngram, int per_gram, int64_t eos,
                     const std::vector<uint64_t>& mult, const std::vector<uint64_t>& offs,
                     const std::vector<uint64_t>& vocab, std::vector<int32_t>& out) {
    const int n_heads = (ngram - 1) * per_gram;
    out.assign((size_t) T * n_heads, 0);
    std::vector<int64_t> ctx((size_t) ngram);
    for (int i = 0; i < T; ++i) {
        ctx[0] = toks[i];
        bool cut = false;
        for (int k = 1; k < ngram; ++k) {
            const int64_t j = (int64_t) prev.size() + i - k;   // in prev ++ toks
            int64_t t = -1;
            if (!cut && j >= 0) t = j < (int64_t) prev.size() ? prev[(size_t) j] : toks[j - (int64_t) prev.size()];
            cut = cut || t < 0 || t == eos;
            ctx[(size_t) k] = cut ? eos : t;
        }
        for (int n = 2; n <= ngram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[(size_t) j] * mult[(size_t) j];
            for (int g = 0; g < per_gram; ++g) {
                const int h = (n - 2) * per_gram + g;
                out[(size_t) i * n_heads + h] = (int32_t) (mixed % vocab[(size_t) h] + offs[(size_t) h]);
            }
        }
    }
}

}  // namespace strata::qwen35::q4ref
