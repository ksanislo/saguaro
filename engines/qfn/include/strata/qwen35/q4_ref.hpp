// include/strata/qwen35/q4_ref.hpp - CPU twins of the runtime driver's Qwen4 kernels (src/qwen35/q4_kernels.cuh), for
// tests/core/qwen4_runtime_test.cpp: the QSA cell selection as the kernel computes it (threshold, then whole blocks,
// the last one cut), llama.cpp's rule written out cell by cell (set_input_qsa + top-k over the expanded scores), and
// the hyper-connection mixer / combine.  Header-only, no GPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::qwen35::q4ref {

/// The cells a query at position n_kv - 1 attends to, as k_idx_select picks them: every cell when the complete blocks
/// fit the budget, else the incomplete tail plus the budget's best whole blocks (ties: the lower block) - llama.cpp
/// master's k-pool rule.  Sorted ascending.
inline std::vector<int> select_cells(const std::vector<float>& sc, int n_kv, int R, int topk) {
    std::vector<int> out;
    const int width = std::min(n_kv, topk + R - 1);
    if (n_kv <= width) {
        for (int j = 0; j < n_kv; ++j) out.push_back(j);
        return out;
    }
    const int nb = n_kv / R, tail0 = nb * R, need = topk / R, rem = 0;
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

/// llama.cpp master's rule written as pools: the best whole blocks (ties: the lower block), then the tail.  Sorted.
inline std::vector<int> llama_cells(const std::vector<float>& sc, int n_kv, int R, int topk) {
    // llama.cpp master build_qsa_top_k: top min(n_pool, topk / R) pools by score, their cells, then the tail's cells
    const int nb = n_kv / R, tail0 = nb * R, take = std::min(nb, topk / R);
    std::vector<int> blocks(nb);
    for (int b = 0; b < nb; ++b) blocks[b] = b;
    std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    std::vector<int> idx;
    for (int i = 0; i < take; ++i)
        for (int j = 0; j < R; ++j) idx.push_back(blocks[i] * R + j);
    for (int j = tail0; j < n_kv; ++j) idx.push_back(j);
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


// ---- pictures (the runtime driver's image rows; llama.cpp's mtmd + qwen4exp rules)
/// A picture of n = nx * ny rows (the encoder's grid, row i at x = i % nx, y = i / nx).
struct PicGrid { int64_t n = 0, nx = 0, ny = 0; };
/// A prompt's picture layout: per cell its row in the pictures' rows (or -1: text), its M-RoPE (t, h, w), each picture's
/// first cell, and the rotary offset of the text after the prompt (position = cell + delta).
struct PicLayout {
    std::vector<int32_t> cell_row;
    std::vector<int32_t> mrope;    // [cell][3]
    std::vector<int64_t> start;    // the first cell of each picture
    int32_t delta = 0;
};
/// Lays the pictures over the prompt's runs of `pad` (<|image_pad|>), in order.  llama.cpp's mtmd positions
/// (mtmd_image_tokens_get_decoder_pos, MTMD_POS_TYPE_MROPE): text counts up by one on all three streams; picture cell i
/// at p takes (t, h, w) = (p, p + i / nx, p + i % nx) and the text after it continues at p + max(nx, ny)
/// (mtmd_image_tokens_get_n_pos).  "" or the error.
inline std::string picture_layout(const std::vector<int32_t>& ids, int32_t pad, const std::vector<PicGrid>& pics,
                                  PicLayout& r) {
    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    r.start.clear();
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0, row0 = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != pad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= pics.size()) return "the prompt has more images than the embeddings file";
        const PicGrid& im = pics[k++];
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != pad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        r.start.push_back(i);
        for (int64_t j = 0; j < im.n; ++j) {
            put(i + j, p, p + j / im.nx, p + j % im.nx);
            r.cell_row[(size_t) (i + j)] = (int32_t) (row0 + j);
        }
        row0 += im.n;
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != pics.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == pad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}
/// PLE ids of a chunk at cells c0 .. c0 + T - 1: a picture cell (cell_row >= 0) hashes as `img` (llama.cpp's
/// llm_graph_input_qwen4exp_ple: an embedding row stands in ple.image_token_id).  True when an id changed.
inline bool ple_picture_ids(int32_t* toks, int T, const std::vector<int32_t>& cell_row, int64_t c0, int32_t img) {
    bool any = false;
    for (int j = 0; j < T; ++j) {
        const int64_t c = c0 + j;
        if (c >= 0 && c < (int64_t) cell_row.size() && cell_row[(size_t) c] >= 0 && toks[j] != img) {
            toks[j] = img;
            any = true;
        }
    }
    return any;
}
/// The engine's picture map as one table over the whole context: out[c] = cell_row[c] for the prompt's cells, -1
/// after (a text cell takes no row).  Every engine holds the same table - a chunk of cells c0 .. c0 + T - 1 takes
/// its rows from table + c0 (k_put_rows) - so a split's last GPU, where the MTP block's embedding pass runs, reads
/// exactly the rows the first GPU does.
inline std::vector<int32_t> picture_map(const std::vector<int32_t>& cell_row, int64_t ctx) {
    std::vector<int32_t> out((size_t) ctx, -1);
    for (size_t c = 0; c < cell_row.size() && (int64_t) c < ctx; ++c) out[c] = cell_row[c];
    return out;
}
/// ggml's IMROPE stream of rotary pair `sector` (ggml_mrope_cache_init, is_imrope): 0 t, 1 h, 2 w, 3 e.
inline int imrope_stream(int sector, const int sections[4]) {
    if (sector % 3 == 1 && sector < 3 * sections[1]) return 1;
    if (sector % 3 == 2 && sector < 3 * sections[2]) return 2;
    if (sector % 3 == 0 && sector < 3 * sections[0]) return 0;
    return 3;
}
/// The (t, h, w) the driver rotates cell `cell` at (q4_rpos): its table row while the forward has one, else cell + delta.
inline void rope_pos(int64_t cell, const std::vector<int32_t>* mtab, int32_t delta, int tp[3]) {
    if (mtab) {
        for (int s = 0; s < 3; ++s) tp[s] = (*mtab)[(size_t) cell * 3 + s];
        return;
    }
    tp[0] = tp[1] = tp[2] = (int) (cell + delta);
}
/// llama.cpp's k-pool order of a sequence's cells (kpool_layout: sorted by (position t, cell)); a pooled key is
/// rotated at its first member's (t, y, x).  Returns the cells in that order.
inline std::vector<int64_t> llama_pool_order(const std::vector<int32_t>& t_of_cell) {
    std::vector<std::pair<int32_t, int64_t>> v;
    for (size_t c = 0; c < t_of_cell.size(); ++c) v.emplace_back(t_of_cell[c], (int64_t) c);
    std::sort(v.begin(), v.end());
    std::vector<int64_t> out;
    for (const auto& e : v) out.push_back(e.second);
    return out;
}

}  // namespace strata::qwen35::q4ref
