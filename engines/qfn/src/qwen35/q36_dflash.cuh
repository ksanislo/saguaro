// q36_dflash.cuh - the DFlash2 block drafter for Qwen4 on the GPU (CUDA, HIP; sm_61 up: dp4a GEMMs, FP32 attention).
//
// RadixArk/Qwen4-35B-A3B-Dflash2: 5 causal GQA layers of hidden 2048 read the target's hidden states (the mean of the 4
// hyper-connection streams after layers 19, 23, 27, 31, 35) as context and, from the last committed token plus 7 mask
// tokens, propose 7 tokens in one pass; a selector (the target head's top-16 per row, a rank-256 bilinear score with the
// previous pick) walks them left to right.  QFN's DFlash2 kernels (strata/kernels/dflash2.hpp) run the matrices (Q8_0,
// dp4a) and the small steps; the attention here takes any 4k query heads per key head and the causal block.
//
// Per conversation a K / V ring of the context rows (pos % kRing); only committed rows go in, so a rejected draft leaves
// nothing to undo.  Every call runs on the caller's stream (the engine's, on the GPU that holds the head).
#pragma once

#include "q36_dflash_load.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::qwen35::dflash {

/// out[r][col * N + i] (rows `ld` floats apart) = the mean over the hc streams of x[r0 + r][c][i], rows r = 0 .. n - 1.
void tap_mean(const float* x, int r0, int n, int N, int hc, float* out, int64_t ld, int col, cudaStream_t st);

class Drafter {
public:
    static constexpr int kRows = 8, kDrafts = 7, kRing = 2064;

    Drafter() = default;
    ~Drafter();
    Drafter(const Drafter&) = delete;
    Drafter& operator=(const Drafter&) = delete;

    /// config.json + model.safetensors of `dir` to GPU `device` (the matrices as Q8_0); `sessions` conversations' rings.
    bool load(const std::string& dir, int device, int sessions, std::string& err);
    /// The tap staging: `rows` rows (the most one forward hands over).
    bool set_cap(int rows, std::string& err);
    /// The target's head on this GPU (ggml type, blocks; the drafts read its first `rows` rows) and the mask token's
    /// embedding row (device, N floats, copied).
    bool bind(int head_type, const void* head, int64_t rows, const float* mask_row, std::string& err);

    const Config& cfg() const { return c_; }
    int device() const { return dev_; }
    int ntap() const { return (int) c_.taps.size(); }
    int64_t tap_ld() const { return (int64_t) c_.taps.size() * c_.N; }
    /// The tap staging [cap_rows][ntap * N]: a forward's rows land here (tap_mean), push() reads them.
    float* taps() const { return taps_; }
    int cap_rows() const { return cap_; }
    uint64_t vram_bytes() const { return vram_; }

    /// Context rows of session s: `rows` ([n][ntap * N] on this GPU) for positions pos0 .. pos0 + n - 1.
    bool push(int s, const float* rows, int64_t pos0, int n, cudaStream_t st, std::string& err);
    /// Session s holds another conversation now (or none): its ring counts as empty.
    void forget(int s);
    /// The positions session s has context for: [lo, hi).
    int64_t ctx_lo(int s) const { return s < (int) ring_.size() ? ring_[(size_t) s].lo : 0; }
    int64_t ctx_hi(int s) const { return s < (int) ring_.size() ? ring_[(size_t) s].hi : 0; }

    /// One block: `anchor` (the last committed token) at position `pos` of session `sess`; `emb` its embedding row on this
    /// GPU (null: embed() makes it).  The selector's 7 picks and their probabilities among the 16 candidates.
    struct Req {
        int sess = 0;
        int32_t anchor = 0;
        int64_t pos = 0;
        const float* emb = nullptr;
        int32_t drafts[kDrafts] = {};
        float probs[kDrafts] = {};
    };
    using EmbedFn = std::function<void(const int32_t* tok_dev, float* out, cudaStream_t)>;
    EmbedFn embed;
    /// Every request's block, one after the other on `st`; waits for the picks.
    bool draft(Req* reqs, int n, cudaStream_t st, std::string& err);

    /// Tests: the last block's final normed rows (host copy, kRows x N).
    bool debug_rows(std::vector<float>& rows, std::string& err) const;

    // statistics (the engine's INFO / stderr lines)
    long long rounds = 0, pushed = 0;
    double ms_round = 0;

private:
    struct Mat { uint64_t off = 0; int n_out = 0, n_in = 0; };
    struct Ring { std::vector<float*> k, v; int64_t lo = 0, hi = 0; };
    bool block(const Req& r, cudaStream_t st, std::string& err);
    void gemm(std::initializer_list<const Mat*> ms, std::initializer_list<float*> outs, int ncols, const void* xq, const float* xd,
              cudaStream_t st);
    bool ring_of(int s, std::string& err);

    Config c_;
    int dev_ = -1, sess_ = 1, cap_ = 0;
    uint64_t vram_ = 0;
    uint8_t* blob_ = nullptr;   // the Q8_0 matrices, tiled (df2_q8_tile)
    float* f32_ = nullptr;      // norms and conv base kernels
    uint16_t *pred_ = nullptr, *succ_ = nullptr;   // the selector's codebooks (bf16)
    Mat fc_, hp_;
    struct LayerW {
        Mat akp, mkp, q, k, v, o, gate, up, down;
        const float *in_norm, *post_norm, *q_norm, *k_norm, *base_a, *base_m;
    };
    std::vector<LayerW> lw_;
    const float *hidden_norm_ = nullptr, *final_norm_ = nullptr;
    // the target's head
    int head_type_ = -1;
    const void* head_ = nullptr;
    int64_t head_rows_ = 0;
    std::vector<Ring> ring_;
    // buffers
    float* taps_ = nullptr;
    float* mask_ = nullptr;     // [N] the mask token's embedding
    int32_t *d_ipos_ = nullptr; // [8] block positions, [8..15] context positions, [16] anchor token
    float *rt_ctx_ = nullptr, *rt_blk_ = nullptr;
    uint8_t *xqp_ = nullptr, *xq_ = nullptr;
    float* xdp_ = nullptr;
    float *fcy_ = nullptr, *kc_ = nullptr, *vc_ = nullptr, *h_ = nullptr, *xn_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *k_ = nullptr,
          *v_ = nullptr, *qn_ = nullptr, *kb_ = nullptr, *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *fn_ = nullptr,
          *part_ = nullptr, *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr;
    int32_t *toptok_ = nullptr, *out_tok_ = nullptr;
    float* out_prob_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    int32_t* h_out_ = nullptr;  // pinned: per request 8 tokens then 8 probabilities
    int h_out_n_ = 0;
};

}  // namespace strata::qwen35::dflash
