// models/nemochonk/model/nc_ops_gpu.cu - the Model's composite ops on a card (nc_ops.hpp), CUDA and HIP from one
// source: the N0 libraries' device entries - kernels/mm.cu (F32 / BF16 / Q8_0), dsa.cu's layer_norm_device /
// index_scores_*_device / topk_device, mqa.cu's gather / attn / merge launchers over mqa.hpp's workspace layout,
// mtp.cu's rms norm and per-head attention launches, moe_gpu.cu's moe_gpu_run over the layer's buffer plan.
// The element kernels here (add, scale, the int8 stores) run the libraries' inline quantizers (NEMOCHONK_HD),
// one thread a value / a row: the Model's wiring, not tuned kernels (N1.2 owns the fusion).
#include "nemochonk/model/nc_ops.hpp"

#include "nemochonk/kernels/dsa_device.hpp"
#include "nemochonk/kernels/gdp.hpp"
#include "nemochonk/kernels/mm.hpp"
#include "nemochonk/kernels/mqa_device.hpp"
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_act.hpp"
#include "nemochonk/moe/moe_gpu.cuh"
#include "nemochonk/mtp/mtp.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "nemochonk/kernels/gdp_body.inc"

namespace nemochonk::model::ops {

namespace k = nemochonk::kernels;

namespace {

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk model ") + what + ": " + cudaGetErrorString(e));
}

unsigned blocks_for(int64_t n, int threads) { return (unsigned) ((n + threads - 1) / threads); }

__global__ void add_kernel(float* y, const float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
__global__ void scale_kernel(float* x, float s, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s;
}
__global__ void kv_store_kernel(std::int8_t* code, long long cs, float* scale, long long ss, const float* kk,
                                const float* v, int64_t rows, int dim) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    mqa::quant_kv_token(kk + r * dim, v + r * dim, dim, code + r * cs, scale + r * ss);
}
__global__ void key_store_kernel(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) dsa::quant_key(ik + r * dim, dim, code + r * dim, scale + r);
}

__global__ void conv_seq_kernel(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int64_t t = i / C, c = i % C;
    float st[8];
    for (int64_t j = 0; j < K - 1; ++j) st[j] = seq[(t + j) * C + c];
    out[i] = gdp_conv_elem(st, 1, kW + c * K, seq[(t + K - 1) * C + c], K);
}

// a scratch the size of the largest request so far, per card (the layer split runs a stage per card; each
// card's step is serial on its stream)
struct Scratch {
    dev::Buf b;
    void* need(size_t bytes) {
        if (b.size() < bytes) b = dev::Buf(bytes);
        return b.get();
    }
};
constexpr int kMaxCards = 16;
// One set of MoE activation buffers a card, shared by every MoE layer on it (QFN allocates its MoE hit scratch
// once for the layer walk, generate.cpp R4.2c, not a layer each): a card's stage walks its layers one after
// another on its stream, and a layer writes its x / routed_in before it reads anything else. Each buffer is the
// largest any of the card's layers asked for (moe_act.hpp; the placement report books one set a card).
struct ActArena {
    dev::Buf b[moe::ActSizes::kBuffers];
};
ActArena& act_arena(int d) {
    static ActArena a[kMaxCards];
    if (d < 0 || d >= kMaxCards) throw std::runtime_error("nemochonk model: card index past the MoE arena table");
    return a[d];
}
void act_grow(int d, const moe::ActSizes& A) {
    ActArena& a = act_arena(d);
    for (int i = 0; i < moe::ActSizes::kBuffers; ++i)
        if (a.b[i].size() < A.at(i)) a.b[i] = dev::Buf(A.at(i));
}
Scratch& scratch(int slot) {
    static Scratch s[kMaxCards][3];
    const int d = dev::current_device();
    if (d < 0 || d >= kMaxCards) throw std::runtime_error("nemochonk model: card index past the ops scratch table");
    return s[d][slot];
}

bool mm_type(uint32_t t, k::MmWeight& w) {
    if (t == moe::kTypeF32) w = k::MmWeight::F32;
    else if (t == moe::kTypeBF16) w = k::MmWeight::BF16;
    else if (t == moe::kTypeQ8_0) w = k::MmWeight::Q8_0;
    else return false;
    return true;
}

}  // namespace

bool mat_supported(uint32_t type) {
    k::MmWeight w;
    return mm_type(type, w);
}

void matmul(const Mat& m, const float* x, float* y, int64_t rows) {
    if (rows <= 0) return;
    k::MmWeight w;
    if (!mm_type(m.type, w))
        throw std::runtime_error("nemochonk model: no device matmul for ggml type " + std::to_string(m.type) +
                                 " (the GPU dense path is F32 / BF16 / Q8_0)");
    k::mm(m.w, w, x, y, (size_t) rows, (size_t) m.out, (size_t) m.in, nullptr);
}

void rms_norm_rows(const float* x, const float* w, float* y, int64_t rows, int64_t n, float eps) {
    if (rows > 0) mtp::mtp_rms_norm_launch(x, y, w, rows, n, eps, nullptr);
}

void layer_norm_rows(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t n, float eps) {
    if (rows > 0) dsa::layer_norm_device(x, w, b, (int) n, eps, (int) rows, y, nullptr);
}

__global__ void gather_rows_kernel(uint32_t* dst, const uint32_t* src, size_t words, const int* pairs) {
    const int i = blockIdx.x;
    uint32_t* d = dst + (size_t) pairs[2 * i] * words;
    const uint32_t* s = src + (size_t) pairs[2 * i + 1] * words;
    for (size_t w = threadIdx.x; w < words; w += blockDim.x) d[w] = s[w];
}

void gather_rows(void* dst, const void* src, size_t row_bytes, const int* pairs, int n) {
    if (n <= 0) return;
    if (row_bytes % 4) throw std::runtime_error("nemochonk model: gather_rows wants 4-byte rows");
    gather_rows_kernel<<<(unsigned) n, 128>>>(static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src),
                                               row_bytes / 4, pairs);
    ck("gather_rows");
}

void gdp_conv_seq(const float* seq, const float* kW, float* out, int64_t T, int64_t C, int64_t K) {
    if (K < 2 || K > 8) throw std::runtime_error("nemochonk model: the conv kernel width must be 2..8");
    if (T <= 0) return;
    conv_seq_kernel<<<blocks_for(T * C, 256), 256>>>(seq, kW, out, T, C, K);
    ck("gdp_conv_seq");
}

void add(float* y, const float* a, const float* b, int64_t n) {
    if (n <= 0) return;
    add_kernel<<<blocks_for(n, 256), 256>>>(y, a, b, n);
    ck("add");
}

void scale(float* x, float s, int64_t n) {
    if (n <= 0) return;
    scale_kernel<<<blocks_for(n, 256), 256>>>(x, s, n);
    ck("scale");
}

void kv_store(std::int8_t* code, long long code_stride, float* scale, long long scale_stride, const float* kk,
              const float* v, int64_t rows, int dim) {
    if (rows <= 0) return;
    kv_store_kernel<<<blocks_for(rows, 64), 64>>>(code, code_stride, scale, scale_stride, kk, v, rows, dim);
    ck("kv_store");
}

void key_store(std::int8_t* code, float* scale, const float* ik, int64_t rows, int dim) {
    if (rows <= 0) return;
    key_store_kernel<<<blocks_for(rows, 64), 64>>>(code, scale, ik, rows, dim);
    ck("key_store");
}

void index_scores_i8(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                     int n, int heads, int dim, float* out) {
    dsa::index_scores_i8_device(iq, iw, kcode, kscale, n0, T, n, heads, dim, out, nullptr);
    ck("index_scores_i8");
}

void index_scores_f32(const float* iq, const float* iw, const float* ik, int n0, int T, int n, int heads, int dim,
                      float* out) {
    dsa::index_scores_f32_device(iq, ik, iw, n0, T, n, heads, dim, out, nullptr);
    ck("index_scores_f32");
}

void index_picks(const float* score, long long stride, int n0, int T, int topk, int* picks, float* margin) {
    if (cudaMemset(picks, 0xff, (size_t) T * topk * sizeof(int)) != cudaSuccess)   // -1 past each row's count
        throw std::runtime_error("nemochonk model: cudaMemset (picks)");
    dsa::topk_device(score, stride, n0, T, topk, picks, margin, nullptr);
    ck("index_picks");
}

void mqa_i8(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
            const int* picks, int n0, int T, const mqa::Config& c, int splits, float* out) {
    if (T <= 0) return;
    if (splits < 1) splits = 1;
    const int tile = std::min(T, 64);
    const int np_max = std::min(n0 + T, c.topk);
    std::vector<int> np((size_t) T);
    for (int t = 0; t < T; ++t) np[(size_t) t] = std::min(n0 + t + 1, c.topk);
    int* dnp = static_cast<int*>(scratch(0).need((size_t) T * sizeof(int)));
    dev::h2d(dnp, np.data(), (size_t) T * sizeof(int));
    const mqa::Layout L = mqa::ws_layout(tile, c.heads, c.dim, np_max, splits);
    char* ws = static_cast<char*>(scratch(1).need(L.bytes));
    float* gathered = reinterpret_cast<float*>(ws);
    double* partials = reinterpret_cast<double*>(ws + L.gathered);
    double* sc = reinterpret_cast<double*>(ws + L.gathered + L.partials);
    for (int r0 = 0; r0 < T; r0 += tile) {
        const int nt = std::min(tile, T - r0);
        mqa::mqa_gather_device(code, cs, scale, ss, picks + (size_t) r0 * c.topk, c.topk, dnp + r0, nt, c.dim,
                               np_max, gathered, nullptr);
        mqa::mqa_attn_device(q + (size_t) r0 * c.heads * c.dim, gathered, dnp + r0, nt, c.heads, c.dim, c.scale,
                             splits, np_max, partials, sc, nullptr);
        mqa::mqa_merge_device(partials, nt, splits, c.heads, c.dim, out + (size_t) r0 * c.heads * c.dim, nullptr);
    }
    ck("mqa_i8");
}

void scratch_release() {
    const int d = dev::current_device();
    if (d < 0 || d >= kMaxCards) return;
    for (int i = 0; i < 3; ++i) scratch(i).b = dev::Buf();
    act_arena(d) = ActArena{};
}

void mqa_reserve(int heads, int dim, int topk, int splits, size_t max_T) {
    if (topk <= 0) return;
    scratch(0).need(max_T * sizeof(int));
    scratch(1).need(mqa::ws_layout(64, heads, dim, topk, std::max(1, splits)).bytes);
}

void attn_f32(const float* q, const float* K, const float* V, const int* picks, int T, int heads, int head_dim,
              int topk, float* out) {
    mtp::mtp_attn_launch(q, K, V, picks, T, heads, head_dim, topk, out, nullptr);
    ck("attn_f32");
}

struct MoeLayer {
    moe::Layer L;
    moe::Plan P;
    moe::Buffers B;   // the layer's weights; its activation pointers stay null (the card's ActArena holds them)
    size_t max_T = 0;
    int dev = 0;
};

// the layer's buffers with the card's activations in (the order of moe_act.hpp ActSizes::at)
static moe::Buffers bufs(const MoeLayer& L) {
    moe::Buffers B = L.B;
    ActArena& a = act_arena(L.dev);
    B.x = a.b[0].as<float>();
    B.routed_in = a.b[1].as<float>();
    B.logits = a.b[2].as<float>();
    B.probs = a.b[3].as<float>();
    B.sel = a.b[4].as<float>();
    B.ids = a.b[5].as<int32_t>();
    B.weights = a.b[6].as<float>();
    B.latent = a.b[7].as<float>();
    B.acc = a.b[8].as<float>();
    B.routed = a.b[9].as<float>();
    B.a = a.b[10].as<float>();
    B.slots = a.b[11].as<float>();
    B.shared_inter = a.b[12].as<float>();
    B.shared = a.b[13].as<float>();
    B.y = a.b[14].as<float>();
    B.counts = a.b[15].as<int32_t>();
    B.offsets = a.b[16].as<int32_t>();
    B.items_t = a.b[17].as<int32_t>();
    B.items_j = a.b[18].as<int32_t>();
    return B;
}
void MoeLayerDeleter::operator()(MoeLayer* p) const {
    if (!p) return;
    moe::moe_buffers_free(p->B, nullptr);
    delete p;
}

MoeLayerPtr moe_make(const moe::Layer& host_in, size_t max_T, bool experts_on_card) {
    MoeLayerPtr p(new MoeLayer);
    moe::Layer host = host_in;
    p->L = host;
    p->max_T = max_T;
    p->P = moe::moe_plan(host, max_T);
    p->dev = dev::current_device();
    if (!experts_on_card) {   // the residency's tables hold the experts (N1.3)
        p->P.total -= p->P.w_up + p->P.w_down;
        p->P.w_up = p->P.w_down = 0;
        host.up = host.down = nullptr;
    }
    // the weights the layer's own; the activations the card's arena (moe_device_bytes: the weights only)
    const moe::ActSizes A = moe::act_sizes(host.p.dim, host.p.experts, host.p.top_k, host.p.latent, host.p.ffn, max_T);
    moe::Plan W = p->P;
    W.x = W.routed_in = W.logits = W.probs = W.sel = W.ids = W.weights = W.latent = W.acc = W.routed = W.a = W.slots =
        W.shared_inter = W.shared = W.y = W.counts = W.offsets = W.items_t = W.items_j = 0;
    W.total = p->P.total - A.total();
    moe::moe_buffers_alloc(p->B, W, nullptr);
    moe::moe_buffers_upload(p->B, host, nullptr, nullptr, W, nullptr);
    act_grow(p->dev, A);
    p->P.total = W.total;
    return p;
}

void moe_run(MoeLayer& L, const float* x, const float* routed, size_t T, float* y) {
    if (T == 0) return;
    if (T > L.max_T) throw std::runtime_error("nemochonk model: an MoE step past its planned rows");
    const size_t bytes = T * L.L.p.dim * sizeof(float);
    moe::Buffers B = bufs(L);
    dev::d2d(B.x, x, bytes);
    dev::d2d(B.routed_in, routed, bytes);
    moe::moe_gpu_run(B, L.L, T, nullptr);
    dev::d2d(y, B.y, bytes);
}

size_t moe_device_bytes(const MoeLayer& L) { return L.P.total; }

const moe::Layer& moe_layer(const MoeLayer& L) { return L.L; }
bool moe_experts_on_card_ok(uint32_t t_up, uint32_t t_down) { return moe::moe_gpu_expert_types(t_up, t_down); }

void moe_front(MoeLayer& L, const float* routed, size_t T, int32_t* ids_h, float* latent_h) {
    if (T > L.max_T) throw std::runtime_error("nemochonk model: an MoE step past its planned rows");
    moe::Buffers B = bufs(L);
    dev::d2d(B.routed_in, routed, T * L.L.p.dim * sizeof(float));
    moe::moe_gpu_front(B, L.L, T, nullptr);
    dev::d2h(ids_h, B.ids, T * L.L.p.top_k * 4);
    dev::d2h(latent_h, B.latent, T * L.L.p.latent * 4);
}

void moe_put_slots(MoeLayer& L, size_t T, const float* slots_h) {
    dev::h2d(bufs(L).slots, slots_h, T * L.L.p.top_k * L.L.p.latent * 4);
}

void moe_experts(MoeLayer& L, size_t T, const uint8_t* const* up_tab, const uint8_t* const* down_tab) {
    moe::Buffers B = bufs(L);
    moe::moe_gpu_experts(B, L.L, T, nullptr, up_tab, down_tab);
}

void moe_back(MoeLayer& L, const float* x, size_t T, float* y) {
    const size_t bytes = T * L.L.p.dim * sizeof(float);
    moe::Buffers B = bufs(L);
    dev::d2d(B.x, x, bytes);
    moe::moe_gpu_back(B, L.L, T, nullptr);
    dev::d2d(y, B.y, bytes);
}

}  // namespace nemochonk::model::ops
