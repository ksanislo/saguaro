// q36_dflash_test.cpp - the Qwen4 DFlash2 drafter's host side (no GPU): the loader's checks and Q8_0 blocks, and a CPU
// forward of the drafter (the GPU path's order of operations, weights as BF16 or as the Q8_0 the GPU multiplies by)
// against tools/qwen4_dflash/dflash2_ref.py's case file: the final rows and the selector's path.
//   SAGUARO_DFLASH_DIR=<drafter folder> SAGUARO_DFLASH_CASE=<case.bin> q36_dflash_test   (else the checkpoint part skips)
#include "q36_dflash_load.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace strata::qwen35::dflash;

namespace {

int fails = 0;
#define EXPECT(c, ...)                                         \
    do {                                                       \
        if (!(c)) {                                            \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                 \
            std::fputc('\n', stderr);                          \
            ++fails;                                           \
        }                                                      \
    } while (0)

uint16_t to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return (uint16_t) ((x + 0x7fffu + ((x >> 16) & 1)) >> 16);
}

void test_q8() {
    std::vector<uint16_t> v(64 * 3);
    for (size_t i = 0; i < v.size(); ++i) v[i] = to_bf16(std::sin(0.37f * (float) i) * (i % 7 == 0 ? 3.0f : 0.5f));
    std::vector<uint8_t> q(v.size() / 32 * 34);
    quantize_q8_0(v.data(), 3, 64, q.data(), 2);
    std::vector<float> back(v.size());
    dequantize_q8_0(q.data(), (int64_t) v.size(), back.data());
    double worst = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        float amax = 0;
        for (size_t j = i / 32 * 32; j < i / 32 * 32 + 32; ++j) amax = std::max(amax, std::fabs(bf16_f32(v[j])));
        worst = std::max(worst, std::fabs(back[i] - bf16_f32(v[i])) / (amax / 127.0));
    }
    EXPECT(worst <= 0.5 + 1e-3, "q8_0 round trip off by %.3f steps", worst);
}

void test_config() {
    const std::string dir = "q36_dflash_test_cfg";
#if defined(_WIN32)
    std::system(("mkdir " + dir + " 2>nul").c_str());
#else
    std::system(("mkdir -p " + dir).c_str());
#endif
    std::ofstream(dir + "/config.json")
        << R"({"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144, "num_attention_heads": 16,
              "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 2048, "rms_norm_eps": 1e-06, "is_causal": true,
              "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}, "architectures": ["DFlash2DraftModel"],
              "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
              "mask_token": "<|MASK|>", "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
              "selector_top_k": 16, "output_multiplier": 1.0, "final_logit_softcapping": null, "attention_sink_bias": false}})";
    Config c;
    std::string err;
    EXPECT(read_config(dir, c, err), "read_config: %s", err.c_str());
    EXPECT(c.N == 2048 && c.NH == 16 && c.NKV == 2 && c.HD == 128 && c.I == 6144 && c.L == 5, "geometry");
    EXPECT(c.causal && c.window == 2048 && c.mask == 248077 && c.group == 16 && c.ks == 2 && c.rank == 256 && c.topk == 16, "dflash_config");
    EXPECT(c.taps == std::vector<int>({19, 23, 27, 31, 35}), "taps");
    EXPECT(std::fabs(c.theta - 1e7f) < 1.0f, "rope theta %g", (double) c.theta);
    std::ofstream(dir + "/config.json") << R"({"architectures": ["DFlash2DraftModel"], "hidden_size": 2048, "dflash_config": {"conv_kernel_size": 3}})";
    EXPECT(!read_config(dir, c, err), "a shape the kernels do not take is refused");
}

// ---- the CPU forward (the GPU path: QFN's DFlash2 kernels + the GQA attention of q36_dflash.cu)
struct Cpu {
    const Checkpoint& ck;
    const Config& c;
    bool q8;
    std::vector<std::pair<std::string, std::vector<float>>> cache;
    explicit Cpu(const Checkpoint& k, bool q) : ck(k), c(k.cfg), q8(q) {}
    const std::vector<float>& w(const std::string& name) {
        for (auto& kv : cache)
            if (kv.first == name) return kv.second;
        const Checkpoint::T* t = ck.find(name);
        std::vector<float> f((size_t) t->count());
        const uint16_t* b = ck.bf16(name);
        const bool mat = t->shape.size() == 2 && t->cols() % 32 == 0 && t->rows() < c.vocab;
        if (q8 && mat) {
            std::vector<uint8_t> q((size_t) t->count() / 32 * 34);
            quantize_q8_0(b, t->rows(), t->cols(), q.data());
            dequantize_q8_0(q.data(), t->count(), f.data());
        } else {
            for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_f32(b[i]);
        }
        cache.emplace_back(name, std::move(f));
        return cache.back().second;
    }
    // y[r][o] = sum_i x[r][i] W[o][i]
    std::vector<float> lin(const std::vector<float>& x, int rows, const std::string& name) {
        const Checkpoint::T* t = ck.find(name);
        const int n_out = (int) t->rows(), n_in = (int) t->cols();
        const std::vector<float>& W = w(name);
        std::vector<float> y((size_t) rows * n_out);
        for (int r = 0; r < rows; ++r)
            for (int o = 0; o < n_out; ++o) {
                double s = 0;
                const float* a = x.data() + (size_t) r * n_in;
                const float* b = W.data() + (size_t) o * n_in;
                for (int i = 0; i < n_in; ++i) s += (double) a[i] * b[i];
                y[(size_t) r * n_out + o] = (float) s;
            }
        return y;
    }
    void rms(std::vector<float>& x, int rows, int n, const float* g) {
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int i = 0; i < n; ++i) ss += (double) x[(size_t) r * n + i] * x[(size_t) r * n + i];
            const float sc = (float) (1.0 / std::sqrt(ss / n + c.eps));
            for (int i = 0; i < n; ++i) x[(size_t) r * n + i] *= sc * g[i];
        }
    }
    void rope(float* v, int64_t pos) {   // neox over the whole head
        const int h = c.HD / 2;
        for (int i = 0; i < h; ++i) {
            const double ang = (double) pos * std::pow((double) c.theta, -2.0 * i / c.HD);
            const float cs = (float) std::cos(ang), sn = (float) std::sin(ang);
            const float a = v[i], b = v[i + h];
            v[i] = a * cs - b * sn;
            v[i + h] = b * cs + a * sn;
        }
    }
    void conv(std::vector<float>& x, int rows, const float* dyn, int dstride, const float* base) {
        const int N = c.N, G = N / c.group;
        std::vector<float> out((size_t) rows * N, 0.0f);
        for (int b = 0; b < rows; ++b)
            for (int i = 0; i < N; ++i)
                for (int o = 0; o < c.ks && b - o >= 0; ++o)
                    out[(size_t) b * N + i] += (base[o * N + i] + dyn[(size_t) b * dstride + o * G + i / c.group]) * x[(size_t) (b - o) * N + i];
        x.swap(out);
    }
    std::vector<std::vector<float>> K, V;   // per layer: [pos][NKV][HD]
    void context(const std::vector<float>& taps, int n) {
        std::vector<float> h = lin(taps, n, "fc.weight");
        rms(h, n, c.N, w("hidden_norm.weight").data());
        K.assign((size_t) c.L, {});
        V.assign((size_t) c.L, {});
        for (int l = 0; l < c.L; ++l) {
            K[(size_t) l] = lin(h, n, lname(l, "self_attn.k_proj.weight"));
            V[(size_t) l] = lin(h, n, lname(l, "self_attn.v_proj.weight"));
            for (int p = 0; p < n; ++p)
                for (int kh = 0; kh < c.NKV; ++kh) {
                    std::vector<float> one(K[(size_t) l].begin() + ((size_t) p * c.NKV + kh) * c.HD, K[(size_t) l].begin() + ((size_t) p * c.NKV + kh + 1) * c.HD);
                    rms(one, 1, c.HD, w(lname(l, "self_attn.k_norm.weight")).data());
                    rope(one.data(), p);
                    std::copy(one.begin(), one.end(), K[(size_t) l].begin() + ((size_t) p * c.NKV + kh) * c.HD);
                }
        }
    }
    std::vector<float> block(int64_t s, const std::vector<float>& emb_anchor, const std::vector<float>& emb_mask) {
        const int B = c.block, N = c.N, G = N / c.group, dstride = 2 * c.ks * G, NH = c.NH, NKV = c.NKV, HD = c.HD;
        std::vector<float> h((size_t) B * N);
        for (int r = 0; r < B; ++r) std::copy_n((r ? emb_mask : emb_anchor).data(), N, h.begin() + (size_t) r * N);
        const int64_t lo = std::max<int64_t>(0, s - (c.window - 1));
        for (int l = 0; l < c.L; ++l) {
            std::vector<float> x = h;
            rms(x, B, N, w(lname(l, "input_layernorm.weight")).data());
            std::vector<float> dyn = lin(x, B, lname(l, "attention_conv.kernel_projection.weight"));
            const float* base_a = w(lname(l, "attention_conv.base_kernel")).data();
            conv(x, B, dyn.data(), dstride, base_a);
            std::vector<float> q = lin(x, B, lname(l, "self_attn.q_proj.weight")), k = lin(x, B, lname(l, "self_attn.k_proj.weight")),
                               v = lin(x, B, lname(l, "self_attn.v_proj.weight"));
            for (int r = 0; r < B; ++r) {
                for (int hh = 0; hh < NH; ++hh) {
                    std::vector<float> one(q.begin() + ((size_t) r * NH + hh) * HD, q.begin() + ((size_t) r * NH + hh + 1) * HD);
                    rms(one, 1, HD, w(lname(l, "self_attn.q_norm.weight")).data());
                    rope(one.data(), s + r);
                    std::copy(one.begin(), one.end(), q.begin() + ((size_t) r * NH + hh) * HD);
                }
                for (int hh = 0; hh < NKV; ++hh) {
                    std::vector<float> one(k.begin() + ((size_t) r * NKV + hh) * HD, k.begin() + ((size_t) r * NKV + hh + 1) * HD);
                    rms(one, 1, HD, w(lname(l, "self_attn.k_norm.weight")).data());
                    rope(one.data(), s + r);
                    std::copy(one.begin(), one.end(), k.begin() + ((size_t) r * NKV + hh) * HD);
                }
            }
            std::vector<float> att((size_t) B * NH * HD, 0.0f);
            for (int r = 0; r < B; ++r)
                for (int hh = 0; hh < NH; ++hh) {
                    const int kh = hh / (NH / NKV);
                    const float* qq = q.data() + ((size_t) r * NH + hh) * HD;
                    std::vector<double> sc;
                    std::vector<const float*> vs;
                    for (int64_t p = lo; p < s; ++p) {
                        if (s + r - p >= c.window) continue;
                        const float* kk = K[(size_t) l].data() + ((size_t) p * NKV + kh) * HD;
                        double d = 0;
                        for (int i = 0; i < HD; ++i) d += (double) qq[i] * kk[i];
                        sc.push_back(d / std::sqrt((double) HD));
                        vs.push_back(V[(size_t) l].data() + ((size_t) p * NKV + kh) * HD);
                    }
                    for (int j = 0; j < B; ++j) {
                        if (c.causal && j > r) continue;
                        const float* kk = k.data() + ((size_t) j * NKV + kh) * HD;
                        double d = 0;
                        for (int i = 0; i < HD; ++i) d += (double) qq[i] * kk[i];
                        sc.push_back(d / std::sqrt((double) HD));
                        vs.push_back(v.data() + ((size_t) j * NKV + kh) * HD);
                    }
                    const double mx = *std::max_element(sc.begin(), sc.end());
                    double z = 0;
                    for (double& e : sc) z += (e = std::exp(e - mx));
                    for (size_t t = 0; t < sc.size(); ++t)
                        for (int i = 0; i < HD; ++i) att[((size_t) r * NH + hh) * HD + i] += (float) (sc[t] / z) * vs[t][i];
                }
            std::vector<float> o = lin(att, B, lname(l, "self_attn.o_proj.weight"));
            conv(o, B, dyn.data() + c.ks * G, dstride, base_a + (size_t) c.ks * N);
            for (size_t i = 0; i < h.size(); ++i) h[i] += o[i];
            x = h;
            rms(x, B, N, w(lname(l, "post_attention_layernorm.weight")).data());
            dyn = lin(x, B, lname(l, "mlp_conv.kernel_projection.weight"));
            const float* base_m = w(lname(l, "mlp_conv.base_kernel")).data();
            conv(x, B, dyn.data(), dstride, base_m);
            std::vector<float> g = lin(x, B, lname(l, "mlp.gate_proj.weight")), u = lin(x, B, lname(l, "mlp.up_proj.weight"));
            for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
            std::vector<float> m = lin(g, B, lname(l, "mlp.down_proj.weight"));
            conv(m, B, dyn.data() + c.ks * G, dstride, base_m + (size_t) c.ks * N);
            for (size_t i = 0; i < h.size(); ++i) h[i] += m[i];
        }
        rms(h, B, N, w("norm.weight").data());
        return h;
    }
    // the selector's walk over given candidates (the reference's head top-16 of the same rows)
    std::vector<int32_t> walk(const std::vector<float>& fin, int32_t anchor, const std::vector<int32_t>& cand, const std::vector<float>& unary) {
        const int N = c.N, R = c.rank, Kc = c.topk;
        std::vector<float> rows(fin.begin() + N, fin.end());
        std::vector<float> hp = lin(rows, c.block - 1, "candidate_selector.hidden_projection.weight");
        const uint16_t* A = ck.bf16("candidate_selector.predecessor_codebook");
        const uint16_t* Bc = ck.bf16("candidate_selector.successor_codebook");
        std::vector<int32_t> path;
        int32_t pred = anchor;
        for (int i = 0; i < c.block - 1; ++i) {
            int best = 0;
            double bv = -1e30;
            for (int j = 0; j < Kc; ++j) {
                const int32_t t = cand[(size_t) i * Kc + j];
                double s = unary[(size_t) i * Kc + j];
                for (int e = 0; e < R; ++e) s += (double) bf16_f32(Bc[(size_t) t * R + e]) * bf16_f32(A[(size_t) pred * R + e]) * hp[(size_t) i * R + e];
                if (s > bv) { bv = s; best = j; }
            }
            pred = cand[(size_t) i * Kc + best];
            path.push_back(pred);
        }
        return path;
    }
};

void test_checkpoint(const char* dir, const char* case_path) {
    Checkpoint ck;
    std::string err;
    if (!read_checkpoint(dir, ck, err)) { EXPECT(false, "read_checkpoint: %s", err.c_str()); return; }
    std::FILE* f = std::fopen(case_path, "rb");
    if (!f) { EXPECT(false, "cannot open %s", case_path); return; }
    int32_t hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4) { EXPECT(false, "case header"); std::fclose(f); return; }
    const int s = hdr[0], anchor = hdr[1], tapn = hdr[2], B = hdr[3], N = ck.cfg.N, Kc = ck.cfg.topk;
    std::vector<float> taps((size_t) s * tapn), fin((size_t) B * N), ea(N), em(N), unary((size_t) (B - 1) * Kc);
    std::vector<int32_t> path(B - 1), cand((size_t) (B - 1) * Kc);
    bool ok = std::fread(taps.data(), 4, taps.size(), f) == taps.size() && std::fread(path.data(), 4, path.size(), f) == path.size() &&
              std::fread(fin.data(), 4, fin.size(), f) == fin.size() && std::fread(ea.data(), 4, N, f) == (size_t) N &&
              std::fread(em.data(), 4, N, f) == (size_t) N && std::fread(cand.data(), 4, cand.size(), f) == cand.size() &&
              std::fread(unary.data(), 4, unary.size(), f) == unary.size();
    std::fclose(f);
    if (!ok) { EXPECT(false, "the case file is cut short"); return; }
    for (int q8 = 0; q8 < 2; ++q8) {
        Cpu cpu(ck, q8 != 0);
        cpu.context(taps, s);
        const std::vector<float> out = cpu.block(s, ea, em);
        double num = 0, den = 0, cosmin = 1;
        for (int r = 0; r < B; ++r) {
            double ab = 0, aa = 0, bb = 0;
            for (int i = 0; i < N; ++i) {
                const double a = out[(size_t) r * N + i], b = fin[(size_t) r * N + i];
                num += (a - b) * (a - b);
                den += b * b;
                ab += a * b; aa += a * a; bb += b * b;
            }
            cosmin = std::min(cosmin, ab / std::sqrt(aa * bb));
        }
        const double rel = std::sqrt(num / den);
        const std::vector<int32_t> p = cpu.walk(out, anchor, cand, unary);
        std::printf("q36_dflash_test: %s weights: final rows rel err %.2e, min cosine %.6f, path %s the reference's\n", q8 ? "Q8_0" : "BF16", rel, cosmin,
                    p == path ? "equals" : "differs from");
        if (!q8) {
            EXPECT(rel < 1e-4, "BF16 weights: the final rows are off the reference by %.2e", rel);
            EXPECT(p == path, "BF16 weights: the selector's path differs from the reference's");
        } else {
            EXPECT(cosmin > 0.995, "Q8_0 weights: a final row's cosine to the reference is %.4f", cosmin);
        }
    }
}

}  // namespace

int main() {
    test_q8();
    test_config();
    const char* dir = std::getenv("SAGUARO_DFLASH_DIR");
    const char* cs = std::getenv("SAGUARO_DFLASH_CASE");
    if (dir && cs) test_checkpoint(dir, cs);
    else std::printf("q36_dflash_test: SAGUARO_DFLASH_DIR / SAGUARO_DFLASH_CASE not set: the checkpoint part skipped\n");
    std::printf("q36_dflash_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
