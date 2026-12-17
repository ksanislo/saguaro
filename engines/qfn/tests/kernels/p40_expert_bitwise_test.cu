// tests/kernels/p40_expert_bitwise_test.cu - PR #25's P40 expert kernels (SAGUARO_P40_EXPERT, expert_p40.cuh: Q5_K /
// Q6_K gate/up, Q6_K down) against the path SAGUARO_P40_EXPERT=0 selects (sm61_grp_kernel), bit for bit, on real
// expert weights read from a Qwen4-35B-A3B GGUF, through native_expert_grouped (the engine's entry point).
//
//     p40_expert_bitwise_test <first shard .gguf> [--experts N] [--perturb]
//
// The switch is read once per process, so the binary runs itself twice on the same device (one arm each, the same
// seeds) and compares the two output streams byte for byte: gate and up (the scratch floats) and the down rows.
// --experts: experts per layer (default 32, spread over the layer's 256).  --perturb: the on arm adds 1 ulp to one
// output word, which must make the test fail.  Exit 0: every output identical; 1: a difference; 77: not a cc 6.1
// card or nothing PR #25 covers in the file; 2: error.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/compiled_geo.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

constexpr int64_t kN = 2048, kFF = 512;
constexpr int kTopK = 8;
struct Win { int n_tok; int64_t gy; };
// batch 1 (8 groups of 1: the p40 kernels' EB 1), the verify / batch windows (8 n groups: EB 4, groups of up to n
// entries), and the strided launches (grid_groups 4 = verify's kPcieGroupRows, 1: EB 1 over groups of several)
const Win kWins[] = {{1, 0}, {1, 4}, {2, 0}, {2, 1}, {3, 0}, {4, 0}, {4, 4}, {5, 0}, {8, 0}, {8, 1}, {16, 0}, {64, 0}, {64, 4}};

struct Hdr {
    int32_t layer, gu, dt, win, n_tok, gy, skip;
    uint32_t n_gu, n_out;   // words: gate + up, then the down rows
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "p40_expert_bitwise_test: CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

bool write_all(int fd, const void* p, size_t n) {
    const char* c = (const char*) p;
    while (n) {
        const ssize_t w = ::write(fd, c, n);
        if (w <= 0) return false;
        c += w; n -= (size_t) w;
    }
    return true;
}
bool read_all(int fd, void* p, size_t n) {
    char* c = (char*) p;
    while (n) {
        const ssize_t r = ::read(fd, c, n);
        if (r <= 0) return false;
        c += r; n -= (size_t) r;
    }
    return true;
}

const char* tname(int t) { return strata::ggml_type_name((uint32_t) t); }
bool p40_gu(int t) { return t == 13 || t == 14; }
bool p40_dn(int t) { return t == 14; }

// ---- one arm: every layer's experts, every window, the records to `fd`
int run_arm(const std::string& gguf, bool on, int n_exp, bool perturb, int fd) {
    setenv("SAGUARO_P40_EXPERT", on ? "1" : "0", 1);
    // reach sm61_grp_launch (where the switch acts) for every covered layer: the grouped kernel on, and the branches
    // ahead of it off - V2K (the sm_61 default table's; it takes a Q5_K-down layer whole), EXPDEC, the fused SwiGLU
    setenv("SAGUARO_SM61_EXPERT_GRP", "1", 1);
    setenv("SAGUARO_EXPERT_V2K", "0", 1);
    setenv("SAGUARO_EXPDEC", "0", 1);
    setenv("SAGUARO_GU_SWIGLU", "0", 1);
    strata::geo::select(true);
    cudaDeviceProp prop;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        std::fprintf(stderr, "p40_expert_bitwise_test: SKIP (no CUDA device)\n");
        return 77;
    }
    if (prop.major != 6 || prop.minor != 1) {
        std::fprintf(stderr, "p40_expert_bitwise_test: SKIP (PR #25's kernels run on compute capability 6.1 only; this card is %d.%d)\n",
                     prop.major, prop.minor);
        return 77;
    }
    auto M = strata::GgufModel::open(gguf);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    bool perturbed = !perturb;
    for (int layer = 0;; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = M.find(p + "ffn_gate_exps.weight", &sg);
        const strata::TensorInfo* tu = M.find(p + "ffn_up_exps.weight", &su);
        const strata::TensorInfo* td = M.find(p + "ffn_down_exps.weight", &sd);
        if (!tg && !tu && !td && !M.find(p + "attn_norm.weight")) break;   // past the last layer
        Hdr h{layer, tg ? (int) tg->type : -1, td ? (int) td->type : -1, -1, 0, 0, 0, 0, 0};
        const bool ok = tg && tu && td && tg->type == tu->type && tg->shape.size() == 3 && td->shape.size() == 3 &&
                        tg->shape[0] == (uint64_t) kN && tg->shape[1] == (uint64_t) kFF && tu->shape == tg->shape &&
                        td->shape[0] == (uint64_t) kFF && td->shape[1] == (uint64_t) kN && td->shape[2] == tg->shape[2] &&
                        k::native_expert_supported(h.gu, h.dt, kN, kFF) && M.in_bounds(*tg, sg) && M.in_bounds(*tu, su) &&
                        M.in_bounds(*td, sd);
        if (!ok) {
            h.skip = 1;
            if (!write_all(fd, &h, sizeof h)) return 2;
            continue;
        }
        const k::NativeExpertLayout L = k::native_expert_layout(h.gu, h.dt, kN, kFF);
        const int NE = (int) tg->shape[2], E = std::min(n_exp, NE);
        const size_t slot = (L.bytes + 255) & ~(size_t) 255;
        uint8_t* blobs = nullptr;
        ck(cudaMalloc(&blobs, slot * (size_t) E), "blobs");
        std::vector<uint8_t> blob(L.bytes);
        const uint8_t* g0 = M.shard(sg).tensor_data(*tg);
        const uint8_t* u0 = M.shard(su).tensor_data(*tu);
        const uint8_t* d0 = M.shard(sd).tensor_data(*td);
        for (int i = 0; i < E; ++i) {   // the engine's blob: gate rows | up rows | down rows (FileExpertSource)
            const size_t e = (size_t) i * (size_t) NE / (size_t) E, gb = L.up_off, db = L.bytes - L.down_off;
            std::memcpy(blob.data(), g0 + e * gb, gb);
            std::memcpy(blob.data() + L.up_off, u0 + e * gb, gb);
            std::memcpy(blob.data() + L.down_off, d0 + e * db, db);
            ck(cudaMemcpy(blobs + slot * (size_t) i, blob.data(), L.bytes, cudaMemcpyHostToDevice), "blob");
        }
        const int K = std::min(kTopK, E);
        for (int w = 0; w < (int) (sizeof kWins / sizeof kWins[0]); ++w) {
            const int T = kWins[w].n_tok, cap = T * K;
            std::mt19937 rng(0x9e3779b9u ^ (uint32_t) (layer * 131 + w));
            // routing: each token picks K distinct experts; a group per expert used, its entries in token order
            std::vector<std::vector<int>> by_exp((size_t) E);
            std::vector<int> pool((size_t) E);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < E; ++i) pool[(size_t) i] = i;
                std::shuffle(pool.begin(), pool.end(), rng);
                for (int j = 0; j < K; ++j) by_exp[(size_t) pool[(size_t) j]].push_back(t);
            }
            std::vector<unsigned long long> ptr;
            std::vector<int32_t> start(1, 0), tok, dst((size_t) cap);
            for (int i = 0; i < E; ++i) {
                if (by_exp[(size_t) i].empty()) continue;
                ptr.push_back((unsigned long long) (blobs + slot * (size_t) i));
                for (int t : by_exp[(size_t) i]) tok.push_back(t);
                start.push_back((int32_t) tok.size());
            }
            for (int i = 0; i < cap; ++i) dst[(size_t) i] = i;
            std::shuffle(dst.begin(), dst.end(), rng);
            const int32_t ng = (int32_t) ptr.size();
            // decode-like activations: unit normals with a few loud channels (the post-norm hidden state's outliers)
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> chs((size_t) kN), x((size_t) T * kN);
            for (auto& c : chs) c = std::exp(0.5f * nd(rng));
            for (int i = 0; i < 8; ++i) chs[(size_t) (rng() % kN)] *= 20.f;
            for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * chs[i % kN];

            float* dx = nullptr;
            uint8_t *xq = nullptr, *scr = nullptr;
            float* out = nullptr;
            unsigned long long* dptr = nullptr;
            int32_t *dstart = nullptr, *dng = nullptr, *ddst = nullptr, *dtok = nullptr;
            const size_t scr_bytes = k::native_expert_scratch_bytes(cap, kFF), outw = (size_t) cap * kN;
            ck(cudaMalloc(&dx, x.size() * 4), "x");
            ck(cudaMalloc(&xq, (size_t) T * (kN / 32) * 36), "xq");
            ck(cudaMalloc(&scr, scr_bytes), "scratch");
            ck(cudaMalloc(&out, outw * 4), "out");
            ck(cudaMalloc(&dptr, (size_t) cap * 8), "ptr");
            ck(cudaMalloc(&dstart, (size_t) (cap + 1) * 4), "start");
            ck(cudaMalloc(&dng, 4), "n");
            ck(cudaMalloc(&ddst, (size_t) cap * 4), "dst");
            ck(cudaMalloc(&dtok, (size_t) cap * 4), "tok");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
            ck(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
            ck(cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
            ck(cudaMemcpy(dng, &ng, 4, cudaMemcpyHostToDevice), "n");
            ck(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst");
            ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
            ck(cudaMemset(scr, 0, scr_bytes), "scratch");
            ck(cudaMemset(out, 0xFF, outw * 4), "out");
            k::quantize_q8_1_rows(dx, T, kN, xq, s);
            k::native_expert_grouped(L, dptr, dstart, dng, ddst, dtok, cap, cap, xq, scr, out, s, kWins[w].gy);
            ck(cudaStreamSynchronize(s), "native_expert_grouped");
            // gate at scratch + 0, up at + fa (native_expert_grouped's scratch layout)
            const size_t guw = (size_t) cap * kFF, fa = (guw * 4 + 255) & ~(size_t) 255;
            std::vector<uint32_t> rec(2 * guw + outw);
            ck(cudaMemcpy(rec.data(), scr, guw * 4, cudaMemcpyDeviceToHost), "gate");
            ck(cudaMemcpy(rec.data() + guw, scr + fa, guw * 4, cudaMemcpyDeviceToHost), "up");
            ck(cudaMemcpy(rec.data() + 2 * guw, out, outw * 4, cudaMemcpyDeviceToHost), "out");
            cudaFree(dx); cudaFree(xq); cudaFree(scr); cudaFree(out); cudaFree(dptr);
            cudaFree(dstart); cudaFree(dng); cudaFree(ddst); cudaFree(dtok);
            if (on && !perturbed && (p40_gu(h.gu) || p40_dn(h.dt))) {   // the comparison's own check: 1 ulp, one word
                rec[p40_gu(h.gu) ? 0 : 2 * guw] += 1;
                perturbed = true;
            }
            h.win = w; h.n_tok = T; h.gy = (int32_t) kWins[w].gy;
            h.n_gu = (uint32_t) (2 * guw); h.n_out = (uint32_t) outw;
            if (!write_all(fd, &h, sizeof h) || !write_all(fd, rec.data(), rec.size() * 4)) return 2;
        }
        cudaFree(blobs);
    }
    cudaStreamDestroy(s);
    return 0;
}

// ---- the parent: start both arms, compare their records
struct Tally {
    std::map<int, bool> layers;   // layer -> any difference
    long long calls = 0, words = 0, diffs = 0, nan_diffs = 0;
    double max_abs = 0, max_rel = 0;
};

float as_f(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }

void compare(Tally& t, int layer, const uint32_t* a, const uint32_t* b, size_t n, long long& diffs) {
    diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == b[i]) continue;
        ++diffs;
        const float x = as_f(a[i]), y = as_f(b[i]);
        if (std::isnan(x) || std::isnan(y)) { ++t.nan_diffs; continue; }
        const double d = std::fabs((double) x - (double) y);
        t.max_abs = std::max(t.max_abs, d);
        t.max_rel = std::max(t.max_rel, d / std::max(std::fabs((double) x), 1e-30));
    }
    t.calls += 1;
    t.words += (long long) n;
    t.diffs += diffs;
    t.layers[layer] = t.layers[layer] || diffs != 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string gguf, arm;
    int n_exp = 32, fd = -1;
    bool perturb = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--experts" && i + 1 < argc) n_exp = std::atoi(argv[++i]);
        else if (a == "--perturb") perturb = true;
        else if (a == "--arm" && i + 2 < argc) { arm = argv[++i]; fd = std::atoi(argv[++i]); }   // internal: one arm
        else if (gguf.empty() && a[0] != '-') gguf = a;
        else { gguf.clear(); break; }
    }
    if (gguf.empty() || n_exp < 1) {
        std::fprintf(stderr, "usage: p40_expert_bitwise_test <first shard .gguf> [--experts N (32)] [--perturb]\n");
        return 2;
    }
    if (!arm.empty()) {
        try {
            return run_arm(gguf, arm == "on", n_exp, perturb, fd);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "p40_expert_bitwise_test: %s\n", e.what());
            return 2;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    int fds[2][2];
    pid_t pid[2];
    for (int a = 0; a < 2; ++a) {   // arm 0: SAGUARO_P40_EXPERT=0 (the old path), arm 1: PR #25's
        if (pipe(fds[a]) != 0) { std::perror("pipe"); return 2; }
        pid[a] = fork();
        if (pid[a] < 0) { std::perror("fork"); return 2; }
        if (pid[a] == 0) {
            close(fds[a][0]);
            if (a == 1) close(fds[0][0]);
            std::vector<std::string> args = {"/proc/self/exe", gguf, "--experts", std::to_string(n_exp), "--arm",
                                             a ? "on" : "off", std::to_string(fds[a][1])};
            if (perturb) args.push_back("--perturb");
            std::vector<char*> av;
            for (auto& s : args) av.push_back(s.data());
            av.push_back(nullptr);
            execv(av[0], av.data());
            std::perror("execv");
            _exit(2);
        }
        close(fds[a][1]);
    }
    std::printf("p40_expert_bitwise_test: %s, %d experts a layer, %zu windows a layer%s\n", gguf.c_str(), n_exp,
                sizeof kWins / sizeof kWins[0], perturb ? " (--perturb: one word of the on arm +1 ulp, must FAIL)" : "");
    std::map<std::string, Tally> roles;
    bool proto = true;
    int skipped = 0;
    std::vector<uint32_t> ra, rb;
    for (;;) {
        Hdr ha{}, hb{};
        const bool ga = read_all(fds[0][0], &ha, sizeof ha), gb = read_all(fds[1][0], &hb, sizeof hb);
        if (!ga && !gb) break;
        if (ga != gb || std::memcmp(&ha, &hb, sizeof ha) != 0) { proto = false; break; }
        if (ha.skip) {
            std::printf("  layer %2d: skipped (not a Qwen4 2048 x 512 expert layer this test can run: gate %s, down %s)\n", ha.layer,
                        ha.gu >= 0 ? tname(ha.gu) : "-", ha.dt >= 0 ? tname(ha.dt) : "-");
            ++skipped;
            continue;
        }
        const size_t n = (size_t) ha.n_gu + ha.n_out;
        ra.resize(n); rb.resize(n);
        if (!read_all(fds[0][0], ra.data(), n * 4) || !read_all(fds[1][0], rb.data(), n * 4)) { proto = false; break; }
        const std::string gk = std::string(tname(ha.gu)) + " gate/up" + (p40_gu(ha.gu) ? "" : " (control)");
        const std::string dk = std::string(tname(ha.dt)) + " down" + (p40_dn(ha.dt) ? "" : " (control)");
        long long dg = 0, dd = 0;
        compare(roles[gk], ha.layer, ra.data(), rb.data(), ha.n_gu, dg);
        compare(roles[dk], ha.layer, ra.data() + ha.n_gu, rb.data() + ha.n_gu, ha.n_out, dd);
        if (dg || dd)
            std::printf("  layer %2d window %2d tok gy %2d: %lld gate/up and %lld down words differ%s\n", ha.layer, ha.n_tok, ha.gy,
                        dg, dd, dg && dd ? " (the down rows' input differed too)" : "");
    }
    int st[2] = {0, 0};
    for (int a = 0; a < 2; ++a) {
        close(fds[a][0]);
        int ws = 0;
        waitpid(pid[a], &ws, 0);
        st[a] = WIFEXITED(ws) ? WEXITSTATUS(ws) : 2;
    }
    if (st[0] == 77 && st[1] == 77) return 77;
    if (st[0] || st[1] || !proto) {
        std::printf("p40_expert_bitwise_test: ERROR (arm exit codes %d / %d%s)\n", st[0], st[1], proto ? "" : ", the record streams disagree");
        return 2;
    }
    std::printf("%-26s %7s %6s %12s %10s %11s %11s\n", "role", "layers", "calls", "words", "mismatch", "max abs", "max rel");
    long long bad = 0, covered = 0;
    for (const auto& [name, t] : roles) {
        std::printf("%-26s %7zu %6lld %12lld %10lld", name.c_str(), t.layers.size(), t.calls, t.words, t.diffs);
        if (t.diffs) std::printf(" %11.3e %11.3e%s", t.max_abs, t.max_rel, t.nan_diffs ? "  (+NaN words)" : "");
        std::printf("\n");
        bad += t.diffs;
        if (name.find("(control)") == std::string::npos) covered += t.calls;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!covered) {
        std::printf("p40_expert_bitwise_test: SKIP (no Q5_K / Q6_K gate/up or Q6_K down layer in this file; %d skipped)\n", skipped);
        return 77;
    }
    std::printf("p40_expert_bitwise_test: %s (%lld words differ, %.1f s)\n", bad ? "FAIL" : "PASS - every output bit-identical", bad, secs);
    return bad ? 1 : 0;
}
