// The kernels of the setting sm61_prompt_mmq against llama.cpp's mul_mat_q, memcmp of whole outputs, both through
// Context::run as the prompt path calls it: the setting off gives the reference, on the new kernel.  Random and extreme
// blocks, every token count at which a tile ends, 1 to 16 experts, permuted rows, experts gathered and in place.
// Two runs of one kernel would agree too, so the launch counters must show none of the new kernels in the reference and
// one in the other run, and in the control one flipped bit of one weight must show.  Exit 77 without a P40.
#include "../prefill/mul_mat_q_scalar.hpp"

#include "saguaro_qfn/core/kernel_settings.hpp"
#include "saguaro_qfn/core/mem_route.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace sm61_test;
using namespace strata::prefill;
using sm61::Kernel;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    size_t n;
    explicit Dev(size_t bytes) : n(bytes) { ck(strata::mem_route::routed_cudaMalloc(&p, n), "cudaMalloc"); }
    template <class T> explicit Dev(const std::vector<T>& v) : Dev(v.size() * sizeof(T)) { set(v); }
    ~Dev() { strata::mem_route::routed_cudaFree(p); }
    Dev(const Dev&) = delete;
    template <class T> void set(const std::vector<T>& v) {
        ck(cudaMemcpy(p, v.data(), n, cudaMemcpyHostToDevice), "upload");
        ck(cudaDeviceSynchronize(), "upload");
    }
    template <class T> std::vector<T> host() const {
        std::vector<T> v(n / sizeof(T));
        ck(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost), "download");
        return v;
    }
};

struct Type { int id; const char* name; };
static const Type kTypes[] = {
    {sm61::kQ8_0, "Q8_0"}, {sm61::kQ6_K, "Q6_K"}, {sm61::kQ5_K, "Q5_K"}, {sm61::kQ4_K, "Q4_K"}};

static int64_t launched(int type) {
    if (type == sm61::kQ8_0) return sm61::launches(Kernel::Q8_0_96) + sm61::launches(Kernel::Q8_0_64);
    return sm61::launches(type == sm61::kQ6_K ? Kernel::Q6_K : type == sm61::kQ5_K ? Kernel::Q5_K : Kernel::Q4_K);
}
static int64_t launched_any() {
    int64_t n = 0;
    for (const Type& t : kTypes) n += launched(t.id);
    return n;
}

struct Call {
    int64_t rows, cols;         // of one expert's weights
    std::vector<int> tokens;    // each expert's
    int64_t max_rows = 1000, opt_rows = 0;
    bool extreme = false, in_place = false;
};

// One call's inputs, on the card and here, and the ways to run it
struct Case {
    static constexpr int64_t kPad = 3;   // floats after each output row, which must stay as they are
    const Type t;
    const Call c;
    const int n = (int) c.tokens.size();
    std::vector<int32_t> bounds{0}, ids;
    int64_t total, ld = c.rows + kPad;
    std::vector<uint8_t> w;
    size_t expert, row;                  // bytes of one expert's weights, and of one of its rows
    std::unique_ptr<Dev> dbounds, dids, xq;

    Case(const Type& type, const Call& call, std::mt19937& rng, cudaStream_t s) : t(type), c(call) {
        for (int k : c.tokens) bounds.push_back(bounds.back() + k);
        total = bounds.back();
        ids.resize((size_t) total);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), rng);
        ids.resize((size_t) (total + mmq::ids_pad() + 1000), 0);
        w = random_weights(t.id, n * c.rows, c.cols, c.extreme, rng);
        expert = w.size() / (size_t) n;
        row = expert / (size_t) c.rows;
        dbounds = std::make_unique<Dev>(bounds);
        dids = std::make_unique<Dev>(ids);
        // extreme activations: +-10000, so that every code is +-127, and each fourth token all zeros
        std::vector<float> x((size_t) (std::max<int64_t>(total, 1) * c.cols));
        std::normal_distribution<float> normal;
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = !c.extreme ? normal(rng) : i / (size_t) c.cols % 4 == 3 ? 0.0f : rng() & 1 ? 1e4f : -1e4f;
        const Dev dx(x);
        xq = std::make_unique<Dev>(mmq::q8_bytes(std::max<int64_t>(total, 1), c.cols));
        if (total) mmq::quantize((const float*) dx.p, nullptr, xq->p, t.id, c.cols, c.cols, total, s);
        ck(cudaStreamSynchronize(s), "quantize");
    }

    // The whole output as bits.  It starts as NaNs and is one row longer than the call, so a stray write shows
    std::vector<uint32_t> run(mmq::Context& ctx, cudaStream_t s, const std::vector<uint8_t>& weights, bool setting,
                              bool in_place) const {
        // in place: the experts in reverse order, 256 bytes and more apart
        const size_t slot = in_place ? (expert + 511) / 256 * 256 : expert;
        std::vector<uint8_t> placed(slot * (size_t) n + 4096);
        Dev dw(placed.size());
        mmq::WeightTab tab;
        for (int z = 0; z < n; ++z) {
            const size_t at = slot * (size_t) (in_place ? n - 1 - z : z);
            std::copy_n(&weights[expert * (size_t) z], expert, &placed[at]);
            tab.p[z] = (const uint8_t*) dw.p + at;
        }
        dw.set(placed);
        const Dev out(std::vector<uint32_t>((size_t) ((total + 1) * ld), 0x7FC0BEEFu));
        mmq::Product p;
        p.type = t.id; p.w_rows = c.rows; p.w_cols = c.cols; p.n = n;
        if (in_place) p.tab = &tab;
        else { p.w = dw.p; p.expert_bytes = expert; }
        p.xq = xq->p; p.bounds = (const int32_t*) dbounds->p; p.ids = (const int32_t*) dids->p;
        p.total_rows = total; p.max_rows = c.max_rows; p.opt_rows = c.opt_rows;
        p.dst = (float*) out.p; p.ld_dst = ld;
        strata::core::kernel_switches().sm61_prompt_mmq = setting;
        ctx.run(p, s);
        ck(cudaStreamSynchronize(s), "run");
        return out.host<uint32_t>();
    }
};

struct Tally { int calls = 0, ran = 0, same = 0; };

// The setting off against on.  Counts the calls on which this type's kernel ran, once and no other, and the calls with
// equal outputs; returns mul_mat_q's.
static std::vector<uint32_t> compare(const Case& k, mmq::Context& ctx, cudaStream_t s, Tally& tally) {
    const int64_t before = launched_any();
    const std::vector<uint32_t> want = k.run(ctx, s, k.w, false, false);
    if (launched_any() != before) throw std::runtime_error("a new kernel ran with the setting off");
    const int64_t mine = launched(k.t.id);
    const std::vector<uint32_t> got = k.run(ctx, s, k.w, true, k.c.in_place);
    ++tally.calls;
    tally.ran += launched(k.t.id) == mine + 1 && launched_any() == before + 1;
    tally.same += got == want;
    if (got != want && tally.calls - tally.same <= 3) {
        const auto at = std::mismatch(want.begin(), want.end(), got.begin()).first - want.begin();
        std::printf("  %s %lldx%lld, %d experts%s%s: output row %lld, float %lld differs\n", k.t.name,
                    (long long) k.c.rows, (long long) k.c.cols, k.n, k.c.in_place ? ", in place" : "",
                    k.c.extreme ? ", extreme" : "", (long long) (at / k.ld), (long long) (at % k.ld));
    }
    return want;
}

// The control: with the lowest bit of one code flipped in weight row 5 of the last expert, float 5 of that expert's
// outputs changes, and nothing else does
static bool control(const Case& k, mmq::Context& ctx, cudaStream_t s, const std::vector<uint32_t>& want) {
    const size_t code = k.t.id == sm61::kQ8_0 ? 2 : k.t.id == sm61::kQ6_K ? 0 : k.t.id == sm61::kQ5_K ? 48 : 16;
    std::vector<uint8_t> flipped = k.w;
    flipped[k.expert * (size_t) (k.n - 1) + 5 * k.row + code] ^= 1;
    const std::vector<uint32_t> got = k.run(ctx, s, flipped, true, k.c.in_place);
    bool hit = false, stray = false;
    for (int64_t r = 0; r < k.total; ++r)
        for (int64_t i = 0; i < k.ld; ++i) {
            const size_t at = (size_t) (k.ids[(size_t) r] * k.ld + i);
            if (got[at] != want[at]) (i == 5 && r >= k.bounds[(size_t) k.n - 1] ? hit : stray) = true;
        }
    return hit && !stray;
}

// The scalar mul_mat_q, on which the CPU test rests, against the card's
static bool scalar_agrees(const Case& k, const std::vector<uint32_t>& want) {
    const std::vector<uint8_t> xq = k.xq->host<uint8_t>();
    for (int z = 0; z < k.n; ++z)
        for (int64_t r = k.bounds[(size_t) z]; r < k.bounds[(size_t) z + 1]; ++r)
            for (int64_t i = 0; i < k.c.rows; ++i) {
                const Token y{&xq[(size_t) r * 144], k.total};
                const float v = mul_mat_q_scalar(k.t.id, &k.w[k.expert * (size_t) z + k.row * (size_t) i], k.c.cols, y);
                if (std::memcmp(&v, &want[(size_t) (k.ids[(size_t) r] * k.ld + i)], 4) != 0) return false;
            }
    return true;
}

// Every way a tile of 64, 88 or 96 tokens, and its groups of 8, can end
static const std::vector<int> kEdges = {0, 1, 7, 8, 9, 63, 64, 65, 87, 88, 89, 95, 96, 97, 1000};

static std::vector<Call> calls(std::mt19937& rng) {
    std::vector<Call> v;
    for (const bool extreme : {false, true}) {
        std::vector<int> all = kEdges;
        all.push_back(0);
        v.push_back({128, 256, all, 1000, 0, extreme});
        for (int k : kEdges) v.push_back({256, 512, {k}, 1000, 0, extreme});   // alone: the tile's end is the call's
        for (int k : {64, 97, 128}) v.push_back({256, 512, {k}, k, 0, extreme});   // ... and the launch grid's
        for (int n = 2; n <= 16; ++n) {
            std::vector<int> some((size_t) n);
            for (int& k : some) k = kEdges[rng() % kEdges.size()];
            v.push_back({384, 768, some, 1000, 0, extreme});
        }
        v.push_back({1024, 2048, {97, 1000, 500}, 1000, 0, extreme});          // Qwen4's experts
        v.push_back({2048, 512, {1000, 88, 0, 641}, 1000, 0, extreme});
        v.push_back({1024, 2048, {1000}, 1000, 0, extreme});                   // one matrix for Q8_0's wide kernel
        v.push_back({256, 512, {40, 65}, 65, 64, extreme});                    // the tile chosen for fewer rows
    }
    return v;
}

static bool check(const Type& t, bool in_place, int card, mmq::Context& ctx, cudaStream_t s, std::mt19937& rng) {
    if (in_place && !mmq::tab_fits(t.id, 256)) throw std::runtime_error("this build cannot read experts in place");
    // calls the new kernels do not take: mul_mat_q runs them, the process goes on
    std::vector<Call> not_ours = {{256, 512, {40, 7}, 40}};
    if (in_place && t.id == sm61::kQ8_0) not_ours.push_back({256, 512, {1000, 7}, 1000});
    Tally left;
    for (Call& c : not_ours) {
        c.in_place = in_place;
        compare(Case(t, c, rng, s), ctx, s, left);
    }
    bool ok = left.same == left.calls && left.ran == 0;
    std::printf("%-4s card %d %s %s: %d calls left to mul_mat_q\n", ok ? "ok" : "FAIL", card, t.name,
                in_place ? "in place" : "gathered", left.calls);
    if (in_place && t.id == sm61::kQ8_0) return ok;

    const int64_t wide = sm61::launches(Kernel::Q8_0_96), narrow = sm61::launches(Kernel::Q8_0_64);
    Tally tally;
    for (Call& c : calls(rng)) {
        c.in_place = in_place;
        compare(Case(t, c, rng, s), ctx, s, tally);
    }
    const Case small(t, {128, 512, {9, 97}, 97, 0, false, in_place}, rng, s);
    const std::vector<uint32_t> want = compare(small, ctx, s, tally);
    const bool seen = control(small, ctx, s, want), scalar = scalar_agrees(small, want);
    const bool both = t.id != sm61::kQ8_0
                      || (sm61::launches(Kernel::Q8_0_96) > wide && sm61::launches(Kernel::Q8_0_64) > narrow);
    const bool pass = tally.ran == tally.calls && tally.same == tally.calls && seen && scalar && both;
    std::printf("%-4s card %d %s %s: %d calls, %d ran the new kernel, %d identical to mul_mat_q; control %s%s%s\n",
                pass ? "ok" : "FAIL", card, t.name, in_place ? "in place" : "gathered", tally.calls, tally.ran,
                tally.same, seen ? "seen" : "NOT SEEN", scalar ? "" : "; THE SCALAR mul_mat_q DIFFERS",
                both ? "" : "; not both widths ran");
    return ok && pass;
}

int main() try {
    int cards = 0, checked = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess) cards = 0;
    bool ok = true;
    for (int card = 0; card < cards; ++card) {
        cudaDeviceProp d{};
        ck(cudaGetDeviceProperties(&d, card), "properties");
        if (d.major != 6 || d.minor != 1 || d.multiProcessorCount != 30) continue;
        ck(cudaSetDevice(card), "cudaSetDevice");
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        mmq::Context ctx;
        std::mt19937 rng(20261223);
        for (const Type& t : kTypes)
            for (const bool in_place : {false, true}) ok &= check(t, in_place, card, ctx, s, rng);
        ck(cudaStreamDestroy(s), "stream");
        ++checked;
    }
    if (!checked) {
        std::puts("needs a Tesla P40: skipped");
        return 77;
    }
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::printf("FAIL %s\n", e.what());
    return 1;
}
