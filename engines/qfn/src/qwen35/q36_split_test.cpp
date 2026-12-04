// q36_split_test.cpp - the --split-gpus split balanced by a prompt read's cost (q36_split.hpp), without a GPU.
#include "q36_split.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++fails;
}
std::string str(const std::vector<int>& c) {
    std::string s;
    for (size_t i = 0; i < c.size(); ++i) s += (i ? "," : "") + std::to_string(c[i]);
    return s;
}
// Qwen4-35B-A3B (the GGUF's parameter counts): 40 layers, full attention every 4th (3, 7, ..), 256 experts of 8, the MTP block
q36split::Shape qwen4_35b(bool mtp = true) {
    q36split::Shape s;
    s.L = 40;
    for (int l = 0; l < s.L; ++l) {
        const bool at = l % 4 == 3;
        s.attn.push_back(at ? 1 : 0);
        s.w_rest.push_back(at ? 40697856.0 : 45842432.0);
        s.w_ex.push_back(805306368.0);
    }
    s.share = 8.0 / 256.0;
    s.n_head = 16;
    s.head_dim = 256;
    s.idx_heads = 4;
    s.idx_dim = 128;
    s.idx_block = 4;
    s.idx_top_k = 2048;
    s.mtp = mtp ? 53280768.0 + s.share * 805306368.0 : 0.0;
    return s;
}
struct Run {
    q36split::Plan p;
    double even_worst = 0;
    std::vector<int> even;
};
Run plan(const q36split::Shape& s, int n, std::vector<double> speed, int first_min = 2, double ctx = 1048576.0,
         std::function<bool(int, int, int)> fits = nullptr) {
    const double att_w = 12.0, depth = std::min(ctx, 65536.0) / 2.0;
    const std::vector<double> lc = q36split::layer_costs(s, depth, att_w);
    auto stage = [&](int d, int a, int b) { return q36split::stage_cost(s, lc, speed, n, d, a, b, att_w, depth); };
    if (!fits) fits = [](int, int, int) { return true; };
    Run r;
    r.even = q36split::even_split(n, s.L, first_min);
    r.p = q36split::balance(n, s.L, first_min, r.even, stage, fits);
    for (int d = 0, a = 0; d < n; a += r.even[(size_t) d], ++d) r.even_worst = std::max(r.even_worst, stage(d, a, a + r.even[(size_t) d]));
    return r;
}
int attn_in(const q36split::Shape& s, const std::vector<int>& c, int d) {
    int a = 0;
    for (int k = 0; k < d; ++k) a += c[(size_t) k];
    int n = 0;
    for (int l = a; l < a + c[(size_t) d]; ++l) n += s.attn[(size_t) l];
    return n;
}
}  // namespace

int main() {
    const q36split::Shape q = qwen4_35b();
    {   // 4 T4: measured 10,10,10,10 2050 tok/s, 11,11,10,8 2235 (64K read): the last card (MTP + 3 attention) was the slowest
        const Run r = plan(q, 4, {1, 1, 1, 1});
        const std::vector<int>& c = r.p.cnt;
        check(r.p.ok, "4 T4: a plan");
        check(c == std::vector<int>({10, 11, 11, 8}) || c == std::vector<int>({11, 11, 10, 8}) ||
                  c == std::vector<int>({11, 10, 11, 8}),
              "4 T4 Qwen4 35B lands near 11,11,10,8: " + str(c));
        check(attn_in(q, c, 3) == 2, "4 T4: the last card (MTP) 2 attention layers");
        check(r.p.worst < r.even_worst * 0.95, "4 T4: the slowest card at least 5 % below the even split's");
    }
    {   // 2 T4: the MTP card gives up layers
        const Run r = plan(q, 2, {1, 1});
        check(r.p.ok && r.p.cnt[1] < r.p.cnt[0], "2 T4: the last (MTP) card fewer layers: " + str(r.p.cnt));
        check(r.p.worst <= r.even_worst, "2 T4: no worse than even");
    }
    {   // 3 cards
        const Run r = plan(q, 3, {1, 1, 1});
        int sum = 0;
        for (int v : r.p.cnt) sum += v;
        check(r.p.ok && sum == 40 && r.p.worst <= r.even_worst, "3 cards: a full split no worse than even: " + str(r.p.cnt));
    }
    {   // a mixed pair: the faster card takes more (the first twice as fast, then the second)
        const Run a = plan(q, 2, {1.0, 0.5});
        const Run b = plan(q, 2, {0.5, 1.0});
        check(a.p.ok && a.p.cnt[0] > b.p.cnt[0], "mixed pair: the faster card more layers: fast first " + str(a.p.cnt) +
                                                       ", fast second " + str(b.p.cnt));
        check(a.p.cnt[0] > 20 && b.p.cnt[1] > 20, "mixed pair: the faster card more than half");
    }
    {   // a dense-like / uniform model (no attention layers, no MTP): the even split
        q36split::Shape u = qwen4_35b(false);
        for (auto& v : u.attn) v = 0;
        const Run r = plan(u, 4, {1, 1, 1, 1}, 1);
        check(r.p.ok && r.p.cnt == r.even, "uniform layers: the even split: " + str(r.p.cnt));
        check(r.p.moved == 0, "uniform layers: nothing moved");
    }
    {   // VRAM: a card that holds at most 10 layers' experts; none fitting -> no plan (the caller keeps its own)
        const Run r = plan(q, 4, {1, 1, 1, 1}, 2, 1048576.0, [](int d, int a, int b) { return d != 0 || b - a <= 9; });
        check(r.p.ok && r.p.cnt[0] <= 9, "VRAM: the first card's limit holds: " + str(r.p.cnt));
        const Run z = plan(q, 4, {1, 1, 1, 1}, 2, 1048576.0, [](int, int a, int b) { return b - a <= 9; });
        check(!z.p.ok, "VRAM: no split fits -> no plan");
    }
    {   // a short context: attention is cheap, the split stays near even (the MTP card still a little lighter)
        const Run r = plan(q, 4, {1, 1, 1, 1}, 2, 4096.0);
        int dev = 0;
        for (size_t d = 0; d < 4; ++d) dev += std::abs(r.p.cnt[d] - r.even[d]);
        check(r.p.ok && dev <= 4, "4K context: near even: " + str(r.p.cnt));
    }
    {   // the first card's minimum (the PLE layer) holds
        const Run r = plan(q, 4, {0.2, 1, 1, 1}, 5);
        check(r.p.ok && r.p.cnt[0] >= 5, "first_min: the first card keeps its PLE layers: " + str(r.p.cnt));
    }
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
