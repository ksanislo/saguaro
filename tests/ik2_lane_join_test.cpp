// tests/ik2_lane_join_test.cpp - ik2-lane-145 step 5: the joined step's lane split on the CPU - the rows split
// between the lane and the card give the same sums as all on one side (the fake card: ik2_exact.h's row_dot and
// swiglu taken as they are - the reference the off_gate_up_x / off_down_x kernels match, and the lane's own rows
// the same bits by ik2_exact.h's rule, every form against the reference here), 1 / 2 / 4 chats' rows in one pass
// as par_step's lane branch runs them, and a give-way between two steps moving an expert from the card's side to
// the lane's - and an admitted expert back - without moving a sum.  The lane's side is saguaro-ik2's own lane
// rows (src/ik2/ik2_lane.cpp's rows(), the Server's arithmetic, cut into the Server's pieces); the card's side
// the reference's; the join's plumbing - which pick goes where by the cache's held set, the weights, the
// combine's sum - as ik2_main.cu's par_step lane branch and route_token / moe_combine_conv run it.  The real
// card's rows are the kernels' on a card (tests/ik2_off_test.cu holds them to this reference - a card run owed);
// the lane's F32 rows' own arithmetic against the card's is tests/ik2_lane_parity_test.cpp's (step 4).  No GPU.
#include "../src/ik2/ik2_exact.h"
#include "../src/ik2/ik2_lane.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail, std::printf("FAIL: %s\n", what);
}

constexpr int C = 256, F = 128, E = 8, K = 8;   // (a small geometry: the test is the split's plumbing, and
                                                //  C / F multiples of 64 as NVFP4's rows need)
constexpr float gcap = 4.0f, ucap = 25.0f;

// One expert's gate | up | down as a LayerW's base holds them (ik2_lane.hpp's layout: up at +off_up, down at
// +off_down), NVFP4's rows as a file holds them.
struct Expert {
    std::vector<uint8_t> w;
    size_t off_up = 0, off_down = 0;
    const uint8_t* base() const { return w.data(); }
    const uint8_t* up() const { return w.data() + off_up; }
    const uint8_t* down() const { return w.data() + off_down; }
};

Expert make_expert(std::mt19937& rng) {
    Expert x;
    const size_t rb_gu = ik2::x::row_bytes(ik2::x::kNVFP4, C), rb_dn = ik2::x::row_bytes(ik2::x::kNVFP4, F);
    x.w.resize((size_t) F * rb_gu * 2 + (size_t) C * rb_dn);
    for (auto& b : x.w) b = (uint8_t) rng();
    // (the scales finite and mid-range as a file has them, as ik2_cpu_test's are: the gate's and up's F rows,
    //  then the down's C rows - each row's blocks at the row's own offset, gate and up C / 64 blocks of 36
    //  bytes, down F / 64)
    for (size_t r = 0; r < (size_t) F * 2 + C; ++r) {
        const bool gu = r < (size_t) F * 2;
        const int nb = gu ? C / 64 : F / 64;
        const size_t off = gu ? r * rb_gu : (size_t) F * 2 * rb_gu + (r - (size_t) F * 2) * rb_dn;
        uint8_t* b = x.w.data() + off;
        for (int i = 0; i < nb; ++i, b += 36)
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) (0x20 + rng() % 0x30);
    }
    x.off_up = (size_t) F * rb_gu, x.off_down = (size_t) F * rb_gu * 2;
    return x;
}

// One row's picks as route_token fills them: the experts, their gate / up scales, the combine's weights and
// inv (route_token's inv[pos] = pos - the combine reads y through it).
struct Row {
    std::vector<float> x;
    int e[K];
    float sg[K], su[K], wt[K];
    int inv[K];
};

Row make_row(std::mt19937& rng, int t) {
    Row r;
    r.x.resize(C);
    std::uniform_real_distribution<float> ux(-2.0f, 2.0f);
    for (auto& v : r.x) v = ux(rng);
    for (int k = 0; k < K; ++k) {
        r.e[k] = (t * 3 + k * 5 + t * k) % E;
        r.sg[k] = 0.8f + 0.05f * k, r.su[k] = 1.1f - 0.03f * k;
        r.wt[k] = 1.0f / (k + 1);
        r.inv[k] = k;
    }
    return r;
}

// One side's rows of one pick: h = swiglu(gate . x * sg, up . x * su) (the card's off_gate_up_x's own steps,
// the Server's compute's own), y = down . h (off_down_x's, the Server's down pieces').  `lane`: the lane's
// rows() cut into the Server's pieces (kGuRows 32 / kDownRows 48, ik2_lane.cpp); false: the reference's
// row_dot, row by row - the card's kernel's rows.  Both are ik2_exact.h's sums - the same bits by the
// header's rule.
void pick_rows(const Expert& x, const Row& r, int k, bool lane, float* y) {
    const int ty = ik2::x::kNVFP4;
    std::vector<float> g(F), u(F), h(F);
    if (lane) {
        for (int r0 = 0; r0 < F; r0 += 32) {
            const int r1 = std::min(F, r0 + 32);
            ik2::lane::rows(ty, x.base(), C, r0, r1, r.x.data(), g.data() + r0);
            ik2::lane::rows(ty, x.up(), C, r0, r1, r.x.data(), u.data() + r0);
        }
        for (int i = 0; i < F; ++i)
            h[i] = ik2::x::swiglu(ik2::x::mul(g[i], r.sg[k]), ik2::x::mul(u[i], r.su[k]), gcap, ucap);
        for (int r0 = 0; r0 < C; r0 += 48) {
            const int r1 = std::min(C, r0 + 48);
            ik2::lane::rows(ty, x.down(), F, r0, r1, h.data(), y + r0);
        }
    } else {
        const size_t rb_gu = ik2::x::row_bytes(ty, C), rb_dn = ik2::x::row_bytes(ty, F);
        for (int i = 0; i < F; ++i) {
            const float gv = ik2::x::row_dot(ty, x.base() + (size_t) i * rb_gu, C, r.x.data());
            const float uv = ik2::x::row_dot(ty, x.up() + (size_t) i * rb_gu, C, r.x.data());
            h[i] = ik2::x::swiglu(ik2::x::mul(gv, r.sg[k]), ik2::x::mul(uv, r.su[k]), gcap, ucap);
        }
        for (int c = 0; c < C; ++c) y[c] = ik2::x::row_dot(ty, x.down() + (size_t) c * rb_dn, F, h.data());
    }
}

// The combine's sum, as moe_combine_conv_kernel's first loop runs it: a[c] += wt[k] * y[inv[k] * C + c].
void combine(const std::vector<float>& y, const Row& r, std::vector<float>& a) {
    a.assign(C, 0.0f);
    for (int k = 0; k < K; ++k)
        for (int c = 0; c < C; ++c) a[c] += r.wt[k] * y[(size_t) r.inv[k] * C + c];
}

}  // namespace

int main() {
    std::mt19937 rng(20261231);   // (ik2-lane-145's own seed: the picks and the rows below are these)
    std::vector<Expert> ex(E);
    for (auto& x : ex) x = make_expert(rng);
    const int Ts[3] = {1, 2, 4};   // (1 / 2 / 4 chats' rows in one pass)

    std::printf("ik2_lane_join_test: C %d, F %d, %d experts, K %d picks a row, the lane's rows %s\n", C, F, E, K,
                ik2::lane::rows_form());

    // (the forms this CPU runs: every one against the reference, bit for bit - ik2_exact.h's rule, the
    //  Server's rows whichever form runs them)
    const char* forms[3] = {"avx512", "avx2", "scalar"};
    std::vector<const char*> ran;
    for (const char* f : forms)
        if (ik2::lane::rows_force(f)) ran.push_back(f);
    expect(!ran.empty(), "the lane runs at least the scalar form");

    for (const char* form : ran) {
        ik2::lane::rows_force(form);
        for (int ti = 0; ti < 3; ++ti) {
            const int T = Ts[ti];
            std::vector<Row> rows(T);
            for (int t = 0; t < T; ++t) rows[t] = make_row(rng, t + 100 * ti);

            // (both sides' rows of every pick, once: the give-way below moves experts between the sides, the
            //  rows themselves do not move)
            std::vector<std::vector<float>> yc((size_t) T * K, std::vector<float>(C)),
                yl((size_t) T * K, std::vector<float>(C));
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < K; ++k) {
                    pick_rows(ex[rows[t].e[k]], rows[t], k, false, yc[(size_t) t * K + k].data());
                    pick_rows(ex[rows[t].e[k]], rows[t], k, true, yl[(size_t) t * K + k].data());
                }

            // (the steps: the cache's held set moves between them - a give-way takes an expert out (its picks
            //  the lane's), an admission brings one back (the card's again); an expert the lane computed is
            //  still fetched for the next steps, so it may be a hit again)
            const bool held_steps[3][E] = {
                {true, true, true, true, false, false, false, false},   // step 1: four held
                {true, false, true, true, false, false, false, false},   // step 2: the give-way took one out
                {true, true, true, true, true, false, false, false},   // step 3: it is fetched again, one admitted
            };
            for (int step = 0; step < 3; ++step) {
                const bool* held = held_steps[step];
                std::vector<std::vector<float>> a_split(T), a_card(T), a_lane(T);
                std::vector<float> ys((size_t) K * C);
                int n_lane = 0;
                for (int t = 0; t < T; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const bool card = held[rows[t].e[k]];
                        const std::vector<float>& src = card ? yc[(size_t) t * K + k] : yl[(size_t) t * K + k];
                        std::copy(src.begin(), src.end(), ys.begin() + (size_t) k * C);
                        if (!card) ++n_lane;
                    }
                    combine(ys, rows[t], a_split[t]);
                    for (int k = 0; k < K; ++k)
                        std::copy(yc[(size_t) t * K + k].begin(), yc[(size_t) t * K + k].end(),
                                  ys.begin() + (size_t) k * C);
                    combine(ys, rows[t], a_card[t]);
                    for (int k = 0; k < K; ++k)
                        std::copy(yl[(size_t) t * K + k].begin(), yl[(size_t) t * K + k].end(),
                                  ys.begin() + (size_t) k * C);
                    combine(ys, rows[t], a_lane[t]);
                }
                // (the two sides' rows are the same bits - ik2_exact.h's rule, every form against the
                //  reference here - so the split's sums are the sums all on one side, to the bit)
                bool same_rows = true, same_sums = true;
                for (size_t i = 0; i < yc.size() && same_rows; ++i)
                    for (int c = 0; c < C; ++c)
                        if (yc[i][c] != yl[i][c]) {
                            same_rows = false;
                            break;
                        }
                for (int t = 0; t < T && same_sums; ++t)
                    for (int c = 0; c < C; ++c)
                        if (a_split[t][c] != a_card[t][c] || a_split[t][c] != a_lane[t][c]) {
                            same_sums = false;
                            break;
                        }
                char what[192];
                std::snprintf(what, sizeof what, "form %s: %d chat(s), step %d (%d of %d picks to the lane): the "
                                                 "two sides' rows are the same bits",
                              form, T, step + 1, n_lane, T * K);
                expect(same_rows, what);
                std::snprintf(what, sizeof what, "form %s: %d chat(s), step %d: the split's sums are the sums "
                                                 "all on one side, to the bit",
                              form, T, step + 1);
                expect(same_sums, what);
            }
        }
    }

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "ok  ", g_checks, g_fail);
    return g_fail ? 1 : 0;
}