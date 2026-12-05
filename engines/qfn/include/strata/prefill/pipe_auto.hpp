// include/strata/prefill/pipe_auto.hpp - `--prefill-pipe auto`: a layer split's b/a measured from the prompt reads the
// engine does anyway.  Pure (no GPU), so it is unit tested on synthetic timings (pipe_auto_test).
//
// Prefill::pipeline_chunk sizes a split's prompt chunks by r = b/a: a stage-chunk costs b + a C (b fixed per chunk:
// the expert gather / dequant, or the experts streamed over PCIe; a per token).  r differs by an order of magnitude
// between PCs (~500 on 2 x P40 with every expert in VRAM, issue #4; 1536 / 6144 on 4 x T4 Qwen3.8-Flash-Next Q4 / Q8),
// so a number written by the setup is right only on the PC it was measured on.  Here every stage times its own chunks
// (host wall from the chunk's start to its hand-off sync, which the stage waits for anyway) and fits
//     ms = b + a C + e C D        (D: the chunk's mid position in 1K tokens; e: attention's growth with depth)
// robustly (relative residuals, Huber then Tukey reweighting: a chunk slowed by a decode beside it is dropped).  The
// stages' sums give r(D) = sum b / (sum a + sum e D).  Settled once the chunks span enough sizes; after that a slow
// EWMA follows drift and the value in force moves only when it is 15 % off, so a prompt's chunks stay put.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <vector>

namespace strata::prefill::pipe_auto {

/// One stage-chunk: its tokens, its mid position in 1K tokens, its wall time in ms.
struct Obs {
    double tokens = 0, depth_k = 0, ms = 0;
};

/// A stage's fit: ms = b + a C + e C D (a, e per token; D in 1K tokens).
struct Fit {
    bool ok = false;
    double b = 0, a = 0, e = 0;
    int used = 0;   ///< observations the robust weights kept
};

constexpr int kMinObs = 6;            // a stage's fit needs this many chunks ...
constexpr double kMinSpread = 1.25;   // ... whose sizes' 80th percentile is this much above the 20th

namespace detail {
inline bool solve(int k, double M[3][3], double v[3], double x[3]) {
    for (int c = 0; c < k; ++c) {
        int p = c;
        for (int r = c + 1; r < k; ++r)
            if (std::fabs(M[r][c]) > std::fabs(M[p][c])) p = r;
        if (!(std::fabs(M[p][c]) > 1e-12)) return false;
        if (p != c) {
            for (int j = 0; j < k; ++j) std::swap(M[c][j], M[p][j]);
            std::swap(v[c], v[p]);
        }
        for (int r = c + 1; r < k; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int j = c; j < k; ++j) M[r][j] -= f * M[c][j];
            v[r] -= f * v[c];
        }
    }
    for (int c = k - 1; c >= 0; --c) {
        double s = v[c];
        for (int j = c + 1; j < k; ++j) s -= M[c][j] * x[j];
        x[c] = s / M[c][c];
    }
    return true;
}
inline double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (long) h, v.end());
    double m = v[h];
    if (v.size() % 2 == 0) m = 0.5 * (m + *std::max_element(v.begin(), v.begin() + (long) h));
    return m;
}
// robust weighted least squares on relative residuals; `depth` adds the e column
inline Fit irls(const std::vector<Obs>& o, bool depth) {
    const int k = depth ? 3 : 2;
    const size_t n = o.size();
    std::vector<double> rw(n, 1.0);
    double x[3] = {0, 0, 0};
    for (int it = 0; it < 16; ++it) {
        double M[3][3] = {}, v[3] = {};
        for (size_t i = 0; i < n; ++i) {
            const double c = o[i].tokens / 1024.0;
            const double f[3] = {1.0, c, c * o[i].depth_k};
            const double w = rw[i] / (o[i].ms * o[i].ms);   // relative error: a big chunk counts as much as a small one
            for (int p = 0; p < k; ++p) {
                v[p] += w * f[p] * o[i].ms;
                for (int q = 0; q < k; ++q) M[p][q] += w * f[p] * f[q];
            }
        }
        if (!solve(k, M, v, x)) return {};
        std::vector<double> rel(n), absr(n);
        for (size_t i = 0; i < n; ++i) {
            const double c = o[i].tokens / 1024.0;
            rel[i] = (o[i].ms - (x[0] + x[1] * c + (depth ? x[2] * c * o[i].depth_k : 0.0))) / o[i].ms;
            absr[i] = std::fabs(rel[i]);
        }
        const double s = std::max(0.01, 1.4826 * median(absr));   // (a 1 % floor: exact synthetic data has s = 0)
        for (size_t i = 0; i < n; ++i) {
            const double u = absr[i] / s;
            if (it < 4) rw[i] = u <= 1.345 ? 1.0 : 1.345 / u;   // Huber first (a safe start), then Tukey's bisquare
            else rw[i] = u < 4.685 ? (1 - (u / 4.685) * (u / 4.685)) * (1 - (u / 4.685) * (u / 4.685)) : 0.0;
        }
    }
    Fit f;
    f.b = x[0];
    f.a = x[1] / 1024.0;
    f.e = depth ? x[2] / 1024.0 : 0.0;
    for (double w : rw) f.used += w > 0.1 ? 1 : 0;
    f.ok = f.a > 0.0 && f.used >= kMinObs;
    f.b = std::max(0.0, f.b);
    return f;
}
}  // namespace detail

/// A stage's robust fit of its chunks; !ok when there are too few or their sizes are too alike to tell b from a.
inline Fit fit(const std::vector<Obs>& o) {
    if ((int) o.size() < kMinObs) return {};
    std::vector<double> c;
    for (const Obs& x : o) {
        if (!(x.ms > 0.0) || !(x.tokens > 0.0)) return {};
        c.push_back(x.tokens);
    }
    std::sort(c.begin(), c.end());
    const double lo = c[(c.size() - 1) / 5], hi = c[(c.size() - 1) - (c.size() - 1) / 5];
    if (hi < kMinSpread * lo) return {};
    // the depth term only when depths vary and do not just mirror the sizes (R^2 of C D on [1, C] below 0.9)
    bool depth = false;
    {
        double sd = 0, md = 0;
        for (const Obs& x : o) md += x.depth_k;
        md /= (double) o.size();
        for (const Obs& x : o) sd += (x.depth_k - md) * (x.depth_k - md);
        if (std::sqrt(sd / (double) o.size()) >= 2.0) {
            double M[3][3] = {}, v[3] = {}, b[3] = {0, 0, 0};
            double yy = 0, ym = 0;
            for (const Obs& x : o) ym += x.tokens / 1024.0 * x.depth_k / (double) o.size();
            for (const Obs& x : o) {
                const double cc = x.tokens / 1024.0, y = cc * x.depth_k;
                const double f[2] = {1.0, cc};
                for (int p = 0; p < 2; ++p) {
                    v[p] += f[p] * y;
                    for (int q = 0; q < 2; ++q) M[p][q] += f[p] * f[q];
                }
                yy += (y - ym) * (y - ym);
            }
            if (detail::solve(2, M, v, b) && yy > 0) {
                double rss = 0;
                for (const Obs& x : o) {
                    const double cc = x.tokens / 1024.0, r = cc * x.depth_k - b[0] - b[1] * cc;
                    rss += r * r;
                }
                depth = 1.0 - rss / yy < 0.9;
            }
        }
    }
    Fit f = detail::irls(o, depth);
    if (depth && (!f.ok || f.e < 0.0)) f = detail::irls(o, false);   // (attention does not get cheaper with depth)
    return f;
}

/// Prefill::pipeline_chunk's b/a rule (`r` > 0 whole tokens): the chunk count from the fewest `cap` allows, each
/// chunk evened out on the 256-token grid and at least 512, with the least k r + n + (S - 1)(r + C); `cap` unless that
/// beats today's split (chunks of `cap`) by 3 %.  Integer sums, so a near-tie falls the same way in every build.
inline int64_t chunk_for_ratio(int64_t n, int64_t cap, int stages, int64_t r) {
    if (stages < 2 || n <= 0 || cap <= 0 || r <= 0) return cap;
    const int64_t S1 = stages - 1;
    auto cost = [&](int64_t c) {   // chunks of c tokens, the last the rest
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t k_max = std::max<int64_t>(k_min, std::min<int64_t>(64, (n + 511) / 512));
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(512, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}

/// The run's estimate: per-stage rings of chunks, their fits, the r in force.  Not thread-safe (the caller locks).
class Estimator {
public:
    static constexpr size_t kRing = 96;         // chunks kept per stage
    static constexpr int kSettleObs = 8;        // chunks over all stages before the first estimate is used
    static constexpr double kAlpha = 0.1;       // EWMA weight of each new chunk's refit once settled
    static constexpr double kMove = 0.15;       // the value in force moves when the EWMA is this far off it

    struct Event {
        bool settled = false;   ///< the first estimate is in force now
        bool moved = false;     ///< the value in force changed (drift)
    };

    /// A value saved by an earlier run: in force from the start, refined by the EWMA.
    void load(double r0, double eps) {
        r0_ = ewma_r0_ = clamp_r(r0);
        eps_ = ewma_eps_ = std::max(0.0, eps);
        settled_ = loaded_ = true;
    }

    Event add(int stage, double tokens, double depth_k, double ms) {
        Event ev;
        std::deque<Obs>& q = obs_[stage];
        q.push_back(Obs{tokens, depth_k, ms});
        if (q.size() > kRing) q.pop_front();
        ++n_obs_;
        fits_[stage] = fit(std::vector<Obs>(q.begin(), q.end()));
        double r0 = 0, eps = 0;
        if (!combined(r0, eps)) return ev;
        if (!settled_) {
            if (n_obs_ < kSettleObs) return ev;
            r0_ = ewma_r0_ = r0;
            eps_ = ewma_eps_ = eps;
            settled_ = ev.settled = true;
            return ev;
        }
        ewma_r0_ += kAlpha * (r0 - ewma_r0_);
        ewma_eps_ += kAlpha * (eps - ewma_eps_);
        if (std::fabs(ewma_r0_ - r0_) > kMove * r0_) {
            r0_ = clamp_r(ewma_r0_);
            eps_ = std::max(0.0, ewma_eps_);
            ev.moved = true;
        }
        return ev;
    }
    void read_done() { ++reads_; }

    bool settled() const { return settled_; }
    bool loaded() const { return loaded_; }
    double r0() const { return r0_; }                 ///< b/a at depth 0, tokens
    double eps() const { return eps_; }               ///< sum e / sum a: a's growth per 1K tokens of depth
    double ratio_at(double depth_k) const { return clamp_r(r0_ / (1.0 + eps_ * std::max(0.0, depth_k))); }
    int64_t observations() const { return n_obs_; }
    int64_t reads() const { return reads_; }
    /// The stages' fits summed (what the log line reports): false while no stage has a usable fit.
    bool combined(double& r0, double& eps, double* b = nullptr, double* a = nullptr) const {
        double sb = 0, sa = 0, se = 0;
        for (const auto& kv : fits_) {
            if (!kv.second.ok) continue;
            sb += kv.second.b;
            sa += kv.second.a;
            se += kv.second.e;
        }
        if (!(sa > 0.0)) return false;
        r0 = clamp_r(sb / sa);
        eps = se / sa;
        if (b) *b = sb;
        if (a) *a = sa;
        return true;
    }

private:
    // >= 2 keeps pipeline_chunk in its b/a mode (<= 1 is the even-out rule); 2^20 is its own ceiling
    static double clamp_r(double r) { return std::min(1048576.0, std::max(2.0, std::isfinite(r) ? r : 2.0)); }
    std::map<int, std::deque<Obs>> obs_;
    std::map<int, Fit> fits_;
    bool settled_ = false, loaded_ = false;
    double r0_ = 0, eps_ = 0, ewma_r0_ = 0, ewma_eps_ = 0;
    int64_t n_obs_ = 0, reads_ = 0;
};

}  // namespace strata::prefill::pipe_auto
