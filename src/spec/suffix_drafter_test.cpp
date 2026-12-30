// src/spec/suffix_drafter_test.cpp - plan v0.3 P6: suffix-lookup drafter tests and an offline simulation.
//
//   suffix_drafter_test                      unit tests
//   suffix_drafter_test --simulate [--k K] FILE.ids ...
//
// The simulation replays text as if a model had produced it: each step drafts up to K tokens, accepts the
// prefix that matches the true next tokens, and commits that prefix plus one model token (the verify pass's
// bonus). tokens/step is the lookup drafter's ceiling speedup on that text when a K+1-token verify costs the same
// as a 1-token step. Two regimes per file:
//   continue  history = first half of the prompt; generate its second half (natural continuation)
//   copy      history = the whole prompt; generate its middle third again (output quoting input: edits)
// No model runs; this measures the drafter on text, not on the model's own outputs.
#include "saguaro/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using maya::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

std::vector<int32_t> read_ids(const char* path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) if (c == ',') c = ' ';
    std::istringstream in(text);
    std::vector<int32_t> ids;
    for (int32_t v; in >> v;) ids.push_back(v);
    return ids;
}

struct Sim { long steps = 0, tokens = 0, proposals = 0, accepted = 0; };

Sim simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& target, int K) {
    SuffixDrafter d(3, 32, history.size() + target.size() + 16);
    d.append(history.data(), history.size());
    Sim s;
    std::vector<int32_t> draft(K);
    size_t i = 0;
    while (i < target.size()) {
        const int n = d.propose(K, draft.data());
        int a = 0;
        while (a < n && i + a < target.size() && draft[a] == target[i + a]) ++a;
        if (n > 0) { ++s.proposals; s.accepted += a; }
        const size_t commit = std::min(target.size() - i, (size_t) a + 1);
        d.append(&target[i], commit);
        i += commit;
        s.tokens += (long) commit;
        ++s.steps;
    }
    return s;
}

void unit_tests() {
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // an old source survives later repeats of a common trigram: the longer key still finds it (basalt 97bf1f16)
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 20; ++i) doc.push_back(1000 + i);                       // the source
        for (int r = 0; r < 8; ++r) {                                               // later repeats of the trigram the quote ends on
            for (int i = 0; i < 4; ++i) doc.push_back(2000 + r * 10 + i);
            for (int i = 9; i < 12; ++i) doc.push_back(1000 + i);
            doc.push_back(3000 + r);
        }
        for (int i = 0; i < 12; ++i) doc.push_back(1000 + i);                       // quoting the source again
        d.append(doc.data(), doc.size());
        int32_t out[4];
        const int n = d.propose(4, out);
        check(n == 4 && out[0] == 1012 && out[3] == 1015, "an old source behind a common trigram is found");
        check(d.last_match() >= 12, "its match is the whole quoted stretch");
    }
    {   // a reset forgets the whole history (basalt d7558e4e: the dirty reset clears only what was filled, so what
        // it cleared is exactly the history - an earlier history is not proposed from afterwards)
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 40; ++i) doc.push_back(500 + i);
        d.append(doc.data(), doc.size());
        d.reset();
        d.append(doc.data(), 12);
        int32_t out[4];
        check(d.propose(4, out) == 0 && d.size() == 12, "after a reset an earlier history is not proposed from");
        d.append(&doc[0], 3);   // the first 3 of it again: only the new history is searched
        check(d.propose(4, out) == 4 && out[0] == 503, "the history since the reset is");
    }
    {   // the growing table (PLAN-ds4-elastic): a history past the first table still finds its earlier passages
        // (both tables doubled and the replayed history left every key's positions as they were)
        SuffixDrafter d(3, 32, 100000);   // first table 65536 slots: a 150K-token history doubles it
        std::vector<int32_t> doc;
        for (int32_t i = 0; i < 150000; ++i) doc.push_back(i);
        d.append(doc.data(), doc.size());
        const int32_t again[] = {100000, 100001, 100002};
        d.append(again, 3);
        int32_t out[4];
        const int n = d.propose(4, out);
        check(n >= 1 && out[0] == 100003, "the grown table still proposes the passage");
        check(d.last_match() == 3, "the grown table's match length");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {   // sync() extends incrementally on matching prefix and resets cleanly on divergence or shrink (basalt f790236b)
        SuffixDrafter inc(3, 64, 4096);
        std::vector<int32_t> turn1;
        for (int i = 0; i < 64; ++i) turn1.push_back(100 + i);
        inc.sync(turn1.data(), turn1.size());
        check(inc.size() == turn1.size(), "sync from empty indexes initial turn");

        std::vector<int32_t> turn2 = turn1;
        for (int i = 10; i < 18; ++i) turn2.push_back(100 + i);
        inc.sync(turn2.data(), turn2.size());

        SuffixDrafter fresh(3, 64, 4096);
        fresh.append(turn2.data(), turn2.size());
        int32_t oa[8] = {}, ob[8] = {};
        const int na = inc.propose(8, oa);
        const int nb = fresh.propose(8, ob);
        check(na == nb && na == 8 && inc.last_match() == fresh.last_match() &&
              std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync incremental extension matches fresh drafter");

        // exact same sequence is a no-op that still proposes identically
        inc.sync(turn2.data(), turn2.size());
        check(inc.last_match() == 0, "sync clears last_match");
        const int nc = inc.propose(8, oa);
        check(nc == nb && std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync on identical history preserves proposals");

        // divergent sequence resets and does not propose from earlier history
        std::vector<int32_t> other = {100, 101, 102, 999, 100, 101, 102};
        inc.sync(other.data(), other.size());
        const int nd = inc.propose(4, oa);
        check(inc.size() == other.size() && nd == 4 && oa[0] == 999, "sync on divergent history resets stale entries");

        // shorter prefix resets cleanly
        std::vector<int32_t> shorter = {100, 101, 102};
        inc.sync(shorter.data(), shorter.size());
        check(inc.size() == 3 && inc.propose(4, oa) == 0, "sync on shorter history resets");
        inc.sync(nullptr, 0);
        check(inc.size() == 0, "sync to empty clears history");
    }
    {   // min_match < 3 clamps both min_match_ and max_match_ to at least 3 (basalt f790236b's ctor fix)
        SuffixDrafter d(1, 2, 1024);
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 10, 11, 12};
        d.append(doc.data(), doc.size());
        int32_t out[4] = {};
        check(d.propose(4, out) == 4 && out[0] == 13 && out[1] == 14 && d.last_match() == 3,
              "ctor clamps max_match_ to clamped min_match_");
    }
    {   // restart (DS4_LOOKUP_KEEP): the kept index is the one a reset and an append of the whole history build -
        // a history that extends the old one (kept), one that differs inside it, a shorter one, the same one, an
        // empty one; past the nominal capacity too (a table that filled)
        uint64_t x = 88172645463325252ull;
        auto rnd = [&](int mod) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            return (int32_t) (x % (uint64_t) mod);
        };
        for (const size_t cap : {size_t(1) << 14, size_t(300)}) {
            SuffixDrafter kept(3, 64, cap);
            std::vector<int32_t> h;
            for (int i = 0; i < 4000; ++i) h.push_back(rnd(50));   // (a small vocabulary: slots with several ways)
            auto rebuilt_same = [&](const std::vector<int32_t>& t) {
                SuffixDrafter fresh(3, 64, cap);
                fresh.reset();
                fresh.append(t.data(), t.size());
                return kept.same(fresh);
            };
            check(kept.restart(h.data(), h.size()) == 0 && rebuilt_same(h), "restart: first history built");
            for (int i = 0; i < 37; ++i) {   // (a decode's tokens, one at a time, with proposals between)
                int32_t out[8];
                kept.propose(8, out);
                h.push_back(rnd(50));
                kept.append(h.back());
            }
            std::vector<int32_t> t = h;   // append: the next turn
            for (int i = 0; i < 500; ++i) t.push_back(rnd(50));
            check(kept.restart(t.data(), t.size()) == h.size() && rebuilt_same(t), "restart: extended history kept, same index");
            check(kept.restart(t.data(), t.size()) == t.size() && rebuilt_same(t), "restart: the same history kept, same index");
            std::vector<int32_t> d = t;   // diverge: one token inside differs
            d[d.size() - 300] += 1;
            check(kept.restart(d.data(), d.size()) == 0 && rebuilt_same(d), "restart: a history that differs is rebuilt");
            std::vector<int32_t> sh(d.begin(), d.begin() + 1000);   // shorter: a prefix of the old one
            check(kept.restart(sh.data(), sh.size()) == 0 && rebuilt_same(sh), "restart: a shorter history is rebuilt");
            std::vector<int32_t> dl = sh;   // diverge at the last token of the old history, and longer
            dl.back() += 1;
            for (int i = 0; i < 100; ++i) dl.push_back(rnd(50));
            check(kept.restart(dl.data(), dl.size()) == 0 && rebuilt_same(dl), "restart: a different last token is rebuilt");
            check(kept.restart(nullptr, 0) == 0 && rebuilt_same({}), "restart: an empty history");
            check(kept.restart(sh.data(), sh.size()) == 0 && rebuilt_same(sh), "restart: after an empty history");
            int32_t o1[8], o2[8];   // (and the proposals agree)
            SuffixDrafter fresh(3, 64, cap);
            fresh.append(sh.data(), sh.size());
            const int n1 = kept.propose(8, o1), n2 = fresh.propose(8, o2);
            check(n1 == n2 && std::memcmp(o1, o2, (size_t) n1 * 4) == 0 && kept.last_match() == fresh.last_match(),
                  "restart: the same proposal");
        }
    }
    {   // --lookup-chain (the engine's propose_after, ported in once - qfn-drafts-145): the match continues from
        // the drafts appended to the history, which stays unchanged (the engine's test's cases, verbatim)
        SuffixDrafter d(3, 32, 256);
        const int32_t hist[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52, 1, 2};
        d.append(hist, sizeof(hist) / sizeof(hist[0]));
        const int32_t drafts[] = {3, 4};
        int32_t out[8] = {};
        const int k = d.propose_after(drafts, 2, 3, out);
        check(k == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7, "propose_after continues after the drafts");
        check(d.last_match() >= 4, "propose_after match length counts the drafts");
        check(d.size() == sizeof(hist) / sizeof(hist[0]), "propose_after leaves the history unchanged");
        const int32_t miss[] = {99, 98, 97};
        check(d.propose_after(miss, 3, 3, out) == 0, "propose_after without a match proposes nothing");
        // the plain proposal is unaffected: the history's own suffix (52, 1, 2) has no earlier occurrence
        check(d.propose(3, out) == 0, "propose after propose_after");
        check(d.propose_after(nullptr, 0, 3, out) == d.propose(3, out), "propose_after with no drafts == propose");
    }
    {   // history() and reserve() (the engine's accessors, ported in once): the history reads back what was appended,
        // and reserve sizes the tables without changing what they hold (the proposals are the same before and after)
        SuffixDrafter d(3, 64, 4096);
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        check(d.history().size() == doc.size() && std::equal(doc.begin(), doc.end(), d.history().begin()),
              "history() reads back the appended tokens");
        int32_t a[4] = {}, b[4] = {};
        const int na = d.propose(4, a);
        const int ma = d.last_match();
        d.reserve(1 << 12);
        check(d.history().size() == doc.size(), "reserve leaves the history");
        const int nb = d.propose(4, b);
        check(na == nb && d.last_match() == ma && std::memcmp(a, b, (size_t) na * sizeof(int32_t)) == 0,
              "reserve does not change the proposals");
    }
    {   // burst-a (the engine's switch, ported in once, default off): the forward cursor's re-lock.  The history
        // holds an older occurrence of the current suffix's tail (5 tokens shared, at p1 = 5) and a newer one
        // (4 shared, at p2), the cursor locked on p1 in a first proposal; with the streak gate up the newer
        // candidate's +16 re-lock bonus re-locks the lookup onto it (the unchanged text past an edit), with the
        // gate down or the switch off the older, longer match still wins - exactly as before.
        auto build = [](int filler) {
            std::vector<int32_t> v;
            for (int32_t t : {99, 11, 12, 13, 14, 15}) v.push_back(t);   // the older occurrence, p1 = 5
            for (int i = 0; i < filler; ++i) v.push_back(200 + i);       // unique filler: no other candidates
            for (int32_t t : {98, 12, 13, 14, 15}) v.push_back(t);       // the newer occurrence
            return v;
        };
        auto run = [&](int filler, bool on, bool gate, int32_t* out, int max_k) {
            std::memset(out, 0, 16 * sizeof(int32_t));
            SuffixDrafter d(3, 64, 4096);
            if (on) { d.set_burst_edit(true); d.set_burst_active(gate); }
            const std::vector<int32_t> v = build(filler);
            d.append(v.data(), v.size());
            d.propose(8, out);                       // phase 1: lock the cursor on the older occurrence
            const int32_t hunk[] = {97};             // phase 2: the edit - novel tokens, then the text resumes
            d.append(hunk, 1);
            const int32_t tail[] = {11, 12, 13, 14, 15};
            d.append(tail, 5);
            d.propose(max_k, out);
            return d.cursor();
        };
        {   // the gate up: the re-lock takes the newer, shorter match (out[0] is the edit's first token)
            int32_t on_out[16] = {};
            run(10, true, true, on_out, 8);
            check(on_out[0] == 97, "burst: the re-lock bonus takes the unchanged text past the edit");
        }
        {   // the gate down: the older, longer match wins, as it always did
            int32_t off_out[16] = {};
            run(10, true, false, off_out, 8);
            check(off_out[0] == 200, "burst: with the streak gate down the older match still wins");
            int32_t sw_out[16] = {};
            run(10, false, false, sw_out, 8);
            check(std::memcmp(off_out, sw_out, sizeof(off_out)) == 0,
                  "burst: the switch off is byte-identical to the gate down");
        }
        {   // the cursor follows the lock, and the window's far edge: filler+5 tokens past the cursor
            // (512: inside, the bonus; 513: outside, no bonus)
            int32_t in_out[16] = {}, out_out[16] = {};
            const long long c1 = run(507, true, true, in_out, 8);
            const long long c2 = run(508, true, true, out_out, 8);
            check(c1 > 0 && in_out[0] == 97, "burst: a candidate kRelockWindow past the cursor re-locks");
            check(c2 > 0 && out_out[0] == 200, "burst: one past the window the bonus is not given");
        }
        {   // a much longer older match outranks the bonus (21 shared tokens vs 4 + 16)
            SuffixDrafter d(3, 64, 4096);
            d.set_burst_edit(true);
            d.set_burst_active(true);
            std::vector<int32_t> v;
            v.push_back(99);
            v.push_back(96);
            for (int i = 20; i <= 35; ++i) v.push_back(i);
            for (int32_t t : {11, 12, 13, 14, 15}) v.push_back(t);   // the older occurrence ends here
            for (int i = 0; i < 10; ++i) v.push_back(200 + i);
            for (int32_t t : {98, 12, 13, 14, 15}) v.push_back(t);   // the newer one, len 4
            d.append(v.data(), v.size());
            int32_t out[32] = {};
            d.propose(8, out);                       // phase 1: the cursor locks on the older occurrence
            const int32_t hunk[] = {97};
            d.append(hunk, 1);
            for (int i = 20; i <= 35; ++i) d.append(i);
            const int32_t tail[] = {11, 12, 13, 14, 15};
            d.append(tail, 5);
            const int k = d.propose(8, out);
            check(d.last_match() == 21 && k > 0 && out[0] == 200,
                  "burst: a match 16+ longer than the newer one still wins");
        }
        {   // reset() disarms the cursor; turning the switch off disarms it too
            SuffixDrafter d(3, 32, 256);
            d.set_burst_edit(true);
            d.set_burst_active(true);
            const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 10, 11, 12};
            d.append(doc.data(), doc.size());
            int32_t out[4];
            check(d.propose(3, out) > 0 && d.cursor() >= 0, "burst: the cursor locks on the first proposal");
            d.reset();
            check(d.cursor() == -1, "burst: reset() disarms the cursor");
            d.append(doc.data(), doc.size());
            d.propose(3, out);
            d.set_burst_edit(false);
            check(d.cursor() == -1 && !d.burst_edit(), "burst: the switch off disarms the cursor");
        }
    }
    {   // randomized soundness of the ported pieces (the engine's test's shape): small vocabularies repeat a lot,
        // tiny tables fill up, propose_after and the burst switch are interleaved; with the gate down the switch
        // changes nothing, and every proposal is still a real earlier continuation of the matched suffix
        uint64_t rng = 0x9E3779B97F4A7C15ull;
        auto next = [&rng] { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
        long bad = 0, compared = 0, proposals = 0;
        for (int round = 0; round < 150; ++round) {
            const int vocab = 3 + (int) (next() % 8);
            SuffixDrafter off(3, 24, 4096), on(3, 24, 4096);
            on.set_burst_edit(true);
            std::vector<int32_t> hist;
            for (int step = 0; step < 200; ++step) {
                int32_t t;
                if (hist.size() > 8 && (next() % 4) == 0) {   // an edit: novel tokens, then a resume
                    t = (int32_t) (vocab + 100 + (int) (next() % 50));
                    hist.push_back(t);
                    off.append(t);
                    on.append(t);
                    const int32_t resume[3] = {hist[hist.size() - 4 - (size_t) (next() % 3)],
                                               hist[hist.size() - 3], hist[hist.size() - 2]};
                    // the resume repeats a recent stretch, so the re-lock has candidates to find
                    for (int32_t r : resume) { hist.push_back(r); off.append(r); on.append(r); }
                    continue;
                }
                t = hist.size() > 8 && (next() % 3) == 0 ? hist[hist.size() - 1 - (size_t) (next() % 8)]
                                                         : (int32_t) (next() % (uint64_t) vocab);
                hist.push_back(t);
                off.append(t);
                on.append(t);
                on.set_burst_active((next() % 3) == 0);
                int32_t o1[8] = {}, o2[8] = {};
                const int k1 = off.propose(5, o1);
                const int k2 = on.propose(5, o2);
                if (!on.burst_active()) {   // the gate down: byte-identical to the switch off
                    ++compared;
                    if (k1 != k2 || std::memcmp(o1, o2, sizeof(o1)) != 0) ++bad;
                }
                if (k1 > 0) {
                    ++proposals;
                    // the invariant: the proposal is a real earlier continuation of a suffix of last_match length
                    const int m = off.last_match();
                    bool found = false;
                    for (size_t p = 0; p + 1 < hist.size() && !found; ++p) {
                        bool match = true;
                        for (int j = 0; j < m && match && (int) p - j >= 0; ++j)
                            if (hist[p - (size_t) j] != hist[hist.size() - 1 - (size_t) j]) match = false;
                        for (int j = 0; j < k1 && match; ++j) {
                            const size_t at = p + 1 + (size_t) j;
                            if (at >= hist.size()) { match = false; break; }
                            if (hist[at] != o1[j]) match = false;
                        }
                        found = match;
                    }
                    if (!found) ++bad;
                }
            }
        }
        check(bad == 0, "randomized: the burst switch and the proposals stay sound");
        check(compared > 100 && proposals > 100, "randomized test exercised the switch and proposals");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}

// --bench: a request's Lookup::start as the DeepSeek serve loop runs it (min match 3, max 64, the table sized for a
// 1M context + 4096): reset + append of the whole context against restart() of a context that grew by a turn
void bench() {
    uint64_t x = 88172645463325252ull;
    auto rnd = [&]() {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        return (int32_t) (x % 150000u);
    };
    for (const size_t n : {size_t(30000), size_t(150000), size_t(350000)}) {
        std::vector<int32_t> ctx;
        for (size_t i = 0; i < n; ++i) ctx.push_back(rnd());
        SuffixDrafter a(3, 64, 1052672), b(3, 64, 1052672);
        a.append(ctx.data(), ctx.size());
        b.restart(ctx.data(), ctx.size());
        double t_full = 1e30, t_keep = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            for (int i = 0; i < 300; ++i) ctx.push_back(rnd());   // (a turn: 300 tokens more)
            auto t0 = std::chrono::steady_clock::now();
            a.reset();
            a.append(ctx.data(), ctx.size());
            auto t1 = std::chrono::steady_clock::now();
            b.restart(ctx.data(), ctx.size());
            auto t2 = std::chrono::steady_clock::now();
            t_full = std::min(t_full, std::chrono::duration<double, std::milli>(t1 - t0).count());
            t_keep = std::min(t_keep, std::chrono::duration<double, std::milli>(t2 - t1).count());
            check(a.same(b), "bench: kept index equals the rebuilt one");
        }
        std::printf("context %7zu tokens + 300: reset + append %8.2f ms, restart %7.3f ms (same index: %s)\n", n, t_full,
                    t_keep, g_fail ? "NO" : "yes");
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--simulate") == 0) {
        int K = 8, first = 2;
        if (argc > 3 && std::strcmp(argv[2], "--k") == 0) { K = std::atoi(argv[3]); first = 4; }
        std::printf("%-28s %8s | %-44s | %-44s\n", "prompt", "tokens", "continue: tok/step  proposals  acc/proposal",
                    "copy: tok/step  proposals  acc/proposal");
        for (int f = first; f < argc; ++f) {
            const std::vector<int32_t> ids = read_ids(argv[f]);
            if (ids.size() < 64) continue;
            const size_t half = ids.size() / 2;
            const Sim c = simulate({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, K);
            const size_t a = ids.size() / 3, b = 2 * ids.size() / 3;
            const Sim p = simulate(ids, {ids.begin() + a, ids.begin() + b}, K);
            const char* name = std::strrchr(argv[f], '/') ? std::strrchr(argv[f], '/') + 1 : argv[f];
            std::printf("%-28s %8zu | %8.2f %10.1f%% %10.2f              | %8.2f %10.1f%% %10.2f\n", name, ids.size(),
                        (double) c.tokens / c.steps, 100.0 * c.proposals / c.steps,
                        c.proposals ? (double) c.accepted / c.proposals : 0.0, (double) p.tokens / p.steps,
                        100.0 * p.proposals / p.steps, p.proposals ? (double) p.accepted / p.proposals : 0.0);
        }
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return g_fail ? 1 : 0;
    }
    unit_tests();
    return g_fail ? 1 : 0;
}
