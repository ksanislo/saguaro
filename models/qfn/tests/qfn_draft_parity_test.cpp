// models/qfn/tests/qfn_draft_parity_test.cpp - qfn-drafts-145 (S6 step 5): same-drafts parity.
//
// The host's copied-text drafter (--suffix-draft) was the engine's copy (strata::spec::SuffixDrafter) before
// qfn-drafts-145 and is the runtime's shared one (maya::spec::SuffixDrafter) since.  This measures what the move
// offers on recorded token streams: the engine's copy is trigram-only; the shared one carries a second
// LONG_ORDER=8 table (an older source of a quoted stretch survives when a common trigram's WAYS slots fill with
// recent repeats), so the two can propose different tokens where that table matters.  Per stream this prints how
// often the two propose the same tokens, each one's acceptance against the stream's real continuation, and each
// one's host-side time per step (append + propose) - the numbers REPORT-qfn-drafts-145.md quotes.
//
// No recorded token streams ship with the tree, so the four the plan names - code, prose, a repeated 2,000-token
// block, two chats - are synthesised here from recurring phrases (deterministic, fixed seed): the same run
// proposes the same tokens twice, and the streams repeat enough at several scales that both drafters actually
// propose (a stream of fresh tokens would have nothing to match and measure nothing).  CPU only, no model, no GPU.

#include "saguaro/spec/suffix_drafter.hpp"       // maya::spec::SuffixDrafter - the shared drafter, the host's seat now
#include "saguaro_qfn/spec/suffix_drafter.hpp"   // strata::spec::SuffixDrafter - the engine's drafter, the host's seat before

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int kMinMatch = 3;
constexpr int kMaxMatch = 32;
constexpr int kMaxK = 8;             // the propose width (kVerifyMaxT's shape - what a lookup window carries)
constexpr size_t kCapacity = 8192;   // both drafters sized to the longest stream (the repeated block: 3 x 2000)

// A fixed-seed xorshift64* over a real-vocab-sized range: the streams stand in for recordings, so they must be
// reproducible - the same run proposes the same tokens twice, and the report's numbers mean something.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    int32_t token(int vocab) { return (int32_t) (next() % (uint32_t) vocab); }
    size_t below(size_t n) { return (size_t) (next() % (uint32_t) n); }
};

// A phrase: a short token run drawn from a small vocabulary.  A stream is a sequence of phrases, so its trigrams
// and LONG_ORDER-grams recur at the phrase scale and across phrases - the repetition a suffix-lookup drafter feeds on.
using Phrases = std::vector<std::vector<int32_t>>;

Phrases make_phrases(Rng& rng, int count, int vocab, int lo_len, int hi_len) {
    Phrases p;
    p.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        const int len = lo_len + (int) rng.below((size_t) (hi_len - lo_len + 1));
        std::vector<int32_t> ph((size_t) len);
        for (int j = 0; j < len; ++j) ph[(size_t) j] = rng.token(vocab);
        p.push_back(std::move(ph));
    }
    return p;
}

// Emit phrases until the stream reaches `tokens` tokens (the last phrase is trimmed to the bound).
void emit_phrases(Rng& rng, const Phrases& p, size_t tokens, std::vector<int32_t>& out) {
    out.clear();
    out.reserve(tokens + 16);
    while (out.size() < tokens) {
        const std::vector<int32_t>& ph = p[rng.below(p.size())];
        for (int32_t t : ph) {
            out.push_back(t);
            if (out.size() >= tokens) break;
        }
    }
    out.resize(tokens);
}

// The four recorded-stream stand-ins the plan names.  Each is deterministic for a given seed.
std::vector<int32_t> stream_code(uint64_t seed) {
    Rng rng(seed);
    const Phrases p = make_phrases(rng, 24, 96, 4, 14);   // statement-shaped runs, a small identifier space
    std::vector<int32_t> s;
    emit_phrases(rng, p, 1600, s);
    return s;
}

std::vector<int32_t> stream_prose(uint64_t seed) {
    Rng rng(seed);
    const Phrases p = make_phrases(rng, 20, 160, 6, 18);   // sentence-shaped runs, a wider word space
    std::vector<int32_t> s;
    emit_phrases(rng, p, 1600, s);
    return s;
}

std::vector<int32_t> stream_repeated_block(uint64_t seed) {
    Rng rng(seed);
    // one 2,000-token block, then the block again twice: the plan's "a repeated 2,000-token block".  The block is
    // built from phrases so it repeats internally too - a common trigram's WAYS slots fill with recent repeats while
    // the longer key still finds the older copy, exactly where the shared drafter's second table can differ.
    const Phrases p = make_phrases(rng, 32, 200, 5, 16);
    std::vector<int32_t> block;
    emit_phrases(rng, p, 2000, block);
    std::vector<int32_t> s;
    s.reserve(6000);
    for (int rep = 0; rep < 3; ++rep) s.insert(s.end(), block.begin(), block.end());
    return s;
}

std::vector<int32_t> stream_two_chats(uint64_t seed) {
    Rng rng(seed);
    // two conversations sharing one phrase set: chat one, then chat two, with the cross-chat repeats a shared
    // context (and the host's per-seat index) sees when two chats quote the same boilerplate.
    const Phrases p = make_phrases(rng, 22, 128, 5, 16);
    std::vector<int32_t> a, b;
    emit_phrases(rng, p, 800, a);
    emit_phrases(rng, p, 800, b);
    std::vector<int32_t> s;
    s.reserve(a.size() + b.size());
    s.insert(s.end(), a.begin(), a.end());
    s.insert(s.end(), b.begin(), b.end());
    return s;
}

struct Result {
    const char* name;
    size_t tokens;
    size_t steps;        // positions a proposal was possible (i + 1 >= 4)
    size_t same;         // steps where the two proposed identical tokens (both empty counts)
    size_t proposed_old; // steps where the engine's drafter proposed something
    size_t proposed_new; // steps where the shared drafter proposed something
    long long old_acc, new_acc;   // accepted draft tokens (longest common prefix with the real continuation)
    long long old_prop, new_prop; // proposed draft tokens
    double old_ns, new_ns;        // host-side ns for all steps' append + propose
};

// Run one stream through both drafters.  At each position the drafter has seen tokens[0..i]; it proposes up to
// kMaxK next tokens; the real continuation is tokens[i+1..].  Acceptance is the longest common prefix of the
// proposal and the real continuation - what a verify pass would accept.  Time is each drafter's own append + propose.
void run(const char* name, const std::vector<int32_t>& stream, Result& r) {
    strata::spec::SuffixDrafter old_d(kMinMatch, kMaxMatch, kCapacity);
    maya::spec::SuffixDrafter new_d(kMinMatch, kMaxMatch, kCapacity);
    r = Result{name, stream.size()};   // (the rest value-initialize: counters 0, times 0.0)
    const size_t n = stream.size();
    for (size_t i = 0; i < n; ++i) {
        const bool can_propose = (i + 1 >= 4);
        int32_t po[kMaxK], pn[kMaxK];
        int ko = 0, kn = 0;
        auto t0 = std::chrono::steady_clock::now();
        old_d.append(stream[i]);
        if (can_propose) ko = old_d.propose(kMaxK, po);
        auto t1 = std::chrono::steady_clock::now();
        new_d.append(stream[i]);
        if (can_propose) kn = new_d.propose(kMaxK, pn);
        auto t2 = std::chrono::steady_clock::now();
        r.old_ns += (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        r.new_ns += (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
        if (!can_propose) continue;
        ++r.steps;
        const bool identical = (ko == kn) && (ko == 0 || std::memcmp(po, pn, (size_t) ko * sizeof(int32_t)) == 0);
        if (identical) ++r.same;
        if (ko > 0) ++r.proposed_old;
        if (kn > 0) ++r.proposed_new;
        const size_t avail = n - (i + 1);
        size_t acc_o = 0;
        while (acc_o < (size_t) ko && acc_o < avail && po[acc_o] == stream[i + 1 + acc_o]) ++acc_o;
        size_t acc_n = 0;
        while (acc_n < (size_t) kn && acc_n < avail && pn[acc_n] == stream[i + 1 + acc_n]) ++acc_n;
        r.old_acc += (long long) acc_o;
        r.old_prop += ko;
        r.new_acc += (long long) acc_n;
        r.new_prop += kn;
    }
}

double rate(long long acc, long long prop) { return prop > 0 ? (double) acc / (double) prop : 0.0; }

}  // namespace

int main() {
    struct Stream { const char* name; std::vector<int32_t> (*gen)(uint64_t); uint64_t seed; };
    const Stream streams[] = {
        {"code", stream_code, 0x517CC1B727220A95ull},
        {"prose", stream_prose, 0x6A09E667F3BCC908ull},
        {"repeated-2000-block", stream_repeated_block, 0xBB67AE8584CAA73Bull},
        {"two-chats", stream_two_chats, 0x3C6EF372FE94F82Bull},
    };

    std::printf("qfn-drafts-145 step 5 - same-drafts parity: engine's strata::spec::SuffixDrafter (trigram-only)\n");
    std::printf("vs the shared maya::spec::SuffixDrafter (trigram + LONG_ORDER=8 table) that took the host's seat.\n");
    std::printf("min_match=%d max_match=%d propose width=%d capacity=%zu.  Acceptance = the proposal's longest common\n",
                kMinMatch, kMaxMatch, kMaxK, kCapacity);
    std::printf("prefix with the stream's real continuation.  Time = host-side append + propose per step.\n\n");

    Result results[4];
    long long tot_old_acc = 0, tot_old_prop = 0, tot_new_acc = 0, tot_new_prop = 0;
    size_t tot_steps = 0, tot_same = 0;
    for (size_t i = 0; i < 4; ++i) {
        const std::vector<int32_t> s = streams[i].gen(streams[i].seed);
        run(streams[i].name, s, results[i]);
        const Result& r = results[i];
        tot_old_acc += r.old_acc;
        tot_old_prop += r.old_prop;
        tot_new_acc += r.new_acc;
        tot_new_prop += r.new_prop;
        tot_steps += r.steps;
        tot_same += r.same;
        std::printf("%-20s tokens=%zu steps=%zu\n", r.name, r.tokens, r.steps);
        std::printf("  same tokens:        %zu / %zu steps (%.1f%%)\n", r.same, r.steps,
                    r.steps ? 100.0 * (double) r.same / (double) r.steps : 0.0);
        std::printf("  proposed (old/new): %zu / %zu steps\n", r.proposed_old, r.proposed_new);
        std::printf("  acceptance old:     %lld / %lld = %.4f\n", r.old_acc, r.old_prop, rate(r.old_acc, r.old_prop));
        std::printf("  acceptance new:     %lld / %lld = %.4f\n", r.new_acc, r.new_prop, rate(r.new_acc, r.new_prop));
        std::printf("  host ns/step old:   %.1f   new: %.1f\n",
                    r.steps ? r.old_ns / (double) r.steps : 0.0, r.steps ? r.new_ns / (double) r.steps : 0.0);
        std::printf("\n");
    }

    std::printf("overall: %zu steps, %zu same (%.1f%%)\n", tot_steps, tot_same,
                tot_steps ? 100.0 * (double) tot_same / (double) tot_steps : 0.0);
    std::printf("  acceptance old (engine): %.4f   new (shared): %.4f\n", rate(tot_old_acc, tot_old_prop),
                rate(tot_new_acc, tot_new_prop));

    // The streams must actually exercise the drafters (a stream with nothing to match would measure nothing), and
    // the move must not make the drafter worse: the shared one's overall acceptance is never below the engine's.
    // (The shared one's second table can only add match sources; longest-match-wins then takes the best of both.)
    int failures = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (results[i].steps == 0) {
            std::printf("FAIL: %s produced no propose-able step\n", results[i].name);
            ++failures;
        }
        if (results[i].proposed_old == 0 && results[i].proposed_new == 0) {
            std::printf("FAIL: %s - neither drafter proposed (the stream has nothing to match)\n", results[i].name);
            ++failures;
        }
    }
    if (rate(tot_new_acc, tot_new_prop) + 1e-9 < rate(tot_old_acc, tot_old_prop)) {
        std::printf("FAIL: the shared drafter's acceptance (%.4f) is below the engine's (%.4f) - the move lost drafts\n",
                    rate(tot_new_acc, tot_new_prop), rate(tot_old_acc, tot_old_prop));
        ++failures;
    }
    if (failures != 0) {
        std::printf("qfn_draft_parity_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("qfn_draft_parity_test: OK\n");
    return 0;
}