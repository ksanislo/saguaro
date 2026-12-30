// include/saguaro/spec/suffix_drafter.hpp - plan v0.3 P6: the suffix-lookup drafter (no weights, no GPU).
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current suffix: when the
// output quotes its input (edits, refactors, repeated code) the continuation is usually exact, and a verify pass
// accepts many tokens at once. It needs no model and costs microseconds.
//
// Index: every trigram of the history (prompt + accepted output) maps to its WAYS most recent end positions in an
// open-addressing table, and so does every LONG_ORDER-gram in a second one: a common trigram's few slots fill with
// recent repeats, while the longer key still finds an old source of the text being quoted. Memory is bounded (the
// two tables at the ceiling together are under 256 bytes per token of capacity) and appends are O(1). The tables
// start small and double as the history fills them, up to the capacity: a drafter beside a short conversation
// costs what that conversation writes, not what its ceiling could reach (PLAN-ds4-elastic, Ken's rule: context not
// in use costs nothing). Rebuilding the tables replays the history in order, so every slot holds the same key with
// the same most-recent-first positions: the proposals are what the fixed tables' would have been. A reset clears
// only the slots the history filled, not both tables whole.
// A proposal checks the candidates of both, extends each match backwards up to `max_match`, and takes the longest
// (most recent on ties). Matches shorter than `min_match` propose nothing.
//
// qfn-drafts-145 (S6): the pieces Qwen's engine copy (engines/qfn/include/saguaro_qfn/spec/suffix_drafter.hpp)
// had and this did not, ported in once so the shared drafter takes Qwen's seat with no second copy: propose_after
// (--lookup-chain), the burst-edit re-lock (default off), history() and reserve(). The engine's fifth difference -
// replaces_launch()'s grammar argument - is NOT ported: this header dropped it on purpose (the note at
// replaces_launch below), and no family's host seat calls it. The one behavioural difference left between the two
// is this class's LONG_ORDER table (the engine's copy is trigram-only): step 5's parity test measures what it
// offers on recorded streams.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::spec {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;
    static constexpr int LONG_ORDER = 8;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, size_t capacity_tokens = 1u << 19);

    // The drafter-launch skip's two predicates (SAGUARO_DS4_SFX_SKIP; Basalt #2403's port through QFN's
    // engines/qfn's include/saguaro_qfn/spec/suffix_drafter.hpp, quoted there): the widest proposal count a lookup
    // window can carry - a proposal never holds more than window - 1 tokens, so a test against LONG_ORDER can
    // never pass in a window of 8 or narrower (the narrowest window that can is 9) - and whether a proposal may
    // replace this round's neural draft launch: a long match behind the tail (2 x LONG_ORDER), proposals that
    // fill the window's own room, and a policy that trusts the lookup.  QFN's fifth gate is the request's grammar
    // (a grammar may prune every proposal, and the launch is what leaves the neural drafts behind them); this
    // tree has no grammar-carrying requests, so the port drops that argument.
    /// The widest proposal count a lookup window can carry: window - 1 tokens, no more than LONG_ORDER.
    static constexpr int fill_tokens(int window) { return window - 1 < LONG_ORDER ? window - 1 : LONG_ORDER; }

    /// Whether a lookup proposal may replace this round's neural draft launch (Basalt #2403).
    static constexpr bool replaces_launch(int match, int proposals, int window, bool policy_trusts) {
        return window >= 2 && policy_trusts && match >= 2 * LONG_ORDER && proposals >= fill_tokens(window);
    }

    void reset();
    /// Synchronize the history to `tokens[0..n)`: extends incrementally if the current history is a prefix, else resets.
    void sync(const int32_t* tokens, size_t n);
    /// Add tokens to the history (the prompt, then every accepted token).
    void append(const int32_t* tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }
    /// The history becomes `tokens`: when they start with the whole current history only the tokens after it are
    /// appended (the index of a history is built by appending its tokens in order, so the kept index is the one a
    /// reset() and an append of them all would build); otherwise reset() and append. Returns the tokens kept.
    size_t restart(const int32_t* tokens, size_t n);
    /// The same history and the same index (tests).
    bool same(const SuffixDrafter& o) const;

    /// Write up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at least min_match).
    int propose(int max_k, int32_t* out);

    /// --lookup-chain (the engine's propose_after, ported in once - qfn-drafts-145): as propose(), for the history
    /// followed by `extra` (the draft head's proposal for the next tokens), so the lookup continues where those
    /// drafts end. The history itself is unchanged; the extra tokens are only part of the suffix being matched and
    /// are not indexed (neither table sees them). Dormant until a caller asks (Qwen's old program does, through
    /// its own copy until S10).
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out);

    /// Length of the match behind the last proposal (0 if none).
    int last_match() const { return last_match_; }
    size_t size() const { return hist_.size(); }
    /// The history (the engine's copy's accessor: a follower's prefix check reads it - Qwen's TextDrafts, the old
    /// program's window_plan::SlotText; the shared tree's own callers use sync()/restart() instead).
    const std::vector<int32_t>& history() const { return hist_; }
    /// Room in the index for a history of this many tokens. The tables grow on their own toward the constructor's
    /// capacity (append() doubles them past half full); reserve is the engine's caller-sized seat, kept so the
    /// engine's call shapes port unchanged. Capped at the capacity like every growth.
    void reserve(size_t tokens);

    // burst-a (SAGUARO_BURST_EDIT, default off - the engine's switch's name): burst-edit lookup - the forward
    // cursor with a re-lock bonus (DankAttn's BurstEdit idea as the plan's design A gives it; no DankAttn code is
    // ported).  The drafter remembers where its last proposal's match ended (`cursor_`); after an edit the
    // unchanged text that resumes matches just past that position, and while the streak gate is up those candidates
    // score a +`kRelockBonus` within `kRelockWindow` tokens, so the lookup re-locks onto the unchanged text instead
    // of a stale match.  A much longer match still wins (the bonus is not a veto), and a candidate that is
    // not a real match (below min_match) is never lifted by it.  Off, or with the gate down: propose() is
    // exactly as before - the switch only reorders candidates, and verify keeps the output either way.  Dormant
    // for every family until measured (qfn-drafts-145): the old program arms its own copy from its
    // DraftPolicy::burst_active(); no shared-tree caller sets it yet.
    static constexpr int kRelockWindow = 512;
    static constexpr int kRelockBonus = 16;

    /// The switch; turning it off disarms the cursor.
    void set_burst_edit(bool on) { burst_edit_ = on; if (!on) cursor_ = -1; }
    bool burst_edit() const { return burst_edit_; }
    /// The streak gate (the policy's burst_active() - back-to-back full lookup windows): the re-lock bonus
    /// is consulted only while it is up.  The cursor keeps its place across gaps.
    void set_burst_active(bool on) { burst_active_ = on; }
    bool burst_active() const { return burst_edit_ && burst_active_; }
    /// The history end of the last locked match (-1 = none yet).
    long long cursor() const { return cursor_; }

private:
    struct Slot {
        uint64_t key = 0;             // key hash + 1 (0 = empty)
        uint32_t pos[WAYS] = {};      // end positions, most recent first
        uint8_t n = 0;
    };
    Slot* find_slot(std::vector<Slot>& table, uint64_t key, bool insert, bool* fresh = nullptr);
    static void push(Slot* s, size_t end);
    uint64_t key_at(size_t end) const;
    uint64_t long_key_at(size_t end) const;
    void grow();   // (double both tables toward the capacity and lay the whole history into them again)

    int min_match_, max_match_;
    std::vector<int32_t> hist_;
    static constexpr uint32_t kLongBit = 1u << 31;
    std::vector<Slot> table_, long_;
    std::vector<uint32_t> dirty_;   // the slots in use (long table flagged), so a reset clears only those
    size_t mask_ = 0;
    size_t cap_ = 0;      // (the ceiling: the next power of two of twice capacity_tokens)
    size_t filled_ = 0;   // (slots holding a key: at half a table the tables double)
    size_t filled_long_ = 0;
    int last_match_ = 0;
    bool burst_edit_ = false;
    bool burst_active_ = false;
    long long cursor_ = -1;   // burst-a: the history end of the last locked match
};

}  // namespace maya::spec