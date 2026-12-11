// include/strata/program/solo_in_place.hpp - SAGUARO_SOLO_IN_PLACE: the solo decode loop's window shape on a
// batch slot that is alone (PLAN-slot-alone-speed).
//
// A conversation alone in its batch slot decodes at solo speed IN PLACE: its next window is the solo loop's chain -
// its token and the proposals its own MTP drafter kept (--spec-min-p gated at draft time) - verified in one window
// on the slot's own sessions, committed by accepted prefix, the next round's drafts chained from the last accepted
// row.  A second conversation arriving drops it back to rc1's shape in place - SAGUARO_PIPED_MTP_DRAFTS a window on
// the pipelined groups, one a slot on the serial windows - while at most SAGUARO_PIPED_MTP_MAX conversations decode,
// and to plain windows above that: the shape is decided per window from who is active, and nothing of the
// conversation moves either way (no BSTOP, no copy).
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include <cstdint>

namespace strata::program::solo_in_place {

/// The draft width a slot's chain window carries while `nlive` conversations decode (PLAN-solo-mode-flag-2, one
/// rule for the serial and the pipelined windows alike): the solo width (`solo_width`, the solo loop's chain:
/// S_mtp - 1 drafts) while one conversation decodes; `piped_drafts` (SAGUARO_PIPED_MTP_DRAFTS on the pipelined
/// groups, rc1's shape; one - --batch-mtp's two rows - on the serial windows) while 2..`max_active`
/// (SAGUARO_PIPED_MTP_MAX) decode; none above it, where the pipelined groups leave the draft path altogether
/// (batch_groups::piped_mtp_on).  The card runs of 12-10 measured the earlier rule wrong - scaling the width DOWN
/// as conversations arrive lost (4 chats fewer drafts, 8 none) - so the width no longer scales: it is the solo
/// chain, rc1's band, or none.  A second conversation arriving therefore drops the lone slot's chain to the band
/// in place; the shape is decided per window from who is active, and nothing of the conversation moves either way.
inline int chain_width(int nlive, int solo_width, int piped_drafts, int max_active) {
    if (nlive <= 0 || max_active <= 0) return 0;
    if (nlive == 1) return solo_width > 0 ? solo_width : 0;
    if (nlive <= max_active) return piped_drafts > 0 ? piped_drafts : 0;
    return 0;
}

/// The proposals a slot left alone puts in its next window: its own (`n_draft`, what its drafter's last round kept
/// under --spec-min-p), at most `max_drafts` (the drafter's chain cap, --spec - 1 as the solo windows), no more than
/// it could keep (`left` tokens to its max_new - keeping k rows emits k tokens) or verify in the context
/// (piped_mtp_layout's rule: the window's last row at p + k needs p + k + 2 <= max_context), and no more than the
/// window's free rows (`free_rows`).  0: a one-row window this round.
inline int chain_drafts(int n_draft, int max_drafts, int64_t left, int64_t p, int64_t max_context, int free_rows) {
    int64_t w = n_draft;
    if (w > max_drafts) w = max_drafts;
    if (w > left - 1) w = left - 1;
    if (w > max_context - p - 2) w = max_context - p - 2;
    if (w > free_rows) w = free_rows;
    return w > 0 ? (int) w : 0;
}

/// The accepted prefix of a chain window: row j feeds a token at p + j (`fed[j]`) and `out[j]` is the pick after
/// it; `eos[j]` says the pick is an end-of-turn token.  Row 0 always commits (the slot's token; its pick the next
/// token), and draft j (row j + 1) commits while the target picked it (`out[j] == fed[j + 1]`), the pick is not an
/// end-of-turn token, the slot is not stopped, and the window may still emit and write: `produced + (j + 2) <=
/// max_new` and `p + (j + 3) <= max_context` - the --batch-mtp two-row rule (keep 2 when out[0] == fed[1] and the
/// same bounds at j = 0), generalised to the chain.  Returns 1..T.
inline int keep_prefix(const int32_t* out, const int32_t* fed, const bool* eos, int T,
                       int64_t produced, int64_t max_new, int64_t p, int64_t max_context, bool stop) {
    int keep = 1;
    for (int j = 0; j + 1 < T; ++j) {
        if (out[j] != fed[j + 1] || eos[j] || stop) break;
        if (produced + (j + 2) > max_new) break;
        if (p + (j + 3) > max_context) break;
        keep = j + 2;
    }
    return keep;
}

}  // namespace strata::program::solo_in_place