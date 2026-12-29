// src/core/glm_draft_batch.hpp - which of a step's conversations the GLM host drafts together, and how they are cut
// into the groups the NextN block's draft buffers hold (docs/design/GLM-ON-HOST.md unit 4;
// PLAN-glm-draft-batch-144 item 1).
//
// The host's drafts today (src/core/glm_host.cu's host_draft_run) walk the step's requests one after another and run
// each one's chain a step at a time: R conversations x W steps of single-row launches, each step's result read back
// before the next feeds on it.  The old program batches the same step - mtpw_draft_queue (src/core/glm_mtp_rows.cu)
// collects every conversation that drafts that far and runs the block once for all of them
// (mtpw_draft_rows), reading the step's ids back once.  This header is the half of that batching that is a rule and
// not a launch: from the requests' facts alone, which conversations draft, how many drafts each, and which group and
// slot of the draft buffers each takes.  The engine runs the groups (glm_draft_batch_run in glm_host.cu).
//
// A conversation that cannot draft sits out without holding the others: no window record, one the request's anchor
// does not stand on, one whose rows were never committed, one the request asks for no drafts of, or one whose text
// does not reach the anchor.  Each says why, so the engine can put the reason beside the row it left out.
//
// The groups are the host's draft buffers' rows (hd_slots_): a group of at most `slots` conversations, its rows'
// per-slot buffers (the embeddings, the hidden states, the concatenated queries) addressed by slot, the batched rows
// (RowsState's) by the packed index of the group.  Two conversations never share a slot - rows_dsa reads a row's
// `seq` to find the runs of consecutive positions it walks, and two rows of one conversation would look like one run.
//
// Pure host C++: no CUDA, no HIP, no engine header (the CPU unit test - models/glm/tests/glm_draft_batch_test.cpp -
// runs it directly, and the engine's HIP build compiles it unchanged).  The pattern is glm_mem_route.hpp's: the rule
// in a header of its own, the engine's call beside it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::core {
namespace glmhost {

// The host's window-cache fill reads no picture rows (PLAN-glm-draft-batch-144 item 3, glm-pictures-144's known
// gap 2): mtpw_cache_rows' no_img.  The engine's image rows are seated per sequence (seq_, image_row / image_row_in)
// and the host has no sequences - so an interleaved text chat's empty seat clears an image chat's rows before its
// window-cache fill reads them, and the fill would embed the wrong row for the entry.  The host's fill reads the
// token's own embedding instead, which is what it has.  The old program's mtpw_draft_queue keeps reading them
// (mtpw_cache_rows' default), unchanged.
constexpr bool kHostDraftFillSkipsImageRows = true;

// One request as the planner sees it: what host_draft_run reads off the request and off the conversation's window
// record (HostDraftRec), and nothing else.  have_rec false is the record's absence; the rest are its fields.
struct DraftReqFacts {
    uint64_t conv = 0;
    bool have_rec = false;      // the conversation carries a window record at all
    bool rec_valid = false;     // its rows ran (HostDraftRec::valid)
    int64_t rec_p0 = 0;         // the window's first position
    int rec_keep = 0;           // the rows of it the host kept (host_commit's)
    int64_t anchor = 0;         // the request's anchor: the position the drafts continue from
    int max_drafts = 0;         // what the request asks for
    int64_t text_len = 0;       // the tokens the request holds
};

// One request's place in the plan.  group / slot are -1 while the row sits out: a conversation the planner left
// out takes no buffer of the group, and the engine skips it without opening its regions.
struct DraftRowPlan {
    int group = -1;
    int slot = -1;
    int want = 0;      // the drafts to run (0: none)
    int64_t p0 = 0;    // the record's window start
    int keep = 0;      // the rows kept of it
    bool sits_out = true;
    std::string why;   // why it sits out (empty when it does not)
};

struct DraftPlan {
    std::vector<DraftRowPlan> rows;   // one a request, in the order they came
    int groups = 0;                   // the groups the rows that draft are cut into
};

// The drafts a request may run: what it asks for, capped at what a window carries and at the caller's stride - the
// same clamp host_draft_run's serial body makes (std::min(std::clamp(max_drafts, 0, drafts), stride)).  The engine
// resolves the stride before it calls (out.stride, or host_drafts() when the caller left it), so it is never 0 here;
// a 0 or a negative one would give a request no drafts, which the planner takes for sitting out.
inline int draft_want(const DraftReqFacts& f, int drafts, int stride) {
    return std::min(std::clamp(f.max_drafts, 0, std::max(0, drafts)), stride);
}

// The plan for a step's requests: the ones that can draft, in the order they came, cut into groups of at most
// `slots` rows.  `drafts` is the engine's host_drafts() (the drafts a window carries at most) and `stride` the
// caller's (host_draft_run's out.stride).  slots < 1 is taken as 1: a group of one row is the serial path's shape.
inline DraftPlan plan_draft_batch(const std::vector<DraftReqFacts>& reqs, int drafts, int stride, int slots) {
    DraftPlan plan;
    plan.rows.resize(reqs.size());
    const int s = std::max(1, slots);
    int active = 0;
    for (size_t i = 0; i < reqs.size(); ++i) {
        DraftRowPlan& r = plan.rows[i];
        const DraftReqFacts& f = reqs[i];
        r.want = std::max(0, draft_want(f, drafts, stride));
        r.p0 = f.rec_p0;
        r.keep = f.rec_keep;
        if (!f.have_rec) {
            r.why = "no window record";
        } else if (!f.rec_valid) {
            r.why = "the window record is not valid";
        } else if (f.rec_keep < 1) {
            // the window failed or has not been kept yet: its hidden-state row before the first would read out of
            // the record and out of the request's text
            r.why = "the window's rows were never committed";
        } else if (f.rec_p0 + f.rec_keep != f.anchor) {
            r.why = "the record's anchor does not stand on the request's";
        } else if (r.want <= 0) {
            r.why = "the request drafts none";
        } else if (f.rec_keep > 1 && f.rec_p0 + f.rec_keep > f.text_len) {
            // the NextN block's cache entries p0 .. p0 + keep - 2 read the tokens after the anchor's
            r.why = "the request's text does not reach the anchor";
        } else {
            r.sits_out = false;
            r.why.clear();
            r.group = active / s;
            r.slot = active % s;
            ++active;
        }
    }
    plan.groups = (active + s - 1) / s;
    return plan;
}

// The rows of group g that draft at all (its nr at the group's first step: a row with fewer drafts drops out at its
// own step, the group's rows never shrink below this).
inline int group_depth(const DraftPlan& plan, int g) {
    int n = 0;
    for (const DraftRowPlan& r : plan.rows)
        if (!r.sits_out && r.group == g && r.want > 0) ++n;
    return n;
}

// The launches group g runs: the most drafts any of its rows asks for (0: the group drafts nothing).
inline int group_steps(const DraftPlan& plan, int g) {
    int d = 0;
    for (const DraftRowPlan& r : plan.rows)
        if (!r.sits_out && r.group == g) d = std::max(d, r.want);
    return d;
}

// Whether a row runs the group's chain step j (its drafts reach that far).
inline bool drafts_step(const DraftRowPlan& r, int j) { return !r.sits_out && j >= 0 && j < r.want; }

// What a call does with a conversation whose position mark says a verify window ran over its recurrent states and
// was never committed (HostMark::win, glm_host.cu): roll the states back through the window's record before they
// are trusted, or leave them.  The rollback belongs to the batch switch - off, host_window writes no window under
// way and no call rolls anything back (PLAN-glm-draft-batch-144 item 4; docs/design/IK2-ON-HOST.md's hosted_
// rollback, the shape this ports).
enum class WinStep { none, rollback };
inline WinStep win_step(bool batch_on, int64_t mark_win) {
    return (batch_on && mark_win >= 0) ? WinStep::rollback : WinStep::none;
}

}  // namespace glmhost
}  // namespace maya::core