// models/glm/tests/glm_draft_batch_test.cpp - the GLM host's batched drafts' rule (src/core/glm_draft_batch.hpp,
// PLAN-glm-draft-batch-144 items 1, 3 and 4): which of a step's conversations draft together, which group and slot of
// the NextN block's draft buffers each takes, why each one the planner left out sits out, that the window-cache fill
// reads no picture rows, and what a call does with a window under way.  CPU only: the rule is pure host C++ (no GPU,
// no engine, no pack) - the engine's half (glm_host.cu's host_draft_batch_run and the mark's window) runs what this
// file pins.
#include "glm_draft_batch.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace gh = maya::core::glmhost;
using gh::draft_want;
using gh::drafts_step;
using gh::group_depth;
using gh::group_steps;
using gh::plan_draft_batch;

static int g_failures = 0, g_checks = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

// A request that drafts: a window of `width` rows at p0, `keep` of them kept, the anchor standing on the last kept
// row, text to the anchor, `ask` drafts wanted.
static gh::DraftReqFacts req(uint64_t conv, int64_t p0, int keep, int ask, int64_t text_len = -1) {
    gh::DraftReqFacts f;
    f.conv = conv;
    f.have_rec = true;
    f.rec_valid = true;
    f.rec_p0 = p0;
    f.rec_keep = keep;
    f.anchor = p0 + keep;
    f.max_drafts = ask;
    f.text_len = text_len < 0 ? p0 + keep + 4 : text_len;
    return f;
}

// ---- the sit-out rules, each with its reason

static void test_every_rule_sits_a_row_out() {
    // the record is absent
    {
        gh::DraftReqFacts f = req(1, 8, 3, 2);
        f.have_rec = false;
        const gh::DraftPlan p = plan_draft_batch({f}, 4, 4, 4);
        CHECK(p.rows.size() == 1 && p.rows[0].sits_out);
        CHECK(p.rows[0].why == "no window record");
        CHECK(p.groups == 0 && p.rows[0].group == -1 && p.rows[0].slot == -1);
    }
    // the record is there but its rows never ran (a window that failed)
    {
        gh::DraftReqFacts f = req(1, 8, 3, 2);
        f.rec_valid = false;
        const gh::DraftPlan p = plan_draft_batch({f}, 4, 4, 4);
        CHECK(p.rows[0].sits_out && p.rows[0].why == "the window record is not valid");
    }
    // the record is valid but the window was never committed (keep < 1)
    {
        gh::DraftReqFacts f = req(1, 8, 3, 2);
        f.rec_keep = 0;
        f.anchor = f.rec_p0;   // (the anchor stands on the record as host_window's record leaves it)
        const gh::DraftPlan p = plan_draft_batch({f}, 4, 4, 4);
        CHECK(p.rows[0].sits_out && p.rows[0].why == "the window's rows were never committed");
    }
    // the record's anchor is not the request's (the conversation moved on, or a stale record)
    {
        gh::DraftReqFacts f = req(1, 8, 3, 2);
        f.anchor = f.rec_p0 + f.rec_keep + 1;
        const gh::DraftPlan p = plan_draft_batch({f}, 4, 4, 4);
        CHECK(p.rows[0].sits_out && p.rows[0].why == "the record's anchor does not stand on the request's");
    }
    // the request asks for no drafts
    {
        const gh::DraftPlan p = plan_draft_batch({req(1, 8, 3, 0)}, 4, 4, 4);
        CHECK(p.rows[0].sits_out && p.rows[0].why == "the request drafts none");
        const gh::DraftPlan q = plan_draft_batch({req(1, 8, 3, -5)}, 4, 4, 4);
        CHECK(q.rows[0].sits_out && q.rows[0].why == "the request drafts none");
    }
    // the request's text does not reach the anchor (a window of more than one kept row reads the tokens after it)
    {
        const gh::DraftPlan p = plan_draft_batch({req(1, 8, 3, 2, 10)}, 4, 4, 4);   // (p0 + keep = 11)
        CHECK(p.rows[0].sits_out && p.rows[0].why == "the request's text does not reach the anchor");
    }
    // ... and only then: one kept row fills no cache entry, so its text is never read
    {
        const gh::DraftPlan p = plan_draft_batch({req(1, 8, 1, 2, 8)}, 4, 4, 4);
        CHECK(!p.rows[0].sits_out && p.rows[0].why.empty());
    }
}

static void test_a_row_that_drafts_carries_the_record() {
    const gh::DraftPlan p = plan_draft_batch({req(7, 8, 3, 2)}, 4, 4, 4);
    CHECK(!p.rows[0].sits_out && p.rows[0].why.empty());
    CHECK(p.rows[0].want == 2 && p.rows[0].p0 == 8 && p.rows[0].keep == 3);
    CHECK(p.groups == 1 && p.rows[0].group == 0 && p.rows[0].slot == 0);
}

// ---- the clamps host_draft_run's serial body makes

static void test_want_is_clamped() {
    CHECK(draft_want(req(1, 0, 1, 2), 4, 4) == 2);
    CHECK(draft_want(req(1, 0, 1, 9), 4, 4) == 4);   // (what a window carries at most)
    CHECK(draft_want(req(1, 0, 1, 2), 4, 1) == 1);   // (the caller's stride)
    CHECK(draft_want(req(1, 0, 1, 0), 4, 4) == 0);
    CHECK(draft_want(req(1, 0, 1, -3), 4, 4) == 0);
    CHECK(draft_want(req(1, 0, 1, 2), 4, 0) == 0);   // (no stride: none - the engine resolves it before it calls)
    CHECK(draft_want(req(1, 0, 1, 2), -1, 4) == 0);   // (host_drafts() off)
}

// ---- the groups: the draft buffers' rows

static void test_groups_and_slots() {
    std::vector<gh::DraftReqFacts> five;
    for (int i = 0; i < 5; ++i) five.push_back(req((uint64_t) i, 4 * i, 3, 2));
    // five conversations, two slots a group: 0,0 then 1,1 then 2 - three groups, the rows in the order they came
    const gh::DraftPlan p = plan_draft_batch(five, 4, 4, 2);
    CHECK(p.rows.size() == 5 && p.groups == 3);
    const int want_group[5] = {0, 0, 1, 1, 2};
    const int want_slot[5] = {0, 1, 0, 1, 0};
    for (int i = 0; i < 5; ++i) {
        CHECK(!p.rows[(size_t) i].sits_out);
        CHECK(p.rows[(size_t) i].group == want_group[i]);
        CHECK(p.rows[(size_t) i].slot == want_slot[i]);
    }
    // ... and back: the conversations of a group never share a slot (rows_dsa reads `seq` for its runs)
    for (int g = 0; g < p.groups; ++g)
        for (int a = 0; a < 5; ++a)
            for (int b = a + 1; b < 5; ++b)
                if (p.rows[(size_t) a].group == g && p.rows[(size_t) b].group == g)
                    CHECK(p.rows[(size_t) a].slot != p.rows[(size_t) b].slot);
    // one slot a group: the serial path's shape, five groups
    const gh::DraftPlan q = plan_draft_batch(five, 4, 4, 1);
    CHECK(q.groups == 5);
    for (int i = 0; i < 5; ++i) CHECK(q.rows[(size_t) i].group == i && q.rows[(size_t) i].slot == 0);
    // more slots than rows: one group
    const gh::DraftPlan r = plan_draft_batch(five, 4, 4, 8);
    CHECK(r.groups == 1);
    for (int i = 0; i < 5; ++i) CHECK(r.rows[(size_t) i].group == 0 && r.rows[(size_t) i].slot == i);
    // slots < 1 is taken as 1 (the engine passes host_draft_alloc's hd_slots_, never 0)
    const gh::DraftPlan t = plan_draft_batch(five, 4, 4, 0);
    CHECK(t.groups == 5 && t.rows[0].slot == 0 && t.rows[4].slot == 0);
}

static void test_sitting_rows_take_no_group() {
    std::vector<gh::DraftReqFacts> mixed;
    mixed.push_back(req(1, 0, 3, 2));   // drafts
    gh::DraftReqFacts out = req(2, 0, 3, 2);
    out.have_rec = false;               // sits out
    mixed.push_back(out);
    mixed.push_back(req(3, 0, 3, 2));   // drafts
    mixed.push_back(req(4, 0, 3, 0));   // sits out: asks for none
    mixed.push_back(req(5, 0, 3, 2));   // drafts
    const gh::DraftPlan p = plan_draft_batch(mixed, 4, 4, 2);
    CHECK(p.groups == 2);
    CHECK(!p.rows[0].sits_out && p.rows[0].group == 0 && p.rows[0].slot == 0);
    CHECK(p.rows[1].sits_out && p.rows[1].group == -1 && p.rows[1].slot == -1);
    // the two that draft after the one that sat out take its place: the groups hold the rows that draft, not the
    // requests
    CHECK(!p.rows[2].sits_out && p.rows[2].group == 0 && p.rows[2].slot == 1);
    CHECK(p.rows[3].sits_out && p.rows[3].group == -1);
    CHECK(!p.rows[4].sits_out && p.rows[4].group == 1 && p.rows[4].slot == 0);
    CHECK(p.rows.size() == 5);   // (every request has its row, sitting or not)
}

static void test_empty_and_all_out() {
    const gh::DraftPlan none = plan_draft_batch({}, 4, 4, 4);
    CHECK(none.rows.empty() && none.groups == 0);
    gh::DraftReqFacts a = req(1, 0, 3, 2);
    a.have_rec = false;
    const gh::DraftPlan all = plan_draft_batch({a, a}, 4, 4, 4);
    CHECK(all.rows.size() == 2 && all.groups == 0);
    CHECK(group_depth(all, 0) == 0 && group_steps(all, 0) == 0);
}

// ---- the group's shape: the launches the engine runs

static void test_group_shape() {
    std::vector<gh::DraftReqFacts> four;
    four.push_back(req(1, 0, 3, 2));
    four.push_back(req(2, 0, 3, 4));
    four.push_back(req(3, 0, 3, 1));
    four.push_back(req(4, 0, 3, 3));
    const gh::DraftPlan p = plan_draft_batch(four, 4, 4, 4);
    CHECK(p.groups == 1 && group_depth(p, 0) == 4 && group_steps(p, 0) == 4);
    // a row that sits out is not a row of the group, and its drafts are not the group's
    four[1].have_rec = false;
    const gh::DraftPlan q = plan_draft_batch(four, 4, 4, 4);
    CHECK(group_depth(q, 0) == 3 && group_steps(q, 0) == 3);
    // ... and the steps are the ones the rows that draft run
    CHECK(drafts_step(q.rows[0], 0) && drafts_step(q.rows[0], 1) && !drafts_step(q.rows[0], 2));
    CHECK(!drafts_step(q.rows[1], 0));   // (the one that sat out runs nothing)
    CHECK(drafts_step(q.rows[2], 0) && !drafts_step(q.rows[2], 1));
    CHECK(!drafts_step(q.rows[3], -1));
    // a group with nothing in it
    CHECK(!drafts_step(q.rows[1], 0) && group_steps(q, 5) == 0 && group_depth(q, 5) == 0);
}

// ---- the host's window-cache fill reads no picture rows (item 3, glm-pictures-144's known gap 2)

static void test_the_fill_skips_the_image_rows() {
    // (the rule's value is what the engine hands mtpw_cache_rows' no_img; pinned here so a flip is a test failure,
    // not a quiet change of what the drafts' cache entries are filled from)
    CHECK(gh::kHostDraftFillSkipsImageRows);
}

// ---- the window under way (item 4): a width-1 step after a partly refused window rolls the recurrent states back

static void test_win_step() {
    // off (the default): no window is ever rolled back, however the mark reads
    CHECK(gh::win_step(false, -1) == gh::WinStep::none);
    CHECK(gh::win_step(false, 0) == gh::WinStep::none);
    CHECK(gh::win_step(false, 12) == gh::WinStep::none);
    // on, no window under way: the states stand where the mark says
    CHECK(gh::win_step(true, -1) == gh::WinStep::none);
    // on, a window under way (its first position in the mark): the states go back through the window's record
    CHECK(gh::win_step(true, 0) == gh::WinStep::rollback);
    CHECK(gh::win_step(true, 12) == gh::WinStep::rollback);
}

int main() {
    test_every_rule_sits_a_row_out();
    test_a_row_that_drafts_carries_the_record();
    test_want_is_clamped();
    test_groups_and_slots();
    test_sitting_rows_take_no_group();
    test_empty_and_all_out();
    test_group_shape();
    test_the_fill_skips_the_image_rows();
    test_win_step();
    std::printf("glm_draft_batch_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}