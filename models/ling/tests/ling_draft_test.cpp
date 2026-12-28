// models/ling/tests/ling_draft_test.cpp - the drafter's and the window's rules with no card (ling-draft-144 steps 2
// and 3): what a decode window commits after the host has chosen, when the KDA states roll back, where the
// drafter's catch-up over its hidden ring starts, and what LingDrafter hands the host - one proposal per row, the
// drafts and their probabilities at the stride, and a row that fails drafting nothing while the answer goes on.
// The engine's own step_window / commit_window / mtp_draft need a card; the card runs are in the report.
#include "ling/ling_draft.hpp"
#include "ling/ling_spec.hpp"
#include "ling/ling_window.hpp"
#include "saguaro/model/model.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace sm = saguaro::model;
namespace lg = saguaro::model::ling;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

// ---- the window's rules --------------------------------------------------------------------------------------------

static void window_rules() {
    CHECK(lg::cells_kept(4, 4) == 4 && lg::cells_kept(4, 1) == 1 && lg::cells_kept(4, 0) == 0 && lg::cells_kept(4, 9) == 4);
    lg::WindowRow whole{100, 4, 4}, part{100, 4, 2}, none{100, 4, 0};
    CHECK(!lg::kda_rolls_back(whole));
    CHECK(lg::kda_rolls_back(part));   // (a partly accepted window: the recurrence stands past what was kept)
    CHECK(!lg::kda_rolls_back(none));
    CHECK(lg::kda_rolls_back(lg::WindowRow{100, 1, 1}) == false);   // (a plain step)
    // the drafter's catch-up: from where its K/V stands, never past the ring's reach back from the anchor
    CHECK(lg::ring_catch_up(0, 10, 256) == 0);
    CHECK(lg::ring_catch_up(5, 10, 256) == 5);          // (its K/V stands behind: it catches up from there)
    CHECK(lg::ring_catch_up(9, 10, 256) == 9);          // (nothing to do)
    CHECK(lg::ring_catch_up(0, 10, 4) == 7);            // (the ring reaches back four: no older row)
    CHECK(lg::ring_catch_up(0, 1, 256) == 0);
    CHECK(lg::ring_catch_up(200, 10, 256) == 200);      // (a K/V past the anchor: the loop runs nowhere)
}

// A step of three tokens a row over two chats: the host keeps all of the first and one of the second.
static void window_log() {
    lg::WindowLog log(1);
    const int64_t pos[2] = {10, 20};
    const int32_t tokens[6] = {1, 2, 3, 4, 5, 6};
    log.began(0, 3, std::span<const int64_t>(pos, 2), tokens);
    CHECK(log.any());
    const std::vector<lg::WindowRow> rows = log.keep(0, (const int[]){3, 1}, 2);
    CHECK(rows.size() == 2);
    if (rows.size() == 2) {
        CHECK(rows[0].pos == 10 && rows[0].width == 3 && rows[0].cells == 3 && !lg::kda_rolls_back(rows[0]));
        CHECK(rows[1].pos == 20 && rows[1].width == 3 && rows[1].cells == 1 && lg::kda_rolls_back(rows[1]));
    }
    const std::vector<int32_t>& tk = log.tokens(0);
    CHECK(tk.size() == 6 && tk[0] == 1 && tk[5] == 6);
    // a plain step commits nothing
    lg::WindowLog plain(1);
    plain.began(0, 1, std::span<const int64_t>(pos, 2), tokens);
    CHECK(!plain.any() && plain.keep(0, (const int[]){1, 1}, 2).empty());
    // more rows kept than the step ran, and fewer rows than the step ran: both stay inside the width
    lg::WindowLog wide(1);
    wide.began(0, 2, std::span<const int64_t>(pos, 1), tokens);
    const std::vector<lg::WindowRow> clamped = wide.keep(0, (const int[]){7}, 3);
    CHECK(clamped.size() == 1 && clamped[0].cells == 2);
}

// ---- the drafter's contract ------------------------------------------------------------------------------------------

static sm::spec::DraftReq req(int64_t pos, int32_t anchor, int max) {
    sm::spec::DraftReq r;
    r.row.conv = (uint64_t) pos;
    r.row.pos = pos;
    r.anchor = anchor;
    r.max_drafts = max;
    return r;
}

static void drafter() {
    // A fake engine over the batched seam (ling-batch-144 step 2): the whole step's rows at once.  The first row
    // drafts, the second drafts nothing (the engine's own per-row rule: no room, a past position).  `calls` pins
    // one call a step - the rows used to run one after another here, and a step of R rows took R calls.
    int calls = 0;
    lg::DraftRows engine = [&calls](std::span<const sm::spec::DraftReq> reqs, int max,
                                    std::vector<std::vector<int>>& tokens, std::vector<std::vector<float>>& q,
                                    std::string& err) {
        ++calls;
        tokens.assign(reqs.size(), {});
        q.assign(reqs.size(), {});
        for (size_t i = 0; i < reqs.size(); ++i) {
            const sm::spec::DraftReq& r = reqs[i];
            if (r.row.conv == 20) continue;   // (this row drafts nothing: the engine's per-row rule)
            const int n = std::min({max, r.max_drafts, 2});
            for (int k = 0; k < n; ++k) {
                tokens[i].push_back(100 + r.anchor + k);
                q[i].push_back(0.9f - 0.1f * (float) k);
            }
        }
        return true;
    };
    lg::LingDrafter d(engine, 3);
    CHECK(d.kind() == sm::DraftKind::mtp);
    CHECK(d.max_drafts() == 3 && d.max_drafts_beside() == 3);
    CHECK(!d.sizes_alone() && !d.width_by_cost());   // (the host weighs the width)

    std::vector<int32_t> t(2 * 2, 0);
    std::vector<float> q(2 * 2, 0.0f);
    std::vector<int> n(2, -1);
    sm::spec::DraftOut out{t, q, n, 2, nullptr};
    const sm::spec::DraftReq reqs[2] = {req(10, 7, 3), req(20, 8, 3)};
    const sm::Status st = d.propose(std::span<const sm::spec::DraftReq>(reqs, 2), out);
    CHECK(st.ok);   // (the step's rows go on: the row that drafts nothing takes n = 0)
    CHECK(calls == 1);   // (one call a step: the whole step's rows at once)
    CHECK(n[0] == 2 && n[1] == 0);
    CHECK(t[0] == 107 && t[1] == 108);
    CHECK(q[0] > 0.85f && q[0] < 0.95f && q[1] > 0.75f && q[1] < 0.85f);
    CHECK(t[2] == 0 && t[3] == 0);   // (the row that drafts nothing's slots: nothing written)

    // the row asks for fewer than the drafter offers: it gets what it asked for (one call again)
    std::vector<int32_t> t2(2, 0);
    std::vector<float> q2(2, 0.0f);
    std::vector<int> n2(1, -1);
    sm::spec::DraftOut out2{t2, q2, n2, 1, nullptr};
    const sm::spec::DraftReq one = req(10, 7, 1);
    CHECK(d.propose(std::span<const sm::spec::DraftReq>(&one, 1), out2).ok);
    CHECK(n2[0] == 1 && t2[0] == 107);
    CHECK(calls == 2);

    // a call that cannot run at all: the step's rows go on without drafts (the answer does not end)
    lg::LingDrafter refuse(
        [](std::span<const sm::spec::DraftReq>, int, std::vector<std::vector<int>>&,
           std::vector<std::vector<float>>&, std::string& err) {
            err = "the MTP block is not loaded";
            return false;
        },
        3);
    std::vector<int32_t> t3(2, 0);
    std::vector<float> q3(2, 0.0f);
    std::vector<int> n3(2, 5);
    sm::spec::DraftOut out3{t3, q3, n3, 1, nullptr};
    CHECK(refuse.propose(std::span<const sm::spec::DraftReq>(reqs, 2), out3).ok);
    CHECK(n3[0] == 0 && n3[1] == 0);   // (every row of the step, the rows that would have drafted included)

    // an unbound drafter and one with no drafts to offer fail the call (the host then decodes without drafts)
    lg::LingDrafter none(nullptr, 3);
    CHECK(!none.propose(std::span<const sm::spec::DraftReq>(&one, 1), out2).ok);
    lg::LingDrafter empty(engine, 0);
    CHECK(!empty.propose(std::span<const sm::spec::DraftReq>(&one, 1), out2).ok);
    CHECK(empty.max_drafts() == 0);
}

// ---- the draft's hold on the conversation's meta part ------------------------------------------------------------------

// REVIEW-RESULT-ling-draft-144 finding 1: bind_row() sets the in-call sentinel (meta.len = -1) while a call runs,
// and draft_row() never put the conversation's length back - the same step's decode was refused (its position is
// neither 0 nor -1) and the chat died on the first drafted step.  The guard is the put-back: draft_row() holds it
// from a successful bind_row() to every exit, a failure included, and the conversation stands where it stood (the
// draft writes no new trunk rows).  The engine's own draft_row() needs a card; this pins the contract around it.
static void meta_guard() {
    lg::StateMeta m;
    m.len = 42;
    {
        lg::MetaGuard g{&m, m.len};
        m.len = -1;   // (the in-call sentinel, as bind_row() sets it)
        CHECK(m.len == -1);
    }
    CHECK(m.len == 42);   // (the exit puts the conversation's length back: the step's decode is not refused)
    try {
        lg::MetaGuard g{&m, m.len};
        m.len = -1;
        throw std::runtime_error("the draft failed");
    } catch (...) {
    }
    CHECK(m.len == 42);   // (a failed draft puts it back too: the answer goes on without drafts)
    lg::MetaGuard none{nullptr, 0};   // (a conversation with no meta part: nothing to put back)
    (void) none;
}

// ---- the draft's hold on the conversation's rope level -----------------------------------------------------------------

// REVIEW-RESULT-ling-draft-144 finding 1, the other half: bind_row() sets a SECOND in-call sentinel - when the call
// turns the rows it marks the conversation's rope level kMixed over [0, pos) - and run() puts both back while
// draft_row() and keep() put back neither, so an elastic-YaRN chat died exactly at the trained-context crossing:
// the step whose row stands at pos == ctx_train has draft_row bind first, turn the rows, leave kMixed standing, and
// the same step's decode refuses the chat (bind_row reads kMixed and fails).  RopeGuard is that put-back; this pins
// the span it covers and that it runs on every exit, a failure included.  The engine's own turning needs a card.
static void rope_guard() {
    std::vector<uint8_t> levels(64, (uint8_t) lg::kPlain);
    sm::PartView rope;
    rope.host.base = levels.data();
    rope.host.bytes = levels.size();
    std::vector<sm::PartView> parts{rope};
    sm::KvView kv{parts};
    lg::PartIndex ix;
    ix.rope = 0;
    // a call that turned the rows: the mark stands inside it, and the level the engine is at goes back over [0, pos)
    lg::set_row_level(ix, kv, 0, 64, lg::kMixed);
    CHECK(lg::row_level(ix, kv, 40) == lg::kMixed);
    {
        lg::RopeGuard g{&ix, &kv, true, 40, [] { return true; }};   // (the engine crossed: YaRN)
        CHECK(lg::row_level(ix, kv, 40) == lg::kMixed);
    }
    CHECK(lg::row_level(ix, kv, 40) == lg::kYarn);
    CHECK(levels[0] == (uint8_t) lg::kYarn && levels[39] == (uint8_t) lg::kYarn);
    CHECK(levels[40] == (uint8_t) lg::kMixed);   // (the span bind_row() marked is exactly [0, pos), no wider)
    // a failed draft puts it back too: the answer goes on without drafts, and the step's decode is not refused
    lg::set_row_level(ix, kv, 0, 64, lg::kMixed);
    try {
        lg::RopeGuard g{&ix, &kv, true, 40, [] { return false; }};
        throw std::runtime_error("the draft failed");
    } catch (...) {
    }
    CHECK(lg::row_level(ix, kv, 40) == lg::kPlain);
    // a call that did not turn the rows marks nothing, so it puts nothing back either
    lg::set_row_level(ix, kv, 0, 64, lg::kYarn);
    {
        lg::RopeGuard g{&ix, &kv, false, 40, [] { return false; }};
    }
    CHECK(lg::row_level(ix, kv, 40) == lg::kYarn);
    // a conversation with no rope part (the context is within the trained one): nothing to put back, nothing to read
    lg::PartIndex plain;
    sm::KvView none{};
    lg::RopeGuard g{&plain, &none, true, 40, [] { return true; }};
    (void) g;
    CHECK(lg::row_level(plain, none, 40) == lg::kPlain);
}

int main() {
    window_rules();
    window_log();
    drafter();
    meta_guard();
    rope_guard();
    std::printf("ling_draft_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
