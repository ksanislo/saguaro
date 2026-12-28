// models/ling/tests/ling_rows_test.cpp - the shared step's rules with no card (ling-batch-144 step 1): when a
// step's rows run in one forward - one rope level, no row turns its stored rows, every row's positions inside the
// room its state holds - and the sentinels the rows' state positions carry while the call runs (unknown until the
// call is done, the old values remembered for the put-back of a call that failed before it ran).  The engine's own
// host_bind_rows / step_rows need a card; the card runs are in the report.
#include "ling/ling_rows.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <span>
#include <vector>

namespace lg = saguaro::model::ling;

static int failures = 0, checks = 0;
#define CHECK(x) (++checks, (x) ? (void) 0 : (++failures, (void) std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x)))

// ---- step_shares: when a step's rows run in one forward ----------------------------------------------------------

static lg::StepRow row(uint64_t conv, int64_t pos, int64_t ctx, int level = 0, bool turns = false) {
    lg::StepRow r;
    r.conv = conv;
    r.pos = pos;
    r.end = pos + 1;
    r.ctx = ctx;
    r.level = level;
    r.turns = turns;
    return r;
}

static void shares() {
    const std::vector<lg::StepRow> none;
    CHECK(!lg::step_shares(none));   // (an empty step shares nothing)
    // one row inside its room at one level: shares
    CHECK(lg::step_shares(std::vector<lg::StepRow>{row(1, 10, 100)}));
    // two rows at the one level, both inside their rooms: shares
    CHECK(lg::step_shares(std::vector<lg::StepRow>{row(1, 10, 100), row(2, 20, 100)}));
    // a row at another rope level: the engine's rope level is one a call - does not share, in either order
    CHECK(!lg::step_shares(std::vector<lg::StepRow>{row(1, 10, 100, 0), row(2, 20, 100, 1)}));
    CHECK(!lg::step_shares(std::vector<lg::StepRow>{row(1, 10, 100, 1), row(2, 20, 100, 0)}));
    // a row the call would turn (crossing the trained context): does not share
    CHECK(!lg::step_shares(std::vector<lg::StepRow>{row(1, 10, 100), row(2, 20, 100, 0, true)}));
    // a row whose positions are out of its room: does not share
    {
        lg::StepRow past = row(1, 99, 100);
        past.end = 101;   // (the last cell is past the context)
        CHECK(!lg::step_shares(std::vector<lg::StepRow>{row(2, 10, 100), past}));
    }
    {
        lg::StepRow neg = row(1, -1, 100);   // (a negative position)
        CHECK(!lg::step_shares(std::vector<lg::StepRow>{neg}));
    }
    {
        lg::StepRow back = row(1, 10, 100);
        back.end = 9;   // (the end stands before the position)
        CHECK(!lg::step_shares(std::vector<lg::StepRow>{back}));
    }
}

// ---- SharedStepMarks: the sentinels a shared step's rows carry ----------------------------------------------------

static void marks() {
    CHECK(lg::kUnknownLen == -1);
    // mark -> every position unknown; put_back -> the old values (a call that failed before it ran)
    {
        int64_t a = 42, b = 7;
        std::array<int64_t*, 2> lens = {&a, &b};
        lg::SharedStepMarks m(2);
        CHECK(!m.marked());
        m.mark(lens);
        CHECK(m.marked());
        CHECK(a == lg::kUnknownLen && b == lg::kUnknownLen);
        m.put_back();
        CHECK(a == 42 && b == 7);
    }
    // done -> each row's position moves on by what the call did (the step's cells)
    {
        int64_t a = 42, b = 7;
        std::array<int64_t*, 2> lens = {&a, &b};
        lg::SharedStepMarks m(2);
        m.mark(lens);
        CHECK(a == -1 && b == -1);
        std::array<int64_t, 2> pos = {42, 7};
        m.done(pos, 4);
        CHECK(a == 46 && b == 11);
    }
    // a null row is skipped by mark and put_back; the others still go back
    {
        int64_t a = 5, c = 9;
        std::array<int64_t*, 3> lens = {&a, nullptr, &c};
        lg::SharedStepMarks m(3);
        m.mark(lens);
        CHECK(a == -1 && c == -1);
        m.put_back();
        CHECK(a == 5 && c == 9);
    }
    // put_back before mark: a no-op, nothing changes
    {
        int64_t a = 42;
        std::array<int64_t*, 1> lens = {&a};
        lg::SharedStepMarks m(1);
        m.put_back();
        CHECK(!m.marked() && a == 42);
    }
    // done with fewer positions than rows: only the rows it has positions for move; the rest stand at the sentinel
    // (a stopped call's fewer tokens stand, as run()'s done < n leaves them)
    {
        int64_t a = 3, b = 7;
        std::array<int64_t*, 2> lens = {&a, &b};
        lg::SharedStepMarks m(2);
        m.mark(lens);
        std::array<int64_t, 1> pos = {3};
        m.done(std::span<const int64_t>(pos.data(), 1), 2);
        CHECK(a == 5);
        CHECK(b == -1);
    }
}

int main() {
    shares();
    marks();
    std::printf("ling_rows_test: %d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}