"""p3-delete-engine-refusals-2 item 2 - the CTX-1 pin over the deleted engine memory refusals.

The plan (PLAN-p3-delete-engine-refusals-2.md, after p3-grow-path's Broker landed) deletes the engine's memory
refusals, fixed floors and budgets: a memory shortfall is a wait (the Broker's admission wait / BWAIT) or a pause,
nothing else.  Each deletion is pinned here as a source-independent check - the engine source no longer carries the
deleted read / refusal / finish word, so the engine cannot emit it on any path, fake or real (CPU only: no engine
build, no card, no engine run).  Rule: CTX-1 (ref/SPEC-saguaro.md - DECIDED, Ken 12-15 binding: a conversation
that cannot fit is not a valid state; the request waits, it is never failed for memory).

Rows (ref/PLAN-p3-delete-engine-refusals.md, re-filed after grow-path):
  * row 1 - SAGUARO_ELASTIC_SLOTS_MIB's reads: the slot table's sizing no longer comes from an env read.
  * row 2 - give_floor: the staging ring's floor (the Broker's working-minimum give sizes it).
  * row 3 - give_tail: the dead tail of slot_admit_fit's budget refusal.
  * row 4 - slot_admit_fit's memory refusal strings and the admission classifiers that turn them into a BADM
    ram/solo marker (grow-path's BWAIT is the wait; the memory refusal marker is gone).
  * row 6 - the ram/vram finish words of a slot that memory ends (the slot holds with BWAIT instead).

The grep post-condition (item 1) - no "no VRAM is left" / "no RAM is left" in engines/qfn - closes together with
the successor jobs that own the refusals still live on paths this job does not replace (ref/REVIEW-RESULT.md F1:
the solo ERR paths are p3-delete-solo-session's, the expert-cache stderr and the history comments are
p3-delete-qe-refusals's).  This pin therefore checks the slice this job deletes, not those successors' hits.

    python -m unittest tools.test_delete_engine_refusals -v
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATE = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"


def generate_src() -> str:
    return GENERATE.read_text(encoding="utf-8", errors="replace")


class Row1SlotBudgetNoLongerAnEnvRead(unittest.TestCase):
    """Row 1: the slot table's per-card budget is no longer read from SAGUARO_ELASTIC_SLOTS_MIB.  The reads at the
    two load-time sizing sites are gone (the budget is the compiled per-card default the plan's figure replaces);
    a re-added env read of the deleted name fails this."""

    def test_the_engine_no_longer_reads_the_deleted_env(self):
        src = generate_src()
        self.assertNotIn('elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB"', src,
                         "row 1: the slot budget is read from SAGUARO_ELASTIC_SLOTS_MIB again - the deleted env read "
                         "is back (PLAN-p3-delete-engine-refusals-2 row 1; MEM-8: the budget comes from the plan)")

    def test_the_deleted_name_is_gone_from_the_engine(self):
        # Rows 1/3/4 removed every SAGUARO_ELASTIC_SLOTS_MIB reference from the engine: the two budget reads, the
        # slot-budget refusal and its classifier, and the slot_grow_or_end wait detail.  The bare name is gone, so
        # this is the strongest form of the pin - and lint-safe (tools/check_env_ban.py matches read shapes such as
        # a getenv call, not a bare name, so asserting the name's absence here does not itself read as one).
        src = generate_src()
        self.assertNotIn("SAGUARO_ELASTIC_SLOTS_MIB", src,
                         "row 1: the deleted SAGUARO_ELASTIC_SLOTS_MIB name is back in the engine")


class Row2StagingRingStaysSized(unittest.TestCase):
    """Row 2: give_floor IS the staging ring (MEM-8's floor) - the caller's sizing the routine give seat passes to
    ExpertVramEvictable, which evict_experts.hpp requires ("never a compiled constant").  grow-path's Broker added a
    SECOND seat at the working minimum 0 alongside it and kept the routine seat's ring (generate.cpp: "the routine
    seat keeps give_floor exactly as it was").  So row 2 deletes nothing: the ring is already sized.  This pin guards
    the invariant - deleting give_floor would leave the routine seat's ring unsized (ref/REVIEW-RESULT.md F1)."""

    def test_the_routine_seat_still_sizes_its_staging_ring(self):
        src = generate_src()
        self.assertIn("const int64_t give_floor = 128;", src,
                      "row 2: give_floor (the staging ring's floor) is gone - the routine give seat's ring is unsized "
                      "(MEM-8; ref/REVIEW-RESULT.md F1: deleting it leaves the ring unsized)")
        self.assertIn("gvev[k] = make_vram_evictable(k, give_floor);", src,
                      "row 2: the routine seat no longer passes give_floor as its staging ring")
        self.assertIn("grow_gvev[k] = make_vram_evictable(k, 0);", src,
                      "row 2: the Broker's rank-7 seat (working minimum 0) is gone")


class Row3GiveTailGone(unittest.TestCase):
    """Row 3: give_tail - the diagnostic tail appended to slot_admit_fit's budget refusal - is gone.  It had exactly
    one use (inside that refusal); row 4 removed the refusal, so the tail is dead and deleted."""

    def test_the_dead_give_tail_is_gone(self):
        src = generate_src()
        self.assertNotIn("give_tail", src,
                         "row 3: give_tail is back - its only use was slot_admit_fit's budget refusal, which row 4 "
                         "deleted (PLAN-p3-delete-engine-refusals-2 row 3)")


class Row4MemoryRefusalGone(unittest.TestCase):
    """Row 4: slot_admit_fit's memory refusal strings and the admission classifiers that turned them into a BADM
    ram/solo marker are gone.  A memory shortfall is a wait (the Broker's BWAIT) and the slot is marked solo - the
    request is continued in the main context, never failed for memory (CTX-1).  The neutral line names the state;
    the device's own words still carry no marker.  (The solo-session ERR paths and the expert-cache stderr are NOT
    touched here - they are p3-delete-solo-session's and p3-delete-qe-refusals's, ref/REVIEW-RESULT.md F1.)"""

    def test_the_ram_classifier_and_budget_refusal_are_gone(self):
        src = generate_src()
        self.assertNotIn("adm_ram", src,
                         "row 4: the ram classifier is back - a memory shortfall is a wait marked solo, never a "
                         "ram/solo refusal split (PLAN-p3-delete-engine-refusals-2 row 4; CTX-1)")
        self.assertNotIn("the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room", src,
                         "row 4: slot_admit_fit's slot-budget refusal is back")
        self.assertNotIn('adm_ram ? " ram" : adm_solo', src,
                         "row 4: the BADM line classifies on adm_ram again")

    def test_the_neutral_line_and_solo_marker_are_in(self):
        src = generate_src()
        self.assertIn('e = "elastic slots: the slot is not backed for this conversation";', src,
                      "row 4: the neutral admission line is gone")
        self.assertIn('adm_solo = err.rfind("elastic slots: the slot is not backed", 0) == 0;', src,
                      "row 4: the serial classifier no longer marks the neutral line solo")
        self.assertIn('adm_solo ? " solo" : "");', src,
                      "row 4: the BADM line no longer marks a memory shortfall solo")


if __name__ == "__main__":
    unittest.main()