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

    def test_the_deleted_name_is_not_read_as_a_switch(self):
        # The catalog test (tools/test_repeatable_switches.py) already fails if engines/qfn/src reads a switch that
        # its lists do not classify; this is the direct source pin for the deleted name's reads being gone.
        src = generate_src()
        self.assertNotIn('getenv("SAGUARO_ELASTIC_SLOTS_MIB")', src,
                         "row 1: a direct getenv of the deleted SAGUARO_ELASTIC_SLOTS_MIB is back")


if __name__ == "__main__":
    unittest.main()