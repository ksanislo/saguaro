#!/usr/bin/env python3
"""tools/test_delete_engine_refusals.py - PLAN-p3-delete-engine-refusals, no card and no engine build: the
engine's grow-or-wait path no longer refuses a memory shortfall.  CTX-1 (ref/SPEC-saguaro.md: a memory shortfall
is a wait or a pause, nothing else); p3-grow-path's step 1 is what landed here - generate.cpp's
slot_grow_or_end says "BWAIT <slot> memory" on the protocol lines once per wait and returns 2 (the caller holds
the slot and retries it at the next settle), so this job's replaced slice is that function's own shortfall tail:
the ram/vram classification and its "no RAM is left" / "no VRAM is left" / "slot budget has no room to grow"
refusal stderr are gone, the slot's memory shortfall never ends the answer here (no `ram`/`vram` finish word),
and the hold cites no env budget (MEM-8: the budget comes from the plan).  The plan's item 2 allows the
source-independent check (the behaviour needs the engine RUNNING); the extraction is tools/engine_lines.py's
between over the function's two unique anchors, with the wait pinned present and the refusals pinned absent.
The plan's remaining deletions - give_floor (the staging ring's size), the SAGUARO_ELASTIC_SLOTS_MIB reads,
slot_admit_fit's refusal, the finish words' remaining callers - wait on p3-grow-path step 2's Broker and on
p3-delete-solo-session / p3-delete-qe-refusals; see REPORT-p3-delete-engine-refusals.md.

    python3 tools/test_delete_engine_refusals.py    (or: python -m unittest tools.test_delete_engine_refusals -v;
    stdlib only)"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools import engine_lines  # noqa: E402

GENERATE_CPP = ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp"

GROW_START = "auto slot_grow_or_end = [&]"
GROW_END = "auto copy_to_slot = [&]"
CTX1_TAG = "// p3-delete-engine-refusals (CTX-1)"
BWAIT_LINE = 'strata::platform::protocol_printf("BWAIT %d memory\\n", b)'


class SlotGrowOrEndTest(unittest.TestCase):
    """the grow-or-wait path's shortfall tail: a wait (BWAIT + return 2), never a refusal"""

    @classmethod
    def setUpClass(cls):
        cls.src = GENERATE_CPP.read_text(encoding="utf-8", errors="replace")
        cls.region = engine_lines.between(cls.src, GROW_START, GROW_END)
        # N1 (REVIEW-RESULT): the tail the deletion wrote - from its own CTX-1 comment to the copy_to_slot
        # anchor - so the wait's checks below can be tail-specific, not region-wide.
        cls.tail = engine_lines.between(cls.src, CTX1_TAG, GROW_END)

    # ---- the anchors: the extraction is only as good as their uniqueness ------------------------------------------------
    def test_the_anchors_are_unique(self):
        self.assertEqual(self.src.count(GROW_START), 1)
        self.assertEqual(self.src.count(GROW_END), 1)

    # ---- the wait is present (N1: tail-specific, not region-wide) ---------------------------------------------------------
    def test_the_shortfall_says_bwait_memory_on_the_protocol_lines(self):
        # The line sits at exactly two hold sites of the function - the q == 2 early return (step 1's nit
        # 0f8b6d75a0) and the table-exhausted tail - so deleting EITHER one drops the count below 2.
        self.assertEqual(self.region.count(BWAIT_LINE), 2)

    def test_the_shortfall_holds_the_slot_with_return_2(self):
        # The tail's own slice (CTX-1 comment -> the copy_to_slot anchor) carries exactly one return 2:
        # delete the tail's hold and the count drops to 0, even if the hold line stays.
        self.assertEqual(self.tail.count("return 2;"), 1)

    def test_the_hold_line_says_waits_not_a_refusal(self):
        self.assertIn('"saguaro batch: elastic slot %d waits at %lld tokens', self.region)

    def test_the_deletion_is_tagged(self):
        self.assertEqual(self.src.count(CTX1_TAG), 1)   # (the tail's anchor: the extraction cannot drift)

    # ---- the refusals are gone -------------------------------------------------------------------------------------------
    def test_no_ram_refusal_word(self):
        self.assertNotIn("no RAM is left", self.region)

    def test_no_vram_refusal_word(self):
        self.assertNotIn("no VRAM is left", self.region)

    def test_no_slot_budget_refusal_word(self):
        self.assertNotIn("the slot budget has no room to grow", self.region)

    def test_the_hold_cites_no_env_budget(self):
        self.assertNotIn("SAGUARO_ELASTIC_SLOTS_MIB", self.region)

    def test_no_ram_or_vram_finish_word(self):
        self.assertNotIn('slot_end(b, "ram"', self.region)
        self.assertNotIn('slot_end(b, "vram"', self.region)


if __name__ == "__main__":
    unittest.main(verbosity=2)