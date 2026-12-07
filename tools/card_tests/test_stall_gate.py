#!/usr/bin/env python3
"""tools/card_tests/test_stall_gate.py - stall_gate's analysis on fake engine logs, no card and no GPU.

The card run (tools/card_tests/stall_gate.sh) needs the cards and a loaded model; the analysis half does not.  This
feeds stall_gate fake engine logs - the detector's stall lines mixed into ordinary serve output - and pins what the
release gate reads off a card run:

  parse_stall_lines - every 'saguaro batch: stall N ms: <step>' line, in order, with its step verbatim; ordinary
                      lines (BT / BDONE / INFO / the detector's start-up line) skipped; a fractional ms still parses;
  worst / verdict   - PASS when no gap is over the gate, FAIL naming the worst over-gap and the step that held it;
                      a run with no stalls PASSes; the gate bar is exclusive (a gap exactly at it passes);
  report            - carries every detector line whatever the verdict, so a PASS still says what happened between
                      windows and a FAIL names the step;
  run_verdict       - the card run's whole verdict: the stall verdict weighed with the workload's own health - a
                      run with workload errors, no completed turn or a failed restart FAILs whatever the detector
                      said (a degenerate run proves nothing: the detector said nothing because no work ran).

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_stall_gate.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stall_gate as SG  # noqa: E402


class TestParse(unittest.TestCase):
    def test_finds_stall_lines_in_order(self):
        log = (
            "saguaro batch: stall detector on: a batch window that has not run for 1500 ms ...\n"
            "BT 3 1234\n"
            "saguaro batch: stall 6200 ms: turn save capture\n"
            "BDONE 3 966 stop 12345.0\n"
            "saguaro batch: stall 2100 ms: elastic idle tick\n"
            "INFO sess_event=parked\n"
        )
        stalls = SG.parse_stall_lines(log)
        self.assertEqual([s.ms for s in stalls], [6200.0, 2100.0])
        self.assertEqual([s.step for s in stalls], ["turn save capture", "elastic idle tick"])
        # line numbers point at the detector lines (1-based), not the ordinary ones
        self.assertEqual([s.line_no for s in stalls], [3, 5])

    def test_no_stall_lines(self):
        log = "BT 0 1\nBDONE 0 5 stop 100.0\nsaguaro batch: stall detector on: ...\n"
        self.assertEqual(SG.parse_stall_lines(log), [])

    def test_fractional_ms_parses(self):
        log = "saguaro batch: stall 1875.4 ms: admission prompt read\n"
        stalls = SG.parse_stall_lines(log)
        self.assertEqual(len(stalls), 1)
        self.assertAlmostEqual(stalls[0].ms, 1875.4)
        self.assertEqual(stalls[0].step, "admission prompt read")

    def test_step_is_verbatim(self):
        log = "saguaro batch: stall 3000 ms: copy a slot's state into a slot (slot 13)\n"
        stalls = SG.parse_stall_lines(log)
        self.assertEqual(stalls[0].step, "copy a slot's state into a slot (slot 13)")


class TestVerdict(unittest.TestCase):
    def mk(self, *pairs):
        return [SG.Stall(ms, step, i + 1) for i, (ms, step) in enumerate(pairs)]

    def test_no_stalls_passes(self):
        ok, why = SG.verdict(self.mk())
        self.assertTrue(ok)
        self.assertIn("never stalled", why)

    def test_under_gate_passes(self):
        ok, why = SG.verdict(self.mk((1500.0, "turn save tick"), (1900.0, "park tick")))
        self.assertTrue(ok)
        self.assertIn("1900", why)

    def test_over_gate_fails_and_names_the_worst(self):
        stalls = self.mk((1600.0, "turn save tick"), (6200.0, "turn save capture"), (2500.0, "park tick"))
        ok, why = SG.verdict(stalls, 2000.0)
        self.assertFalse(ok)
        self.assertIn("6200", why)
        self.assertIn("turn save capture", why)
        self.assertIn("2 all-slot gap", why)   # 6200 and 2500 are over 2000; 1600 is not

    def test_gate_bar_is_exclusive(self):
        # a gap exactly at the gate passes (the gate fails a gap OVER 2 s)
        ok, _ = SG.verdict(self.mk((2000.0, "park tick")), 2000.0)
        self.assertTrue(ok)
        ok, _ = SG.verdict(self.mk((2000.1, "park tick")), 2000.0)
        self.assertFalse(ok)

    def test_worst(self):
        stalls = self.mk((1500.0, "a"), (6200.0, "b"), (2500.0, "c"))
        self.assertEqual(SG.worst(stalls).ms, 6200.0)
        self.assertIsNone(SG.worst([]))


class TestReport(unittest.TestCase):
    def test_report_carries_lines_and_verdict(self):
        stalls = [SG.Stall(6200.0, "turn save capture", 3), SG.Stall(1600.0, "park tick", 9)]
        rep = SG.report(stalls, 2000.0)
        self.assertIn("FAIL", rep)
        self.assertIn("6200", rep)
        self.assertIn("turn save capture", rep)
        self.assertIn("park tick", rep)   # the under-gate line is still reported

    def test_report_no_stalls(self):
        rep = SG.report([], 2000.0)
        self.assertIn("PASS", rep)
        self.assertIn("said nothing", rep)


class TestRunVerdict(unittest.TestCase):
    """The card run's whole verdict (REVIEW-RESULT finding 2): the stall verdict weighed with the workload's own
    health - a run that did not run clean must not PASS on a detector that said nothing because no work ran."""

    def test_clean_run_passes(self):
        ok, why = SG.run_verdict([], 48, [], 2000.0)
        self.assertTrue(ok)
        self.assertIn("never stalled", why)

    def test_stall_over_gate_fails(self):
        ok, why = SG.run_verdict([], 48, [SG.Stall(6200.0, "turn save capture", 3)], 2000.0)
        self.assertFalse(ok)
        self.assertIn("6200", why)

    def test_under_gate_stalls_pass_when_the_workload_ran(self):
        ok, _ = SG.run_verdict([], 48, [SG.Stall(1600.0, "park tick", 3)], 2000.0)
        self.assertTrue(ok)

    def test_agent_errors_fail_a_run_that_would_otherwise_pass(self):
        ok, why = SG.run_verdict(["agent 3: HTTP 400 from the server: context too long"], 47, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("workload error", why)

    def test_no_completed_turn_fails(self):
        ok, why = SG.run_verdict([], 0, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("no turn completed", why)

    def test_restart_error_fails(self):
        ok, why = SG.run_verdict(["restart: the server died while loading"], 48, [], 2000.0)
        self.assertFalse(ok)
        self.assertIn("restart", why)

    def test_degenerate_run_is_void_not_a_pass(self):
        # the shape finding 2 names: every agent fails instantly, zero detector lines - the old verdict PASSed this
        ok, _ = SG.run_verdict([f"agent {i}: connection refused" for i in range(16)], 0, [], 2000.0)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)