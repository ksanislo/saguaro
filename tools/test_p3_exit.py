"""tools/test_p3_exit.py - PLAN-p3-exit-gate-kit: the P3 exit kit's pure parts on fakes.  No ssh, no card, no
server, no GPU: every check's script is asserted as text (and syntax-checked with `bash -n` where bash is
there, the test_release_gate.py pattern), the timing guard and the /metrics verdict are the pure decisions
between their inputs and faked facts, run_host is tested with a fake ssh_run that records every call, and the
results files land in a temp dir under scratch/ - nothing is written outside it.

What is pinned, per the plan's asks:
  * the per-host check list (the plan's P3 Exit: GM, G1, G3, G4, step_overhead, the grow-stall read; the Mac's
    MU-1 reconcile + arena-regrow scenarios), in run order, gs first;
  * the missing inputs are NOT-RUN with their pointer, never passed silently (g3 without --g3-baseline,
    arena-regrow without --mac-scenario - mu1-reconcile needs no script on the host any more: its quiet-point
    method is the tool's own, PLAN-p3-mu1-quiet-point);
  * the MU-1 quiet-point sampler (tools/mu1_quiet.py) on fake metrics/footprint feeds: a quiet point passes
    (the ledger within 256 MiB of the external footprint, the engine's same-instant gap agreeing with the
    external one within 64 MiB), a point under movement never reaches quiet and FAILs, a disagreeing or a
    missing engine gap FAILs, the movement window's samples are every one within the bar with at least one,
    and the bars and the timing are the manager's ruling's (256 / 64 / 8 s / 240 s / 5 s);
  * the card protocol: the CLAIM line is THIS run's tag (p3-exit-<host>), the trap removes exactly it; the Mac
    is never wrapped with a production stop; mangonel holds its agents and unloads through llama-swap; mortar
    stops the service only if it was active; Paul's box stops ONLY its production Qwen4 server process, with
    the GPU-1 recheck and the VRAM check on GPU 1 only;
  * the timing guard's refusals, one fake per rule: another run's CLAIM, clocks unlocked / unreadable on
    mangonel's 4x T4 (and NOT required on mortar's AMD or Paul's single card), GPU 1 not idle / unreadable on
    Paul's box; a met rule passes;
  * the /metrics verdict: saguaro_grow_stall_total 0 is the hard rule; the step host seconds are required to
    be reported and recorded; the two counters this tree does not emit yet are notes, not fails;
  * the host verdict: PASS only when EVERY check passed; a FAIL stops the run (the rest NOT-RUN); a REFUSED /
    NOT-RUN check without any FAIL is INCOMPLETE;
  * run_host's own logic with a fake ssh: the results file per host with the measured numbers, Paul's hold
    touched and removed around its model checks, the g3-metrics verdict applied to the body (a 200 curl is
    not a pass when the stall counter says otherwise);
  * the table and the CLI's refusals (unknown host, the production install as --beta).

    /opt/llm/saguaro/.venv/bin/python -m unittest tools.test_p3_exit -v   (stdlib only)
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import p3_exit as P  # noqa: E402
import release_gate as RG  # noqa: E402
import mu1_quiet as MQ  # noqa: E402  (the MU-1 quiet-point sampler the mu1-reconcile check is built on)

BETA = "/opt/llm/saguaro-beta"
HAS_BASH = shutil.which("bash") is not None


def knobs(**kw) -> argparse.Namespace:
    d = dict(beta=BETA, config=None, note="P3 exit (1.4.0)", g3_baseline=None, mac_scenario=None,
             metrics_url=None, prod_key="", port=8091, longctx_tokens=200000, longctx_timeout=3600,
             build_dir=None, out="scratch/p3-exit")
    d.update(kw)
    return argparse.Namespace(**d)


FULL = dict(g3_baseline="v1.3.10", mac_scenario="/tmp/p3-scenarios.sh")


# `llm-gpu-clocks status`'s real answer: per-card CSV, every card at the T4's 1590 MHz pin (tools/gate/run.py's
# clocks_state reads it since gate-run-preflight; a "locked" word alone is unknown)
LOCKED_CSV = "0, 1590 MHz, 42.51 W, 44.50\n1, 1590 MHz, 40.10 W, 43.80\n2, 1590 MHz, 41.02 W, 44.10\n3, 1590 MHz, 39.77 W, 43.50\n"

class CheckTable(unittest.TestCase):
    def test_every_host_gets_the_p3_exit_checks(self):
        want = ["gs", "gm", "g1", "g3", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"]
        for host in P.HOSTS:
            names = [c["name"] for c in P.checks_for(host, knobs(**FULL))]
            self.assertEqual(names, want + (["mu1-reconcile", "arena-regrow"] if host == "mac" else []),
                             host)

    def test_gs_is_first_and_g3_is_the_only_linux_timing_check(self):
        checks = P.checks_for("mangonel", knobs(**FULL))
        self.assertEqual(checks[0]["name"], "gs")
        timed = [c["name"] for c in checks if c["timing"]]
        self.assertEqual(timed, ["g3"])
        mac_timed = [c["name"] for c in P.checks_for("mac", knobs(**FULL)) if c["timing"]]
        self.assertEqual(mac_timed, ["g3", "arena-regrow"])

    def test_g3_without_a_baseline_is_not_run_with_its_pointer(self):
        g3 = [c for c in P.checks_for("mangonel", knobs()) if c["name"] == "g3"][0]
        self.assertIsNone(g3["script"])
        self.assertIn("--g3-baseline", g3["notrun"])
        self.assertIn("v1.3.10", g3["notrun"])

    def test_g3_with_a_baseline_runs_the_gate_with_it(self):
        g3 = [c for c in P.checks_for("mangonel", knobs(**FULL)) if c["name"] == "g3"][0]
        self.assertIn("--gate G3", g3["script"])
        self.assertIn("--g3-baseline v1.3.10", g3["script"])
        self.assertIn("--claim-tag p3-exit-mangonel", g3["script"])

    def test_mu1_reconcile_is_the_tools_own_and_needs_no_script_on_the_host(self):
        # PLAN-p3-mu1-quiet-point: the quiet-point method is the tool's own now - mu1-reconcile runs with no
        # --mac-scenario (the generated scenario needs nothing on the host but the install itself)
        c = [x for x in P.checks_for("mac", knobs()) if x["name"] == "mu1-reconcile"][0]
        self.assertIsNone(c["notrun"])
        s = c["script"]
        self.assertIn("tools/mu1_quiet.py", s)          # the sampler the scenario is built on
        self.assertIn("CLAIM p3-exit-mac:", s)          # the claim line rides (the gate's claim check)
        for name in ("at-load", "after-100K", "after-give-way", "after-drop"):
            self.assertIn("point " + name, s)           # the four quiet points
        self.assertIn("--tol-mib 256", s)               # the bars, as before
        self.assertIn("--agree-mib 64", s)
        self.assertIn("--quiet-s 8", s)
        self.assertIn("--maxwait 240", s)
        self.assertIn("sleep 5", s)                     # the engine gap watched every 5 s during movement
        self.assertNotIn("p3-scenarios.sh", s)          # ... and no script on the host is run for it

    def test_arena_regrow_without_a_script_is_not_run_with_its_pointer(self):
        c = [x for x in P.checks_for("mac", knobs()) if x["name"] == "arena-regrow"][0]
        self.assertIsNone(c["script"])
        self.assertIn("--mac-scenario", c["notrun"])
        self.assertIn("arena-regrow", c["notrun"])

    def test_arena_regrow_with_a_script_runs_it_with_its_name(self):
        for name, _t in P.MAC_SCENARIOS:
            c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == name][0]
            self.assertIn("bash /tmp/p3-scenarios.sh " + name, c["script"])
        # mu1-reconcile runs the tool's own scenario even when --mac-scenario is named (the method is the tool's)
        c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == "mu1-reconcile"][0]
        self.assertNotIn("p3-scenarios.sh", c["script"])

    def test_every_script_is_valid_bash(self):
        if not HAS_BASH:
            self.skipTest("no bash on this box")
        for host in P.HOSTS:
            for a in (knobs(), knobs(**FULL), knobs(config="saguaro-q.json", build_dir="build-hip",
                                                    metrics_url="http://127.0.0.1:8080/metrics")):
                for c in P.checks_for(host, a):
                    if c.get("notrun"):
                        continue
                    p = subprocess.run(["bash", "-n"], input=RG._mask_key(c["script"], a), text=True,
                                       capture_output=True)
                    self.assertEqual(p.returncode, 0, f"{host}/{c['name']}: {p.stderr[:300]}")


class CardProtocol(unittest.TestCase):
    def test_the_claim_is_this_runs_tag_and_the_trap_removes_exactly_it(self):
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g1"][0]
            s = c["script"]
            self.assertIn(f'GATE_CLAIM="CLAIM p3-exit-{host}:', s)
            self.assertIn(f"echo \"$GATE_CLAIM\" >> {RG.STATUS_FILE}", s)
            self.assertIn('grep -vxF "$GATE_CLAIM"', s)          # the trap's removal: the exact line
            self.assertIn("trap gate_restore EXIT", s)

    def test_g1_runs_the_gate_with_the_hosts_own_name(self):
        # the batch's card rule is host-aware (GPU 1 only on Paul, the config's gpu elsewhere): the host name
        # that reaches tools/gate/run.py is what picks it
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g1"][0]
            self.assertIn(f"tools/gate/run.py --gate G1 --host {host} ", c["script"])

    def test_mac_is_never_wrapped_with_a_production_stop(self):
        for name in ("gm", "g1", "g3", "g4", "g4-saves", "g4-smoke"):
            c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == name][0]
            s = c["script"]
            self.assertNotIn("systemctl", s)
            self.assertNotIn("llama-swap", s)
            self.assertNotIn("p40_stop", s)
            self.assertNotIn("gate_vram_held", s)
            self.assertIn("CLAIM p3-exit-mac:", s)   # the claim line rides anyway (the gate's claim check)

    def test_mangonel_holds_its_agents_and_unloads_through_llama_swap(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("touch /tmp/mangonel.hold", s)
        self.assertIn("rm -f /tmp/mangonel.hold", s)          # the trap restores
        self.assertIn(RG.MANGONEL_UNLOAD, s)                  # llama-swap's unload, llama-swap stays up
        self.assertNotIn("systemctl", s)

    def test_mortar_stops_the_service_only_if_it_was_active(self):
        c = [x for x in P.checks_for("mortar", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("systemctl is-active --quiet saguaro", s)
        self.assertIn('GATE_WAS_ACTIVE=1', s)
        self.assertIn("if [ \"$GATE_WAS_ACTIVE\" = 1 ]", s)   # the trap starts it only if it was active

    def test_paul_stops_only_his_production_server_with_gpu1_rules(self):
        c = [x for x in P.checks_for("paul", knobs(**FULL)) if x["name"] == "g3"][0]
        s = c["script"]
        self.assertIn("p40_stop", s)                          # ONLY the production Qwen4 server process
        self.assertIn(RG.P40_CFG, s)
        self.assertNotIn(RG.MANGONEL_UNLOAD, s)               # never llama-swap's unload API
        self.assertIn("p40_gpu1_used", s)                     # the GPU-1 recheck right before the step
        self.assertIn("-i 1", s)                              # the VRAM check on GPU 1 only

    def test_gs_carries_the_claim_but_stops_nothing(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "gs"][0]
        s = c["script"]
        self.assertIn("CLAIM p3-exit-mangonel:", s)
        self.assertNotIn(RG.MANGONEL_UNLOAD, s)
        self.assertNotIn("systemctl", s)

    def test_step_overhead_is_the_ctest_seat_and_never_wrapped(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "step-overhead"][0]
        s = c["script"]
        self.assertIn("ctest --test-dir build -R '^step_overhead$'", s)
        self.assertNotIn("CLAIM", s)
        self.assertIn("--build-dir", s)                       # a build without it names the fix
        c2 = [x for x in P.checks_for("mortar", knobs(build_dir="build-hip"))
              if x["name"] == "step-overhead"][0]
        self.assertIn("ctest --test-dir build-hip", c2["script"])


class TimingGuard(unittest.TestCase):
    def facts(self, **kw):
        d = {"status": "", "clocks": (0, LOCKED_CSV), "gpu1_used_mib": 0}
        d.update(kw)
        return d

    def test_another_runs_claim_refuses_everywhere(self):
        for host in P.HOSTS:
            refusals = P.timing_guard(host, self.facts(
                status="CLAIM release-gate: v1.4.0-rc1 2026-12-17\n",
                clocks=(0, LOCKED_CSV), gpu1_used_mib=0))
            self.assertTrue(any("another run" in r for r in refusals), host)

    def test_this_runs_claim_and_an_empty_log_pass(self):
        for status in ("", f"CLAIM p3-exit-mangonel: P3 exit 2026-12-18\n"):
            self.assertEqual(P.timing_guard("mangonel", self.facts(status=status)), [])

    def test_mangonel_clocks_unlocked_or_unreadable_refuse(self):
        r = P.timing_guard("mangonel", self.facts(clocks=(0, "clocks: unlocked")))
        self.assertTrue(any("unlocked" in x and "PERF-6" in x for x in r), r)
        for clocks in ((None, ""), (127, "llm-gpu-clocks: command not found"), (0, "garbage")):
            r = P.timing_guard("mangonel", self.facts(clocks=clocks))
            self.assertTrue(any("unreadable" in x for x in r), (clocks, r))

    def test_mangonel_locked_clocks_pass(self):
        self.assertEqual(P.timing_guard("mangonel", self.facts(clocks=(0, LOCKED_CSV))), [])

    def test_the_clock_clause_does_not_apply_on_mortar_or_pauls_single_card(self):
        # mortar is AMD (measured unlocked, noted per row - PERF-6's own exception); Paul's box is single-card
        self.assertEqual(P.timing_guard("mortar", self.facts(clocks=None)), [])
        self.assertEqual(P.timing_guard("paul", self.facts(clocks=None, gpu1_used_mib=0)), [])
        self.assertEqual(P.timing_guard("mac", self.facts(clocks=None)), [])

    def test_pauls_gpu1_must_be_idle_and_readable(self):
        r = P.timing_guard("paul", self.facts(gpu1_used_mib=20000))
        self.assertTrue(any("idle only" in x and "GPU 1" in x for x in r), r)
        r = P.timing_guard("paul", self.facts(gpu1_used_mib=None))
        self.assertTrue(any("cannot be read" in x for x in r), r)
        self.assertEqual(P.timing_guard("paul", self.facts(gpu1_used_mib=P.PAUL_GPU1_MIB)), [])

    def test_collect_facts_reads_only_what_the_rules_need(self):
        calls = []

        def ssh(host, script):
            calls.append(script)
            # the fact reads are the collect_facts commands exactly (a wrapped check script also carries
            # nvidia-smi / the card log - the vram block and the claim trap - so the match is the prefix)
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, "CLAIM x: y\n"
            if script.startswith("sudo -n llm-gpu-clocks status"):
                return 0, LOCKED_CSV
            if script.startswith("nvidia-smi --query-gpu=memory.used"):
                return 0, "1234\n"
            return 1, ""

        facts = P.collect_facts("mangonel", ssh, knobs())
        self.assertEqual(facts["status"], "CLAIM x: y\n")
        self.assertEqual(facts["clocks"], (0, LOCKED_CSV))
        self.assertFalse(any("nvidia-smi" in c for c in calls))     # the GPU read is Paul's box's only
        calls.clear()
        facts = P.collect_facts("paul", ssh, knobs())
        self.assertEqual(facts["gpu1_used_mib"], 1234)
        self.assertFalse(any("llm-gpu-clocks" in c for c in calls))  # single card: the clause does not apply
        calls.clear()
        facts = P.collect_facts("mortar", ssh, knobs())
        self.assertFalse(any("llm-gpu-clocks" in c or "nvidia-smi" in c for c in calls))


class MetricsVerdict(unittest.TestCase):
    def body(self, **engine):
        base = {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.00002,
                "saguaro_step_host_seconds_prefill": 0.004}
        base.update(engine)
        return {"engine": base, "live": {}}

    def test_the_clean_body_passes_and_records_the_numbers(self):
        ok, detail, measured = P.metrics_verdict(self.body())
        self.assertTrue(ok)
        self.assertIn("saguaro_grow_stall_total 0", detail)
        self.assertEqual(measured["saguaro_step_host_seconds_decode"], 0.00002)

    def test_a_counted_stall_fails(self):
        ok, detail, _ = P.metrics_verdict(self.body(saguaro_grow_stall_total=3))
        self.assertFalse(ok)
        self.assertIn("saguaro_grow_stall_total is 3", detail)
        self.assertIn("requires 0 in G3", detail)

    def test_a_missing_required_key_fails(self):
        body = self.body()
        del body["engine"]["saguaro_grow_stall_total"]
        ok, detail, _ = P.metrics_verdict(body)
        self.assertFalse(ok)
        self.assertIn("did not report saguaro_grow_stall_total", detail)

    def test_the_counters_this_tree_does_not_emit_yet_are_notes_not_fails(self):
        ok, detail, measured = P.metrics_verdict(self.body())
        self.assertTrue(ok)
        self.assertIn("not reported by this build", detail)
        self.assertNotIn("saguaro_quiet_wait_seconds", measured)
        ok, detail, measured = P.metrics_verdict(
            self.body(saguaro_quiet_wait_seconds=1.5, saguaro_return_after_give_total=0))
        self.assertTrue(ok)
        self.assertNotIn("not reported", detail)
        self.assertEqual(measured["saguaro_return_after_give_total"], 0)

    def test_a_body_that_is_not_a_metrics_answer_fails(self):
        for body in (None, "not json", [], {"live": {}}):
            ok, detail, _ = P.metrics_verdict(body)
            self.assertFalse(ok, body)


class Mu1Quiet(unittest.TestCase):
    """The MU-1 quiet-point sampler (tools/mu1_quiet.py) on fake metrics/footprint feeds: quiet, moving,
    disagreeing engine gap.  No server, no card, no ssh - the kit's own rule - every feed a value the test
    scripts, the clock the test advances."""

    @staticmethod
    def log_text(pairs):
        """-> the engine log's text from (clock time, line) pairs: the movement regex reads the line's head
        timestamp (the engine log's own shape, p3lib's quiet parses it the same way)."""
        return "".join(datetime.datetime.fromtimestamp(t).strftime(MQ.TS_FMT) + " " + ln + "\n"
                       for t, ln in pairs)

    class Clock:
        def __init__(self, t):
            self.t = t

        def now(self):
            return self.t

        def sleep(self, s):
            self.t += s

    def feeds(self, log, footprint=20585.0, ledger=(20566.0, {"experts@unified": 13351.4}), gap=19.7):
        return dict(read_log=lambda: log, read_footprint=lambda: footprint, read_ledger=lambda: ledger,
                    read_gap=lambda: gap)

    def take(self, clock, log, **kw):
        return MQ.take_point("at-load", sleep=clock.sleep, now=clock.now, **self.feeds(log, **kw))

    LM = datetime.datetime(2026, 12, 20, 4, 0, 5).timestamp()   # (the last movement line's instant)

    def test_a_quiet_point_passes_with_the_engine_gap_agreeing(self):
        # 30 s past the last movement, the footprint steady: the point is read, the ledger is within the bar
        # of the external footprint and the engine's gap agrees with the external diff
        log = self.log_text([(self.LM, "mem.unified_coalesce{asks=9,needs=1,want=1500000000}")])
        s = self.take(self.Clock(self.LM + 30), log)
        self.assertTrue(s["ok"], s["detail"])
        self.assertTrue(s["quiet"]["quiet"])
        self.assertAlmostEqual(s["diff_mib"], -19.0, delta=0.2)
        self.assertAlmostEqual(s["agree_mib"], 0.0, delta=1.0)

    def test_a_point_under_movement_never_reaches_quiet_and_fails(self):
        # the movement never stops (a line posted at the clock's every step): the bounded wait ends with no
        # quiet moment and the point FAILs - a point read under movement is void
        clock = self.Clock(self.LM)

        def moving_log():
            return self.log_text([(clock.t, "mem.unified_regrow_done regrown=4504289280")])

        s = MQ.take_point("moving", read_log=moving_log, read_footprint=lambda: 20585.0,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now, quiet_s=8, maxwait_s=60)
        self.assertFalse(s["ok"])
        self.assertIn("quiet moment", s["detail"])
        self.assertFalse(s["quiet"]["quiet"])

    def test_a_warn_storm_of_posted_asks_still_reaches_the_quiet_point(self):
        # the MAC NOTE (PLAN-p3-mu1-quiet-point): macOS can sit in warn for 10 min posting asks every 2 s that
        # the drain declines - a posted ask (mem.pressure_mac_give) is not movement, so the storm never voids
        # the point: the wait stays bounded and the point passes on the steady footprint (counting posted asks
        # would burn the bound and FAIL every point - a timing failure the method exists to eliminate)
        clock = self.Clock(self.LM)

        def storm_log():
            # the monitor posts an ask at every read (the same-level window is 2 s): the storm never stops
            return self.log_text([(clock.t, "mem.pressure_mac_give{level=warn,bytes=1500000000,"
                                             "pool_used=14000000000,given_total=1500000000}")])

        s = MQ.take_point("at-load", read_log=storm_log, read_footprint=lambda: 20585.0,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now, quiet_s=8, maxwait_s=60)
        self.assertTrue(s["ok"], s["detail"])
        self.assertTrue(s["quiet"]["quiet"])

    def test_a_disagreeing_engine_gap_fails_the_point(self):
        # the engine's gap stands far from the external diff: the in-engine figure is not verified -> FAIL
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, gap=-500.0)
        self.assertFalse(s["ok"])
        self.assertIn("disagrees", s["detail"])

    def test_a_missing_engine_gap_fails_the_point(self):
        # a build that reports no saguaro_reconcile_footprint_gap_bytes cannot record the agreement -> FAIL
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, gap=None)
        self.assertFalse(s["ok"])
        self.assertIn("saguaro_reconcile_footprint_gap_bytes", s["detail"])

    def test_a_point_past_the_bar_fails(self):
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        s = self.take(self.Clock(self.LM + 30), log, ledger=(24000.0, {}), gap=19.7)
        self.assertFalse(s["ok"])
        self.assertIn("past the 256 MiB bound", s["detail"])

    def test_an_unreadable_footprint_fails_the_point(self):
        # quiet is reached (the footprint reads steady over the window) but the point's own read then fails:
        # the point FAILs on the unreadable external footprint
        log = self.log_text([(self.LM, "gave way: 7.20 GB")])
        clock = self.Clock(self.LM + 30)
        reads = {"n": 0}

        def fp():
            reads["n"] += 1
            return 20585.0 if reads["n"] <= 2 else None     # steady over the window, then the read fails

        s = MQ.take_point("at-load", read_log=lambda: log, read_footprint=fp,
                          read_ledger=lambda: (20566.0, {}), read_gap=lambda: 19.7,
                          sleep=clock.sleep, now=clock.now)
        self.assertFalse(s["ok"])
        self.assertIn("external footprint could not be read", s["detail"])

    def test_the_moving_verdict_every_sample_within_the_bar_and_at_least_one(self):
        ok, detail = MQ.moving_verdict([-67.7, 53.4, -20.0], 256)
        self.assertTrue(ok)
        self.assertIn("worst -67.7 MiB", detail)
        ok, detail = MQ.moving_verdict([-67.7, 300.0], 256)     # one sample past the bar -> FAIL
        self.assertFalse(ok)
        self.assertIn("1 of 2", detail)
        ok, _ = MQ.moving_verdict([], 256)                       # no samples -> the movement was not driven
        self.assertFalse(ok)

    def test_the_bars_and_the_timing_are_the_rulings(self):
        self.assertEqual(MQ.MU1_TOL_MIB, 256)        # the ledger vs footprint bar at the points and during movement
        self.assertEqual(MQ.MU1_AGREE_MIB, 64)       # the engine's gap agrees with the external one within this
        self.assertEqual(MQ.MU1_QUIET_S, 8)          # quiet: two whole report cycles after the last movement
        self.assertEqual(MQ.MU1_MAXWAIT_S, 240)      # the bounded wait
        self.assertEqual(MQ.MU1_MOVE_EVERY_S, 5)     # the engine gap sampled every 5 s during movement
        self.assertEqual(MQ.MU1_STEADY_MIB, 64)      # the footprint steady within this over the window
        self.assertEqual(MQ.MU1_SETTLE_S, 3)         # ... over 3 s, then one more report

    def test_the_movement_regex_is_the_scenarios_own(self):
        # the Mac report's own movement lines match; an ordinary INFO line does not
        for ln in ("mem.unified_give{want=1500000000,freed=1500000000}",
                   "mem.unified_coalesce{asks=9,needs=1,want=1500000000}",
                   "gave back 1520 slots (1.50 GB with the tables)",
                   "the expert arena grew back 2.89 GB (1520 slots)",
                   "the expert arena refills its 1520 revived slots",
                   "gave way: 7.20 GB",
                   "K/V grew to 163840 cells",
                   "mem.unified_regrow_done regrown=4504289280",
                   "mem.unified_kv_yield{freed=1325564960}",
                   "hold a prompt's buffers"):
            self.assertTrue(MQ.MOVE_RE.search(ln), ln)
        for ln in ("INFO saguaro_step_host_seconds_decode=0.0001",
                   "the ledger books 12.0 GB before the arena",
                   "some ordinary line",
                   # the MAC NOTE (PLAN-p3-mu1-quiet-point): the quiet detector counts only gives that RAN,
                   # not asks posted - the drain's ran give is mem.unified_give (above); the monitor's
                   # posted-ask line is NOT movement (a warn storm posts it every 2 s while the drain declines)
                   "mem.pressure_mac_give{level=warn,bytes=1500000000,pool_used=14000000000,"
                   "given_total=1500000000}"):
            self.assertFalse(MQ.MOVE_RE.search(ln), ln)

    def test_parse_gap_walks_the_metrics_body(self):
        body = {"engine": {"saguaro_reconcile_footprint_gap_bytes": 20631347,
                           "saguaro_reconcile_gap_bytes{dev=0}": 123}}
        self.assertEqual(MQ.parse_gap(body), 19.7)
        self.assertIsNone(MQ.parse_gap({"engine": {}}))     # no gap: None (the point FAILs on it)
        self.assertIsNone(MQ.parse_gap(None))

    def test_parse_ledger_takes_the_mem_section_then_the_gpu_map_fallback(self):
        body = {"mem": {"unified": {"experts": 14000000000, "kv": 6000000000}}}
        total, rows = MQ.parse_ledger(body)
        # (the total is the sum of the rows as p3lib's ledger prints it: each row rounded to a MiB first)
        self.assertAlmostEqual(total, round(14000000000 / 2**20, 1) + round(6000000000 / 2**20, 1), places=1)
        self.assertEqual(rows["experts@unified"], round(14000000000 / 2**20, 1))
        # the older ride: the gpu_map's engine parts with vision_own
        body = {"gpu_map": [{"dev": 0, "parts": {"weights": 10000000000, "kv": 4000000000}, "vision_own": 500000000}]}
        total, rows = MQ.parse_ledger(body)
        self.assertAlmostEqual(total, round(14500000000 / 2**20, 1))
        self.assertEqual(rows["vision_own@0"], 500000000)
        self.assertEqual(MQ.parse_ledger({}), (None, {}))

    def test_parse_step_facts_reads_the_p3_metrics(self):
        body = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.0001,
                           "saguaro_step_host_seconds_prefill": 0.02, "model": "x"}}
        facts = MQ.parse_step_facts(body)
        self.assertEqual(facts[".engine.saguaro_grow_stall_total"], 0)
        self.assertEqual(facts[".engine.saguaro_step_host_seconds_decode"], 0.0001)
        self.assertNotIn(".engine.model", facts)

    def test_arena_now_reads_the_latest_arena_line(self):
        log = self.log_text([(self.LM, "the expert arena 14.40 GB is now"),
                             (self.LM + 1, "expert arena 12.90 GB")])
        self.assertEqual(MQ.arena_now(log), 12.9)
        self.assertIsNone(MQ.arena_now("no arena line here"))


class VerdictsAndRecord(unittest.TestCase):
    def test_the_host_verdict(self):
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}] * 3), "PASS")
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}, {"verdict": "FAIL"}]), "FAIL")
        self.assertEqual(P.host_verdict([{"verdict": "PASS"}, {"verdict": "NOT-RUN"}]), "INCOMPLETE")
        self.assertEqual(P.host_verdict([{"verdict": "REFUSED"}]), "INCOMPLETE")
        self.assertEqual(P.host_verdict([]), "INCOMPLETE")

    def test_parse_measured(self):
        doc = {"gate": "G3", "verdict": "PASS"}
        out = P.parse_measured(f"x\n{P.MEASURED_MARK}\n" + json.dumps(doc))
        self.assertEqual(out, doc)
        out = P.parse_measured(f"{P.MEASURED_MARK}\n" + json.dumps(doc) + "\nssh stderr noise")
        self.assertEqual(out, doc)                      # trailing noise does not spoil it
        self.assertIsNone(P.parse_measured("no marker here"))
        out = P.parse_measured(f"{P.MEASURED_MARK}\nnot json at all")
        self.assertIn("raw", out)


class RunHost(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(ROOT / "scratch"))
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def ssh_factory(self, stall=0, fail_at=None):
        calls = []

        def ssh(host, script):
            calls.append((host, script))
            # the fact reads are the collect_facts commands exactly (a wrapped check script also carries
            # nvidia-smi / the card log - the vram block and the claim trap - so the match is the prefix)
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, ""
            if script.startswith("sudo -n llm-gpu-clocks status"):
                return 0, LOCKED_CSV
            if script.startswith("nvidia-smi --query-gpu=memory.used"):
                return 0, "0\n"
            if "paul.hold" in script:
                return 0, ""
            if fail_at and fail_at in script:
                return 1, "boom\nthe check failed"
            if "--gate G3" in script:
                return 0, "compare lines\n" + P.MEASURED_MARK + "\n" + json.dumps({"gate": "G3", "rule": "r"})
            if "curl" in script:
                body = {"engine": {"saguaro_grow_stall_total": stall,
                                   "saguaro_step_host_seconds_decode": 0.001,
                                   "saguaro_step_host_seconds_prefill": 0.02}}
                return 0, json.dumps(body) + "\n" + P.MEASURED_MARK + "\n" + json.dumps(body)
            return 0, "the check passed"

        return ssh, calls

    def test_a_clean_run_passes_every_check_and_writes_the_results_file(self):
        ssh, _ = self.ssh_factory()
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 0)
        self.assertEqual(doc["verdict"], "PASS")
        self.assertTrue(all(r["verdict"] == "PASS" for r in doc["checks"]))
        path = self.out / "p3-exit-mangonel.json"
        self.assertTrue(path.is_file())
        recorded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(recorded["verdict"], "PASS")
        g3 = [r for r in recorded["checks"] if r["name"] == "g3"][0]
        self.assertEqual(g3["measured"]["gate"], "G3")     # the gate's own result JSON rides along
        met = [r for r in recorded["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)

    def test_a_fail_stops_the_run_and_the_rest_are_not_run(self):
        ssh, _ = self.ssh_factory(fail_at="--gate G1")
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 1)
        self.assertEqual(doc["verdict"], "FAIL")
        by = {r["name"]: r["verdict"] for r in doc["checks"]}
        self.assertEqual(by["g1"], "FAIL")
        self.assertEqual(by["g3"], "NOT-RUN")
        self.assertEqual(by["step-overhead"], "NOT-RUN")

    def test_a_refused_timing_check_does_not_start_and_the_run_continues(self):
        ssh, calls = self.ssh_factory()

        def busy_ssh(host, script):
            if "llm-gpu-clocks" in script:
                return 0, "clocks: unlocked"
            return ssh(host, script)

        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=busy_ssh)
        by = {r["name"]: r["verdict"] for r in doc["checks"]}
        self.assertEqual(by["g3"], "REFUSED")
        self.assertNotEqual(rc, 0)
        self.assertEqual(doc["verdict"], "INCOMPLETE")     # refused without a fail: not proven, not failed
        self.assertEqual(by["g4"], "PASS")                 # the non-card checks still ran
        self.assertFalse(any("--gate G3" in s for _h, s in calls))   # the timing check never started

    def test_pauls_hold_rides_around_its_model_checks(self):
        ssh, calls = self.ssh_factory()
        P.run_host("paul", knobs(**FULL), self.out, ssh=ssh)
        holds = [s for h, s in calls if h == "mangonel" and "paul.hold" in s]
        self.assertTrue(any("touch /tmp/paul.hold" in s for s in holds))
        self.assertTrue(any("rm -f /tmp/paul.hold" in s for s in holds))
        # the checks that load nothing (gs, g3-metrics, step-overhead) carry no hold: 6 model checks x touch+rm
        self.assertEqual(len(holds), 12)

    def test_the_g3_metrics_verdict_is_applied_to_the_body_not_the_exit_code(self):
        ssh, _ = self.ssh_factory(stall=7)
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("saguaro_grow_stall_total is 7", met["detail"])
        self.assertEqual(doc["verdict"], "FAIL")

    def test_mac_mu1_reconcile_is_the_tools_own_and_its_samples_ride_along(self):
        # (mu1-reconcile needs no --mac-scenario: the generated scenario is the check; its samples - the points
        # and the movement windows - ride after the marker into the results file, and its exit code the verdict)
        def ssh(host, script):
            if script.startswith("cat " + RG.STATUS_FILE):
                return 0, ""
            if "tools/mu1_quiet.py" in script:      # (the mu1-reconcile scenario: the tool's own)
                return 0, ('POINT at-load: ledger 20566 MiB, phys_footprint 20585 MiB, diff -19 MiB '
                           '(bound 256) -> PASS\n'
                           'SAMPLE {"kind": "point", "name": "at-load", "ok": true, "diff_mib": -19.0}\n'
                           + P.MEASURED_MARK + "\n"
                           + json.dumps({"points": [{"kind": "point", "name": "at-load", "ok": True,
                                                     "diff_mib": -19.0}], "moving": []})
                           + "\nmu1-reconcile PASS\n")
            if "p3-scenarios.sh" in script:         # (arena-regrow: the manager's script on the Mac)
                return 0, "arena-regrow PASS\n"
            if "curl" in script:
                body = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.001,
                                   "saguaro_step_host_seconds_prefill": 0.02}}
                return 0, json.dumps(body) + "\n" + P.MEASURED_MARK + "\n" + json.dumps(body)
            return 0, "the check passed"

        rc, doc = P.run_host("mac", knobs(**FULL), self.out, ssh=ssh)
        self.assertEqual(rc, 0)
        by = {r["name"]: r for r in doc["checks"]}
        self.assertEqual(by["mu1-reconcile"]["verdict"], "PASS")
        self.assertEqual(by["mu1-reconcile"]["measured"]["points"][0]["name"], "at-load")
        self.assertEqual(by["arena-regrow"]["verdict"], "PASS")


class TableAndCli(unittest.TestCase):
    def test_the_table_over_recorded_results(self):
        docs = [{"ts": "t", "host": "mangonel", "beta": BETA, "config": None,
                 "checks": [{"name": "gs", "verdict": "PASS", "detail": "ok"},
                            {"name": "g3", "verdict": "REFUSED", "detail": "clocks: unlocked"}],
                 "verdict": "INCOMPLETE"}]
        text = P.table_text(docs)
        self.assertIn("mangonel", text)
        self.assertIn("INCOMPLETE", text)
        self.assertIn("REFUSED", text)
        self.assertIn("no P3 exit results recorded yet", P.table_text([]))

    def test_the_cli_refuses_an_unknown_host_and_the_production_install(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["win"])
        self.assertEqual(rc, 2)
        self.assertIn("unknown host", buf.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["mangonel", "--beta", RG.PRODUCTION])
        self.assertEqual(rc, 2)
        self.assertIn("production install", buf.getvalue())

    def test_dry_run_prints_every_check_and_runs_nothing(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = P.main(["mortar", "--dry-run", "--beta", BETA])
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        for name in ("gs", "gm", "g1", "g3", "g3-metrics", "g4", "g4-saves", "g4-smoke", "step-overhead"):
            self.assertIn(f"--- {name} ---", text)
        self.assertIn("NOT-RUN: no --g3-baseline", text)   # the missing input is printed, not hidden


if __name__ == "__main__":
    unittest.main(verbosity=2)