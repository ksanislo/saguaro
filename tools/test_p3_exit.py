"""tools/test_p3_exit.py - PLAN-p3-exit-gate-kit: the P3 exit kit's pure parts on fakes.  No ssh, no card, no
server, no GPU: every check's script is asserted as text (and syntax-checked with `bash -n` where bash is
there, the test_release_gate.py pattern), the timing guard and the /metrics verdict are the pure decisions
between their inputs and faked facts, run_host is tested with a fake ssh_run that records every call, and the
results files land in a temp dir under scratch/ - nothing is written outside it.

What is pinned, per the plan's asks:
  * the per-host check list (the plan's P3 Exit: GM, G1, G3, G4, step_overhead, the grow-stall read; the Mac's
    MU-1 reconcile + arena-regrow scenarios), in run order, gs first;
  * the missing inputs are NOT-RUN with their pointer, never passed silently (g3 without --g3-baseline, the
    Mac scenarios without --mac-scenario);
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
  * the step-overhead build-dir pick on a fake tree (the plan's ask - "test both picks with a fake tree"):
    the install's own engine build per the config's backend (CUDA build/qfn, HIP build-hip/qfn, Metal
    build-metal), --build-dir overriding, a missing build or a build without the target failing and naming
    --build-dir;
  * the g3-metrics check against a fake metrics endpoint (the plan's ask - "test with a fake metrics
    endpoint"): it reads the BETA's server on the kit's own port - used when it answers, started by the
    check when it does not and stopped again when the check started it - never the config's port (8080,
    production's on the card boxes); --metrics-url still points elsewhere;
  * the table and the CLI's refusals (unknown host, the production install as --beta).

    /opt/llm/saguaro/.venv/bin/python -m unittest tools.test_p3_exit -v   (stdlib only)
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import p3_exit as P  # noqa: E402
import release_gate as RG  # noqa: E402

BETA = "/opt/llm/saguaro-beta"
HAS_BASH = shutil.which("bash") is not None


def knobs(**kw) -> argparse.Namespace:
    d = dict(beta=BETA, config=None, note="P3 exit (1.4.0)", g3_baseline=None, mac_scenario=None,
             metrics_url=None, prod_key="", port=8091, longctx_tokens=200000, longctx_timeout=3600,
             build_dir=None, start_timeout=600, out="scratch/p3-exit")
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

    def test_mac_scenarios_without_a_script_are_not_run_with_their_pointers(self):
        for name, why in (("mu1-reconcile", "phys_footprint"), ("arena-regrow", "arena-regrow")):
            c = [x for x in P.checks_for("mac", knobs()) if x["name"] == name][0]
            self.assertIsNone(c["script"])
            self.assertIn("--mac-scenario", c["notrun"])
            self.assertIn(why, c["notrun"])

    def test_mac_scenarios_with_a_script_run_it_with_their_name(self):
        for name, _t in P.MAC_SCENARIOS:
            c = [x for x in P.checks_for("mac", knobs(**FULL)) if x["name"] == name][0]
            self.assertIn("bash /tmp/p3-scenarios.sh " + name, c["script"])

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

    def test_g3_metrics_reads_the_betas_own_server_and_carries_the_model_protocol(self):
        # 12-19/20: the check read the config's port (8080 - production's on the card boxes) and measured the
        # production install; it reads the beta server on the kit's own port (--port), starting it when it is
        # not up - a model load, so the model steps' protocol rides - unless --metrics-url names a server
        # elsewhere (then nothing is loaded: no wrap, as before)
        for host in ("mangonel", "mortar", "paul", "mac"):
            c = [x for x in P.checks_for(host, knobs(**FULL)) if x["name"] == "g3-metrics"][0]
            self.assertEqual(c["wrap"], "full", host)
            s = c["script"]
            self.assertIn("PORT=8091", s)                            # the kit's own port, never production's
            self.assertIn('URL="http://127.0.0.1:$PORT/metrics"', s)
            self.assertIn("serve/server.py", s)                      # the beta server the check starts
            self.assertIn("kill -- -", s)                            # ... and stops only what it started
            self.assertIn(f"CLAIM p3-exit-{host}:", s)
            if host != "paul":
                # the config's port is never read for the URL (Paul's wrap reads the PRODUCTION config's port
                # for the in-flight wait - production's, by design)
                self.assertNotIn('get("port"', s)
        c = [x for x in P.checks_for("mangonel", knobs(**FULL, metrics_url="http://127.0.0.1:9999/metrics"))
             if x["name"] == "g3-metrics"][0]
        self.assertEqual(c["wrap"], "none")
        s = c["script"]
        self.assertNotIn("CLAIM", s)
        self.assertNotIn("serve/server.py", s)
        self.assertIn("URL=http://127.0.0.1:9999/metrics", s)

    def test_step_overhead_is_the_ctest_seat_and_never_wrapped(self):
        c = [x for x in P.checks_for("mangonel", knobs(**FULL)) if x["name"] == "step-overhead"][0]
        s = c["script"]
        self.assertNotIn("CLAIM", s)
        self.assertIn("--build-dir", s)                       # a build without it names the fix
        # the default picks the install's OWN engine build (the config's backend), not build/ - 12-19/20:
        # the default was wrong on mortar, whose HIP install builds into build-hip
        self.assertIn('"hip": "build-hip/qfn"', s)
        self.assertIn('"build/qfn"', s)
        c2 = [x for x in P.checks_for("mortar", knobs(build_dir="build-hip"))
              if x["name"] == "step-overhead"][0]
        self.assertIn("ctest --test-dir build-hip -R '^step_overhead$'", c2["script"])


class StepOverheadBuildDir(unittest.TestCase):
    """The step-overhead check's build-dir pick on a FAKE TREE (the plan: "test both picks with a fake
    tree"): the generated script runs locally (bash) against a fake install - a config, the engine build
    folders it may pick, a .venv/bin/python that is this test's python, and a fake `ctest` on PATH that
    records the dir it was called with.  No card, no ctest, nothing written outside scratch/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(ROOT / "scratch"))
        self.root = Path(self.tmp.name)
        self.beta = self.root / "beta"
        (self.beta / ".venv" / "bin").mkdir(parents=True)
        py = self.beta / ".venv" / "bin" / "python"
        py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')     # the install's python stand-in
        py.chmod(0o755)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        ctest = self.bin / "ctest"
        ctest.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" >> "$FAKE_CTEST_LOG"\n'
                         'exit "${FAKE_CTEST_RC:-0}"\n')
        ctest.chmod(0o755)
        self.log = self.root / "ctest-args.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def tree(self, config: dict | None = None, build_dirs=()):
        if config is not None:
            (self.beta / "saguaro-test.json").write_text(json.dumps(config))
        for d in build_dirs:
            p = self.beta / d
            p.mkdir(parents=True, exist_ok=True)
            (p / "CTestTestfile.cmake").write_text("")

    def run_script(self, ctest_rc=0, **kw):
        a = knobs(beta=str(self.beta), config="saguaro-test.json", **kw)
        script = P._step_overhead_script(a)
        env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                   FAKE_CTEST_LOG=str(self.log), FAKE_CTEST_RC=str(ctest_rc))
        p = subprocess.run(["bash", "-c", script], text=True, capture_output=True, env=env,
                           cwd=str(self.root), timeout=60)
        args = self.log.read_text().split() if self.log.exists() else []
        return p, args

    def test_a_hip_install_picks_build_hip_qfn(self):
        # mortar's shape (12-19/20): the HIP install's engine build is build-hip/qfn, not build/
        self.tree({"backend": "hip", "exe": "build-hip/saguaro-qfn"}, build_dirs=["build-hip/qfn"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build-hip/qfn", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("build-hip/qfn", p.stdout)             # the pick is named in the log

    def test_a_cuda_install_picks_build_qfn(self):
        # no backend key: CUDA is the default (saguaro.py's own pick)
        self.tree({"exe": "build/saguaro-qfn"}, build_dirs=["build/qfn"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build/qfn", "-R", "^step_overhead$",
                                "--output-on-failure"])

    def test_a_metal_install_picks_build_metal(self):
        self.tree({"backend": "metal", "exe": "build-metal/qfn/saguaro-qfn"}, build_dirs=["build-metal"])
        p, args = self.run_script()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "build-metal", "-R", "^step_overhead$",
                                "--output-on-failure"])

    def test_build_dir_overrides_the_pick(self):
        # --build-dir names the dir: no config pick runs (no config on the tree at all)
        self.tree(config=None, build_dirs=["custom"])
        p, args = self.run_script(build_dir="custom")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(args, ["--test-dir", "custom", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("--build-dir", p.stdout)

    def test_a_missing_build_fails_naming_build_dir(self):
        self.tree({"backend": "hip"})                        # the pick is build-hip/qfn: not there
        p, args = self.run_script()
        self.assertEqual(p.returncode, 1)
        self.assertEqual(args, [])                           # ctest never called
        self.assertIn("--build-dir", p.stdout)
        self.assertIn("build-hip/qfn", p.stdout)             # the missing dir is named

    def test_a_build_without_the_target_fails_rc_8_naming_the_fix(self):
        self.tree({"backend": "hip"}, build_dirs=["build-hip/qfn"])
        p, args = self.run_script(ctest_rc=8)
        self.assertEqual(p.returncode, 8)
        self.assertEqual(args, ["--test-dir", "build-hip/qfn", "-R", "^step_overhead$",
                                "--output-on-failure"])
        self.assertIn("Release", p.stdout)                   # the fix is named, not a silent pass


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
            # the fact read is the status read exactly (a wrapped check script carries the clock RE-lock line
            # too - g3-metrics' wrap now does - which must not answer as the fact)
            if script.startswith("sudo -n llm-gpu-clocks status"):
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
        # g3-metrics reads the BETA's server on the kit's own port, started by the check when it is not up -
        # a model check's protocol (12-19/20): the checks that load nothing (gs, step-overhead) carry no
        # hold: 7 model checks x touch+rm
        self.assertEqual(len(holds), 14)
        # --metrics-url naming a server elsewhere loads nothing: g3-metrics carries no hold again (6 x touch+rm)
        ssh, calls = self.ssh_factory()
        P.run_host("paul", knobs(**FULL, metrics_url="http://127.0.0.1:9999/metrics"), self.out, ssh=ssh)
        holds = [s for h, s in calls if h == "mangonel" and "paul.hold" in s]
        self.assertEqual(len(holds), 12)

    def test_the_g3_metrics_verdict_is_applied_to_the_body_not_the_exit_code(self):
        ssh, _ = self.ssh_factory(stall=7)
        rc, doc = P.run_host("mangonel", knobs(**FULL), self.out, ssh=ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("saguaro_grow_stall_total is 7", met["detail"])
        self.assertEqual(doc["verdict"], "FAIL")


class MetricsEndpoint(unittest.TestCase):
    """The g3-metrics check against a FAKE metrics endpoint (the plan: "test with a fake metrics endpoint"):
    the generated script runs locally (bash) against a beta install the test builds in scratch/ - a config on
    production's port (8080, to prove the config's port is never read any more: 12-19/20 the check read it
    and measured the production install), a .venv/bin/python that is this test's python, and (for the start
    path) a serve/server.py stand-in that binds the kit's port and serves /health + /metrics.  The check runs
    through run_host with a local bash ssh, so the verdict is applied to the body the fake endpoint serves.
    No card, no real server, nothing written outside scratch/ - and the claim's card log is this test's own
    file (RG.STATUS_FILE, patched for the script's generation, restored after)."""

    BODY = {"engine": {"saguaro_grow_stall_total": 0, "saguaro_step_host_seconds_decode": 0.001,
                       "saguaro_step_host_seconds_prefill": 0.02},
            "live": {}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(ROOT / "scratch"))
        self.root = Path(self.tmp.name)
        self.beta = self.root / "beta"
        (self.beta / ".venv" / "bin").mkdir(parents=True)
        (self.beta / "serve").mkdir()
        py = self.beta / ".venv" / "bin" / "python"
        py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')     # the install's python stand-in
        py.chmod(0o755)
        # the config: production's port (8080) - the check must never read it (12-19/20's bug)
        (self.beta / "saguaro-test.json").write_text(
            json.dumps({"port": 8080, "exe": "build-hip/saguaro-qfn", "args": ["--max-context", "8192"]}))
        self.port = self._free_port()
        self._status = RG.STATUS_FILE
        RG.STATUS_FILE = str(self.root / "gpu-status")       # the claim stays inside scratch

    def tearDown(self):
        RG.STATUS_FILE = self._status
        self.tmp.cleanup()

    @staticmethod
    def _free_port():
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def local_ssh(self, host, script):
        p = subprocess.run(["bash", "-c", script], text=True, capture_output=True,
                           cwd=str(self.root), timeout=300)
        return p.returncode, p.stdout + p.stderr

    def knobs_for(self, **kw):
        return knobs(beta=str(self.beta), config="saguaro-test.json", port=self.port,
                     only="g3-metrics", **kw)

    def serve(self, body=None):
        """The fake beta server already up on the kit's port: /health answers 200, /metrics the body."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        body = body or self.BODY

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    out, code = json.dumps({"status": "ok"}).encode(), 200
                elif self.path == "/metrics":
                    out, code = json.dumps(body).encode(), 200
                else:
                    out, code = b"{}", 404
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", self.port), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

    def write_fake_server(self, body=None):
        """The stand-in the check starts: $BETA/serve/server.py, binding --port and serving /health + /metrics
        (the install's own server's shape the check starts it with)."""
        body = json.dumps(body or self.BODY)
        (self.beta / "serve" / "server.py").write_text(
            "import argparse, json\n"
            "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--config')\n"
            "ap.add_argument('--port', type=int, required=True)\n"
            "ap.add_argument('--host', default='127.0.0.1')\n"
            "a = ap.parse_args()\n"
            f"BODY = {body!r}\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        if self.path == '/health':\n"
            "            out, code = json.dumps({'status': 'ok'}).encode(), 200\n"
            "        elif self.path == '/metrics':\n"
            "            out, code = BODY.encode(), 200\n"
            "        else:\n"
            "            out, code = b'{}', 404\n"
            "        self.send_response(code)\n"
            "        self.send_header('Content-Type', 'application/json')\n"
            "        self.send_header('Content-Length', str(len(out)))\n"
            "        self.end_headers()\n"
            "        self.wfile.write(out)\n"
            "    def log_message(self, *args):\n"
            "        pass\n"
            "ThreadingHTTPServer((a.host, a.port), H).serve_forever()\n")

    def cleanup_port(self):
        # best effort: nothing of the check's server may outlive the test
        try:
            out = subprocess.run(["lsof", "-ti", f":{self.port}"], capture_output=True,
                                 text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return
        for pid in out.split():
            subprocess.run(["kill", "-9", pid], capture_output=True)

    def port_answers(self, port=None):
        import urllib.request
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port or self.port}/health", timeout=3):
                return True
        except Exception:
            return False

    def test_the_check_reads_the_betas_metrics_off_its_own_port(self):
        # the endpoint already up on the kit's port: the check USES it (starts nothing), reads /metrics and
        # the verdict applies to the body - the config's port (8080) is never read
        self.serve()
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)
        self.assertEqual(rc, 0)
        # the claim's card log is this test's own file, and the trap took the line out again
        self.assertNotIn("CLAIM", Path(RG.STATUS_FILE).read_text(encoding="utf-8"))

    def test_a_counted_stall_off_the_fake_endpoint_fails_the_check(self):
        # a 200 curl is not a pass when the stall counter says otherwise (the plan's hard rule)
        body = json.loads(json.dumps(self.BODY))
        body["engine"]["saguaro_grow_stall_total"] = 7
        self.serve(body)
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "FAIL")
        self.assertIn("saguaro_grow_stall_total is 7", met["detail"])
        self.assertEqual(doc["verdict"], "FAIL")
        self.assertEqual(rc, 1)

    def test_the_check_starts_the_beta_server_when_it_is_not_up(self):
        # nothing on the kit's port: the script starts the install's serve/server.py on it, reads /metrics
        # and stops what it started - the port answers nothing after the check
        self.write_fake_server()
        self.addCleanup(self.cleanup_port)
        rc, doc = P.run_host("mac", self.knobs_for(), self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))
        self.assertEqual(met["measured"]["saguaro_grow_stall_total"], 0)
        self.assertEqual(rc, 0)
        self.assertFalse(self.port_answers(), "the server the check started outlived it")

    def test_metrics_url_still_points_elsewhere(self):
        # --metrics-url: the check reads that URL and nothing else - no start, no config pick, no card log
        self.serve()
        other = self._free_port()
        a = knobs(beta=str(self.beta), config="saguaro-test.json", port=other, only="g3-metrics",
                  metrics_url=f"http://127.0.0.1:{self.port}/metrics")
        rc, doc = P.run_host("mac", a, self.root, ssh=self.local_ssh)
        met = [r for r in doc["checks"] if r["name"] == "g3-metrics"][0]
        self.assertEqual(met["verdict"], "PASS", met.get("detail"))   # the body came off the named URL
        self.assertEqual(rc, 0)
        self.assertFalse(self.port_answers(other))    # (the kit's own port was never touched)
        self.assertFalse(Path(RG.STATUS_FILE).exists())   # no claim: the --metrics-url path loads nothing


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