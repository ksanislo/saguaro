#!/usr/bin/env python3
"""tools/p3_exit.py - PLAN-p3-exit-gate-kit: the script that runs P3's card exit on every host, so the 1.4.0
exit is test time, not setup time.  PLAN-migration's P3 Exit names the checks: GM on all hosts incl. the Mac;
G1; G3 incl. decode during a 65K read and a lone chat at solo speed from every origin; G4; step_overhead
within budget; saguaro_grow_stall_total 0 in G3; the Mac's MU-1 reconcile + arena-regrow scenario.  ref/
CARD-TESTS.md is how each host runs them (its own protocol per host), and this tool is that batch's entry:
each check runs against a running beta install (/opt/llm/saguaro-beta by default - never the production
install) with that host's config, over ssh exactly the way tools/release_gate.py runs its steps, and ONE
results file per host records PASS / FAIL / REFUSED / NOT-RUN per check with the measured numbers.

Every check is BUILT from what exists, called and never copied:
  gs            the stamp gate - tools/gate/run.py --gate GS (clean build + tree stamp, no Turbo, the card
                claim, the clock lock - ARCH 14.1/15.1, PERF-6/PERF-8); it runs FIRST so no number below can
                come from a build that is not clean or not of this tree.
  gm            the memory gate - tools/release_gate.py's long-ctx step (the plan p0-gm-per-engine's GM: EVERY
                production engine the install carries, its own config per engine, 200K grown, max_context from
                the per-release saved file when the install carries one, a restore of each from disk, two long
                at once - the refusal/truncation parsing is release_gate's own).
  g1            the greedy-identical gate - tools/gate/run.py --gate G1 (the fixed prompt set, every run's
                tokens identical).
  g3            the speed gate - tools/gate/run.py --gate G3 (the PERF-3 row's compare against --g3-baseline,
                interleaved, 2 loads per arm; the compare carries the several-at-once arms too - 1/2/4 at once,
                PLAN-g3-compare-parallel, issue #30 - so the multi-chat decode is measured by the gate's own run,
                and g3.py's COVERAGE marks it measured).  This is the TIMING check: the guard below refuses to
                start it unless the host's rules are met.  The arms today's tools do not measure (decode during a
                65K read, a lone chat at solo speed from every origin, TTFT under load, resume, edits - g3.py's
                COVERAGE) are reported by the gate itself, never passed silently; the CB2 rows ref/CARD-TESTS.md
                names stay with the manager until a tool measures them.  --hold-unloaded URL,MODEL,KEYFILE
                (PLAN-bench-hold-unloaded) rides on this check only: the gate's card hold (PLAN card-hold:
                production's starts refuse while it runs) and pre-unload keep the fronting llama-swap's model off
                the cards through the measurement (the key from the file, never on a command line), and a run
                whose model was loaded at the end comes back marked "disturbed".
  g3-metrics    the P3 exit's own reads off the BETA's /metrics - never production's (12-19/20: the check read
                 the config's port, 8080, which is production's on the card boxes, and measured the production
                 install - 401 without a key).  The beta server is the kit's own, on the kit's own port
                 (--port, 8091 by default): USED when it already answers on it, STARTED by the check when it
                 does not (the install's own serve/server.py, its config, its own process group - release_gate's
                 _server_up pattern - and stopped again only when the check started it), so the check carries
                 the model steps' card protocol unless --metrics-url names a server elsewhere (then: no pick,
                 no start, no key).  saguaro_grow_stall_total MUST be 0 (the plan's words),
                 saguaro_step_host_seconds_decode / _prefill are recorded (PERF-9's budget is enforced by the
                 step_overhead CI check - the per-step mean needs the engine's step count, which /metrics does
                 not carry), and saguaro_quiet_wait_seconds / saguaro_return_after_give_total are recorded when
                 the build reports them (this tree folds the engine's INFO facts into /metrics' engine section
                 verbatim - serve/metrics.py).
  g4            the feature gate - tools/gate/run.py --gate G4 (the behaviour steps, each with its rule tag;
                mortar-pressure rides on mortar).  ARCH 15.1's G4 row's pictures and drafting are the two steps
                below (the release gate's own tools); 1M smoke is gm's max_context conversation; exit-within-
                budget, ranks and Turbo per chat are the release round's (CB3), not this kit's.
  g4-saves      save -> restart -> restore with pictures - tools/release_gate.py's restart-saves step
                (tools/qwen4/vision_smoke.py --saves).
  g4-smoke      answer / stream / thinking / tool / parallel / drafting - tools/release_gate.py's served-smoke
                step (tools/qwen4/served_smoke.py).
  step-overhead the PERF-9 hot-path budget's CI micro-benchmark - ctest -R '^step_overhead$' in the install's
                OWN engine build, picked the way saguaro.sh's setup builds it (the config's backend: CUDA
                build/qfn, HIP build-hip/qfn, Metal build-metal; --build-dir still overrides - 12-19/20: the
                default build/ was wrong on mortar, whose install builds into build-hip).  CPU only, gpu::fake;
                Release-only target, so a build without it fails the check naming --build-dir - a budget the
                tree cannot show is not a pass.
  mu1-reconcile, arena-regrow   (the Mac only) the MU-1 reconcile at quiet points (PLAN-p3-mu1-quiet-point;
                the manager's ruling 12-20: the external phys_footprint is taken at quiet points - the arena
                stable for QUIET_S with no give/regrow in flight and the footprint steady within 64 MiB over
                3 s - the engine's same-instant saguaro_reconcile_footprint_gap_bytes is checked every 5 s
                during movement, and at each quiet point the engine's gap is recorded as agreeing with the
                external one within 64 MiB; the same 256 MiB bars at the quiet points) and the MU-2
                arena-regrow scenario (PLAN-migration P3 items 15/18; DESIGN-metal-unify 4).  mu1-reconcile is
                the tool's own: this tool generates the scenario (the server on the gate's own port from the
                install's own config, the conversations, tools/mu1_quiet.py's quiet-point sampler at each
                phase) - no script on the host is needed for it.  arena-regrow's --mac-scenario names a script
                on the Mac; it is run as `bash <script> <name>` and its exit code is the verdict; without it
                arena-regrow is NOT-RUN with that pointer, and the Mac's verdict is INCOMPLETE, not PASS.

The card protocol (the plan: copy how release_gate does it) - around every check that loads a model the script
claims the cards (a "CLAIM p3-exit-<host>: ..." line in the host's /tmp/gpu-status, removed by the script's own
trap - the release_gate/claim.sh pattern, under THIS run's tag so tools/gate/run.py's claim check reads this
run's line), holds the host's agents (mangonel: /tmp/mangonel.hold; Paul's box's agents run on mangonel and are
held with /tmp/paul.hold there around each of its model checks - PAUL_HOLD's pattern), stops production once its
own /metrics says nothing is in flight (release_gate's gate-inflight-check wait, never a stop that cuts an
answer) and ALWAYS restores it (the trap): mangonel through llama-swap's unload (llama-swap itself is never
stopped), mortar the saguaro service only if it was active, Paul's box ONLY its production Qwen4 server process
(never llama-swap's unload API), with GPU 1 re-checked right before the step and the VRAM check on GPU 1 only
(GPU 0 is his own).  The Mac is never wrapped with a production stop (it runs its own gate locally - ref/
CARD-TESTS.md); its scripts still carry the claim line so tools/gate/run.py's claim check reads.

The TIMING guard: before a timing check (g3) starts, the tool reads the host's facts (the card log, the clock
state, - on Paul's box - GPU 1's use) and REFUSES the check when a rule is not met, recording it REFUSED with
the reason rather than starting it:
  * a CLAIM line of ANOTHER run in the host's card log - the cards are claimed, the measurement would fight it;
  * clocks not locked (or the state unreadable) on a multi-card NVIDIA host - mangonel's 4x T4 (PERF-6; mortar's
    9070 XT is the noted exception - measured unlocked, noted per row - and Paul's box is single-card, so the
    clock-lock clause does not apply there either);
  * on Paul's box: GPU 1 not idle (nvidia-smi -i 1 shows another program holding it) or its use unreadable -
    the box is idle only, and GPU 1 only.
The hold rule is not a refusal: the script ESTABLISHES it (touch before, trap rm after) exactly as release_gate
does, and the result file records which checks ran under it.

Nothing here runs a GPU in the tool itself: the tool generates the scripts and judges their exit codes and
output; the card work is the install's server's and engine's, on the box the manager runs this on.  The pure
parts (the checks' tables, the guard, the /metrics verdict, the MU-1 quiet-point sampler and its two verdicts
- tools/mu1_quiet.py - the host verdict, the table) are pinned by tools/test_p3_exit.py against fakes - no ssh,
no card, no server; the MU-1 sampler's feeds (the metrics body, the footprint figure, the engine log) are faked
too, so the quiet / moving / disagreeing-engine-gap verdicts are pinned without a server or a card.

    python tools/p3_exit.py mangonel --g3-baseline v1.3.10          # the P3 exit on mangonel, over ssh
    python tools/p3_exit.py mac --mac-scenario ~/p3-scenarios.sh    # the Mac (mu1-reconcile is the tool's
                                                                    # own; --mac-scenario is arena-regrow's)
    python tools/p3_exit.py mortar --dry-run                        # the plan, nothing run
    python tools/p3_exit.py --table                                 # the recorded per-host table

Exit code: 0 every check PASSed, 1 a check FAILed, 2 nothing ran or the host's verdict is INCOMPLETE (a
REFUSED / NOT-RUN check without any FAIL - the exit is not proven until every check passes).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "gate"))
import release_gate as RG          # noqa: E402  (the steps, the protocol and the ssh - called, never copied)
import run as GATERUN              # noqa: E402  (tools/gate/run.py: the clock-state reader and the host facts)
import mu1_quiet as MQ             # noqa: E402  (the MU-1 quiet-point sampler: the bars and the timing the
                                   #             generated mu1-reconcile scenario names - one source)
import hold_unloaded as HU         # noqa: E402  (PLAN-bench-hold-unloaded: --hold-unloaded's spec parse)

# The P3 exit's hosts (PLAN-migration's P3 Exit: "GM on all hosts incl. the Mac"): the four card boxes, the
# release gate's own names.  (win is not in P3's exit - the VM has no GPU passthrough yet.)
HOSTS = ("mangonel", "mortar", "paul", "mac")
OUT_DEFAULT = "scratch/p3-exit"
MEASURED_MARK = "===P3-MEASURED==="     # the results' JSON rides after this line (the gate's result file /
                                        # the /metrics body), so the parser reads it off combined output
PAUL_GPU1_MIB = 1024                    # Paul's box: GPU 1 above this is "not idle" (release_gate's own bar)
# The /metrics reads (PERF-9 / ARCH 2.4: "the engine reports saguaro_step_host_seconds per step class"; the
# server spreads the engine's INFO facts into /metrics' engine section verbatim - serve/metrics.py).  The first
# three the P3 exit requires (the plan's "saguaro_grow_stall_total 0 in G3" is a hard rule); the last two the
# CB2 G3 row names for reading but this tree's engine does not emit yet - recorded when present, never failed
# on their absence (an open question in REPORT-p3-exit-gate-kit.md).
METRIC_REQUIRED = ("saguaro_grow_stall_total", "saguaro_step_host_seconds_decode",
                   "saguaro_step_host_seconds_prefill")
METRIC_RECORDED = ("saguaro_quiet_wait_seconds", "saguaro_return_after_give_total")
# The step-overhead check's build-dir pick (12-19/20: the default build/ was wrong on mortar, whose install is
# HIP and builds into build-hip): the install's OWN engine build, the way saguaro.sh's setup builds it -
# saguaro.py's BUILD per the config's backend ({"hip": "build-hip", "metal": "build-metal"}, else "build")
# with the QFN engine in its own <BUILD>/qfn folder (CUDA build/qfn, HIP build-hip/qfn); the plan names
# Metal's build-metal.  --build-dir still overrides.
BUILD_DIR_BY_BACKEND = {"hip": "build-hip/qfn", "metal": "build-metal"}
BUILD_DIR_DEFAULT = "build/qfn"
# The Mac scenarios the manager's --mac-scenario script runs.  mu1-reconcile is NOT one of them any more: its
# quiet-point method is the tool's own now (PLAN-p3-mu1-quiet-point - _mu1_scenario_script generates it), and
# it does not share the sampler with arena-regrow (whose verdict is the arena growing back off the engine log,
# not the reconcile).  (name, timing) - arena-regrow's lone-chat >= 38 tok/s line is a speed figure, so the
# guard runs before it.
MAC_SCENARIOS = (("arena-regrow", True),)


def claim_tag(host: str) -> str:
    """This run's CLAIM tag: p3-exit-<host> - the tag the script's claim block writes and tools/gate/run.py's
    --claim-tag names, so this run's line stands in for this run's checks and no other run's ever does (the
    claim_refusal rule of tools/gate/run.py)."""
    return f"p3-exit-{host}"


# ------------------------------------------------------------------------------------------------ the checks
def _p3_claim_block(host: str, a) -> str:
    """The claim (the release_gate _claim_block's shape, under THIS run's tag): GATE_CLAIM assigned plain and
    read back, so its text is never re-parsed; the line goes into the host's card log and the script's trap
    (RG._restore_block) removes exactly it."""
    note = shlex.quote(a.note or "")
    return (f'GATE_CLAIM="CLAIM {claim_tag(host)}: {note} $(date \'+%Y-%m-%d %H:%M:%S %Z\')"\n'
            + f"touch {RG.STATUS_FILE}\n"
            + f'echo "$GATE_CLAIM" >> {RG.STATUS_FILE}\n')


def _wrap(host: str, a, kind: str) -> str:
    """The block before a check that loads a model.  kind "claim": the claim line + its removal trap only (the
    Mac's scripts and the checks that load nothing but read the card log - no production is stopped for them).
  kind "full": release_gate's protocol around a model step - the claim, the always-restore trap, the agents'
    hold, production stopped once its own /metrics says nothing is in flight, Paul's GPU-1 recheck, the
    cards-empty wait (PLAN-gate-wait-cards-empty) and the
    VRAM check (GPU 1 only on Paul's box).  The Mac is never wrapped with a production stop: it runs its own
    gate locally (ref/CARD-TESTS.md)."""
    claim = _p3_claim_block(host, a)
    restore = RG._restore_block(host)
    if kind == "claim" or host == "mac":
        return claim + restore
    beta = shlex.quote(a.beta)
    return (claim + restore + RG._hold_block(host, a) + RG._card_hold_block(host, a, "P3 exit")
            + RG._stop_block(host, a)
            + (RG._paul_recheck(beta) if host == "paul" else "")
            # mangonel: llama-swap's cmdStop unlocks the clocks when production unloads - lock them again
            + ('sudo -n llm-gpu-clocks lock >/dev/null 2>&1 || true\n' if host == "mangonel" else "")
            + RG._cards_wait_block(host, beta)
            + RG._vram_block(host))


def _measured_dump(gate: str, host: str) -> str:
    """The gate's own result JSON (scratch/p3-exit/gate-<gate>-<host>-<config hash>.json - tools/gate/run.py's
    record) printed after the marker, so the results file carries the measured numbers.  The newest matching
    file is this run's when the run just wrote it (a stale one from another config only rides along when this
    run wrote none - the gate's own exit code is the verdict either way)."""
    return (f'if [ -d "$GATE_OUT" ]; then\n'
            f'  f=$(ls -t "$GATE_OUT"/gate-{gate}-{host}-*.json 2>/dev/null | head -1)\n'
            f'  [ -n "$f" ] && {{ echo "{MEASURED_MARK}"; cat "$f"; }}\n'
            f"fi\n")


def _gate_script(host: str, a, gate: str, extra: str, wrap: str) -> str:
    """One tools/gate/run.py check: cd into the beta install, pick the host's config (release_gate's own pick:
    --config when named, else its most recently used - the sidecars never taken for one), the card protocol
    around it, then the gate with THIS run's claim tag."""
    beta = shlex.quote(a.beta)
    # the gates refuse an --out inside the install (the 12-02 session-folder sweep): theirs goes to the cache
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + 'GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-p3-exit"; mkdir -p "$GATE_OUT"\n'
            + RG._config_pick(a)
            + _wrap(host, a, wrap)
            # Paul: the wrap has stopped his production Qwen4 and re-checked GPU 1; llama-swap still lists his
            # own models (GPU 0) as loaded, so the batch's "model loaded" stop is answered here.
            + ("export IDLE_OK=1\n" if host in ("paul", "p40") and wrap == "full" else "")
            + f'echo "the {gate} gate: tools/gate/run.py --gate {gate} --host {host} (the install\'s own config)"\n'
            + f'"$BETA/.venv/bin/python" tools/gate/run.py --gate {gate} --host {host} --config "$CFG"'
            + f' --claim-tag {claim_tag(host)} --out "$GATE_OUT"{extra}\n'
            + "rc=$?\n"
            + _measured_dump(gate, host)
            + "exit $rc\n")


def _metrics_script(host: str, a) -> str:
    """The g3-metrics check: the BETA's own /metrics body after the marker - never production's (12-19/20: the
    check read the config's port, 8080, which is production's on the card boxes, and measured the production
    install - 401 without a key).  The beta server is the kit's own, on the kit's own port (--port, 8091 by
    default): USED when it already answers on it, STARTED by the check when it does not (the install's own
    serve/server.py, its config, its own process group - release_gate's _server_up pattern - and stopped again
    only when the check started it, _server_down).  The config's own api_key is sent as x-api-key and never
    printed (the soak step's key handling).  --metrics-url names another server's URL: no config pick, no
    start, no key.  The verdict is metrics_verdict's, off the body this script prints."""
    beta = shlex.quote(a.beta)
    if a.metrics_url:
        return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
                + f"URL={shlex.quote(a.metrics_url)}\n"
                + "# --metrics-url names the URL: a server elsewhere - no config pick, no key, no start\n"
                + 'BODY=$(curl -fsS --max-time 10 "$URL") && { echo "' + MEASURED_MARK + '"; printf \'%s\\n\' "$BODY"; }\n'
                + "rc=$?\n"
                + "exit $rc\n")
    waits = max(1, int(a.start_timeout) // 2)
    return (f"BETA={beta}\ncd \"$BETA\" || exit 1\n"
            + RG._config_pick(a)
            + _wrap(host, a, "full")
            + f"PORT={int(a.port)}\n"
            + 'URL="http://127.0.0.1:$PORT/metrics"\n'
            + "# the beta's own server on the kit's own port (never production's): used when it answers,\n"
            + "# started when it does not - and stopped again only when the check started it\n"
            + "started=''\n"
            + f'if ! curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then\n'
            + '  echo "the beta server is not answering on the kit\'s own port $PORT: starting it (the install\'s own serve/server.py, its config)"\n'
            + '  if command -v setsid >/dev/null 2>&1; then\n'
            + f'    setsid nohup "$BETA/.venv/bin/python" serve/server.py --config "$CFG" --port "$PORT" --host 127.0.0.1 > saguaro-p3-metrics-server.log 2>&1 &\n'
            + "  else\n"
            + "    # macOS has no setsid(1): the install's own python makes the child its own session and group leader\n"
            + f'    "$BETA/.venv/bin/python" -c \'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])\' nohup "$BETA/.venv/bin/python" serve/server.py --config "$CFG" --port "$PORT" --host 127.0.0.1 > saguaro-p3-metrics-server.log 2>&1 &\n'
            + "  fi\n"
            + "  started=$!\n"
            + "  up=''\n"
            + f"  for _ in $(seq 1 {waits}); do\n"
            + '    if curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then up=1; break; fi\n'
            + '    if ! kill -0 "$started" 2>/dev/null; then\n'
            + '      echo "the start ended; saguaro-p3-metrics-server.log:"\n'
            + "      tail -5 saguaro-p3-metrics-server.log\n"
            + "      exit 1\n"
            + "    fi\n"
            + "    sleep 2\n"
            + "  done\n"
            + '  if [ -z "$up" ]; then\n'
            + f'    echo "the beta server did not come up in {int(a.start_timeout)} s; saguaro-p3-metrics-server.log:"\n'
            + "    tail -5 saguaro-p3-metrics-server.log\n"
            + '    kill -- -"$started" 2>/dev/null; sleep 5; kill -9 -- -"$started" 2>/dev/null\n'
            + RG._port_free()
            + "    exit 1\n"
            + "  fi\n"
            + "fi\n"
            + "# the install's own API key (read from its own config here, sent as x-api-key, never printed)\n"
            + 'KEY=""\n'
            + 'if [ -n "${CFG:-}" ]; then\n'
            + '  KEY=$("$BETA/.venv/bin/python" -c \'import json,sys; v=json.load(open(sys.argv[1])).get("api_key"); print(v if isinstance(v, str) else (v[0] if isinstance(v, list) and v else ""))\' "$CFG" 2>/dev/null)\n'
            + "fi\n"
            + "# the body AFTER the marker (the shape parse_measured reads - the gate's result file's shape)\n"
            + 'if [ -n "$KEY" ]; then\n'
            + '  BODY=$(curl -fsS --max-time 10 -H "x-api-key: $KEY" "$URL") && { echo "' + MEASURED_MARK + '"; printf \'%s\\n\' "$BODY"; }\n'
            + "  rc=$?\n"
            + "else\n"
            + '  BODY=$(curl -fsS --max-time 10 "$URL") && { echo "' + MEASURED_MARK + '"; printf \'%s\\n\' "$BODY"; }\n'
            + "  rc=$?\n"
            + "fi\n"
            + "unset KEY BODY\n"
            + "# stop only what the check started (a server that was already up is never touched)\n"
            + RG._server_down()
            + "exit $rc\n")


def _step_overhead_script(a) -> str:
    """The step_overhead check: ctest -R '^step_overhead$' in the install's OWN engine build (the PERF-9
    budget's CI micro-benchmark - CPU only, gpu::fake, fails at 2x the ARCH 2.4 bar).  The build dir is
    picked the way saguaro.sh's setup builds it: the install's config's backend maps to the engine's build
    folder (BUILD_DIR_BY_BACKEND - CUDA build/qfn, HIP build-hip/qfn, Metal build-metal); --build-dir still
    overrides.  A Release-only target: a build without it (ctest's rc 8, no tests run) fails the check naming
    --build-dir - a budget the tree cannot show is not a pass."""
    if a.build_dir:
        bdir = shlex.quote(a.build_dir)
        said = f'echo "no CTest build at $BETA/{a.build_dir} - name the install\'s build dir with --build-dir"\n'
        pick = ""
        echo = f'echo "the step_overhead build dir: {a.build_dir} (--build-dir)"\n'
    else:
        bdir = '"$BDIR"'
        pick = (RG._config_pick(a)
                + 'BDIR=$("$BETA/.venv/bin/python" -c '
                + shlex.quote(f'import json,sys; print({json.dumps(BUILD_DIR_BY_BACKEND)}.get('
                              f'json.load(open(sys.argv[1])).get("backend") or "cuda", '
                              f'{json.dumps(BUILD_DIR_DEFAULT)}))')
                + ' "$CFG" 2>/dev/null)\n'
                + f'[ -n "$BDIR" ] || BDIR={BUILD_DIR_DEFAULT}\n')
        echo = 'echo "the step_overhead build dir: $BDIR (the install\'s config\'s backend)"\n'
        said = 'echo "no CTest build at $BETA/$BDIR - name the install\'s build dir with --build-dir"\n'
    return (f"BETA={shlex.quote(a.beta)}\ncd \"$BETA\" || exit 1\n"
            + pick + echo
            + f"if [ ! -f {bdir}/CTestTestfile.cmake ]; then\n"
            + "  " + said
            + "  exit 1\n"
            + "fi\n"
            + f"ctest --test-dir {bdir} -R '^step_overhead$' --output-on-failure\n"
            + "rc=$?\n"
            + 'if [ "$rc" -eq 8 ]; then\n'
            + '  echo "step_overhead is not in this build - the target exists only for CMAKE_BUILD_TYPE=Release (the top-level CMakeLists.txt); fix: point --build-dir at a Release build, or leave the budget to the CI job"\n'
            + "fi\n"
            + "exit $rc\n")


def _mac_scenario_script(a, name: str) -> str:
    """One Mac scenario check: the manager's script on the Mac, run as `bash <script> <name>`, its exit code
    the verdict (the arena-regrow scenario - PLAN-migration P3 items 15/18)."""
    return (f"if [ ! -f {shlex.quote(a.mac_scenario)} ]; then\n"
            + f'  echo "the Mac scenario script {a.mac_scenario} is not on the host"\n'
            + "  exit 1\n"
            + "fi\n"
            + f'bash {shlex.quote(a.mac_scenario)} {name}\n')


# The mu1-reconcile scenario's body (PLAN-p3-mu1-quiet-point), generated around its tokens.  A plain template
# with @TOKENS@ rather than an f-string: the body carries awk/python heredoc braces and bash's own ${VAR}s,
# which an f-string would have to double every one of - the tokens keep the bash readable as bash.
MU1_SCENARIO_TEMPLATE = r"""BETA=@BETA@
cd "$BETA" || exit 1
PY="$BETA/.venv/bin/python"
MQ="$BETA/tools/mu1_quiet.py"
if [ ! -f "$MQ" ]; then
  echo "the install carries no tools/mu1_quiet.py - the MU-1 quiet-point sampler is not in this build; the mu1-reconcile check is the tool's own (PLAN-p3-mu1-quiet-point) and needs it"
  exit 1
fi
GATE_OUT="${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-p3-exit"; mkdir -p "$GATE_OUT"
@PICK@SRC_CFG="$CFG"
RUN="$GATE_OUT/run-mu1-reconcile-$(date +%m%d-%H%M%S)"; mkdir -p "$RUN/sessions"
CFG="$RUN/cfg.json"
LOG="$RUN/engine.log"
PORT=@PORT@
ts() { date '+%H:%M:%S'; }
say() { echo "$(ts) $*" | tee -a "$RUN/steps.txt"; }
# the config copy: the run's own port, host, log and session folder (nothing written in the tree) and the
# Metal profile save under the run's folder - the scenario's server and engine are this run's alone
"$PY" - "$SRC_CFG" "$CFG" "$RUN" <<'PYEOF'
import json, sys
src, dst, run = sys.argv[1:4]
d = json.load(open(src))
a = d["args"]
if "--session-dir" in a:
    a[a.index("--session-dir") + 1] = run + "/sessions"
else:
    a += ["--session-dir", run + "/sessions"]
d["port"] = @PORT@; d["host"] = "127.0.0.1"; d["log"] = run + "/engine.log"
d.setdefault("env", {})["SAGUARO_METAL_EXPERT_PROFILE_SAVE"] = run + "/profile-save.bin"
json.dump(d, open(dst, "w"), indent=1)
PYEOF
@WRAP@# the scenario's own server on the gate's port: the port must be free before the start - whatever holds
# it is not this run's (the run has started nothing on it), so it is named and the check fails, never killed
holders=$(command -v lsof >/dev/null 2>&1 && lsof -ti ":$PORT" 2>/dev/null)
if [ -n "$holders" ]; then
  say "FAIL: port $PORT is already held - the scenario starts its own server there:"
  for hpid in $holders; do ps -p "$hpid" -o pid=,command= 2>/dev/null || echo "  pid $hpid (already gone)"; done
  say "fix: free the port and re-run (the holder is not this run's - the run has started nothing on it)"
  exit 1
fi
SAGUARO_NO_BROWSER=1 SAGUARO_CACHE_CLEAR_API=1 "$PY" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
  "$PY" serve/server.py --config "$CFG" --port "$PORT" --host 127.0.0.1 > "$RUN/server.out" 2>&1 < /dev/null &
SPID=$!
stop_srv() {
  [ -n "$SPID" ] || return 0
  kill -- -"$SPID" 2>/dev/null
  sleep 5
  kill -9 -- -"$SPID" 2>/dev/null
  SPID=""
@PORTFREE@}
trap 'stop_srv; [ -n "$WP" ] && kill $WP 2>/dev/null; gate_restore' EXIT
say "server pid $SPID (config copy $CFG)"
"$PY" "$MQ" up --config "$CFG" --port "$PORT" --timeout 900 || { say "FAIL: the server did not come up in 900 s"; tail -20 "$RUN/server.out"; exit 1; }
# the engine's pid (the config's exe - the only engine of this run; the beta's build-metal path when the
# config does not name one)
EXE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("exe", ""))' "$SRC_CFG" 2>/dev/null)
[ -n "$EXE" ] || EXE="$BETA/build-metal/qfn/saguaro-qfn"
EPID=""
for i in $(seq 1 30); do
  EPID=$(ps -axo pid=,command= | awk -v exe="$EXE" '$2==exe {print $1; exit}')
  [ -n "$EPID" ] && break; sleep 1
done
[ -n "$EPID" ] || { say "FAIL: no engine process ($EXE) - the server is up but no engine of this run is"; exit 1; }
say "up; engine pid $EPID"
# the load finishes at the first request (the arena is set up and filled then): one short chat, the arena's
# line, a settle
FR0=$("$PY" "$MQ" fresh --config "$CFG" --port "$PORT")
say "loaded (first short chat: $FR0)"
for i in $(seq 1 120); do grep -qE 'expert arena [0-9.]+ GB' "$LOG" 2>/dev/null && break; sleep 2; done
sleep 20
arena_now() { grep -oE '(expert arena|the arena is) [0-9.]+ GB' "$LOG" 2>/dev/null | tail -1 | grep -oE '[0-9.]+'; }
trace() { grep -nE 'arena|gave back|grew back|gave way|K/V .*grew|mem\.|memory pressure' "$LOG" 2>/dev/null | cut -c1-260; }
mark() { wc -l < "$LOG" 2>/dev/null | tr -d ' '; }
say "loaded; arena $(arena_now) GB"
say "METRICS after-first-chat: $("$PY" "$MQ" metrics --config "$CFG" --port "$PORT")"

POINT_FAIL=0; MOVE_FAIL=0; WP=""
point() {   # point NAME - at a quiet moment (tools/mu1_quiet.py's quiet: no arena or K/V movement in the
            # engine log for QUIET_S and the external footprint steady within 64 MiB over 3 s): the ledger
            # total vs the engine's phys_footprint, and the engine's same-instant gap agreeing with the
            # external one - the manager's ruling of 12-20, the same bars as before
  local OUT RC=0
  OUT=$("$PY" "$MQ" point --config "$CFG" --port "$PORT" --log "$LOG" --pid "$EPID" --name "$1" \
        --tol-mib @TOL@ --agree-mib @AGREE@ --quiet-s @QUIET@ --maxwait @MAXWAIT@) || RC=$?
  printf '%s\n' "$OUT" | tee -a "$RUN/steps.txt"
  [ "$RC" = 0 ] || POINT_FAIL=1
}
watch_gap() {   # watch_gap TAG &: the engine's same-instant gap every MOVEEVERY s while a long chat runs
  while :; do
    echo "$(ts) $("$PY" "$MQ" gap --config "$CFG" --port "$PORT" --raw 2>/dev/null)" >> "$RUN/gap-$1.txt"
    sleep @MOVEEVERY@
  done
}
moving_verdict() {   # moving_verdict TAG: every engine gap sample within the bound
  local OUT RC=0
  OUT=$("$PY" "$MQ" moving-verdict --out "$RUN/gap-$1.txt" --tag "$1" --tol-mib @TOL@) || RC=$?
  printf '%s\n' "$OUT" | tee -a "$RUN/steps.txt"
  [ "$RC" = 0 ] || MOVE_FAIL=1
}

point at-load
say "conversation A (~100K tokens) ..."
watch_gap A &
WP=$!
say "  A: $("$PY" "$MQ" chat --config "$CFG" --port "$PORT" --tag convA --tokens 100000)"
kill $WP 2>/dev/null; WP=""
moving_verdict A
point after-100K
M1=$(mark)
say "conversation B (~100K tokens, the second slot: the K/V grows past the room, the arena gives way) ..."
watch_gap B &
WP=$!
say "  B: $("$PY" "$MQ" chat --config "$CFG" --port "$PORT" --tag convB --tokens 100000)"
kill $WP 2>/dev/null; WP=""
moving_verdict B
say "METRICS after-100K: $("$PY" "$MQ" metrics --config "$CFG" --port "$PORT")"
GW=$(sed -n "${M1},\$p" "$LOG" 2>/dev/null | grep -cE 'gave way|gave back|memory pressure')
say "give-way lines since B started: $GW"
[ "$GW" -gt 0 ] || say "NOTE: no give-way line during B - the after-give-way point is after B without one"
point after-give-way
say "drop: POST /v1/cache/clear (SAGUARO_CACHE_CLEAR_API=1): $("$PY" "$MQ" clear --config "$CFG" --port "$PORT")"
sleep 90
point after-drop
echo "--- arena / memory trace ---" | tee -a "$RUN/steps.txt"
trace | tee -a "$RUN/steps.txt"
stop_srv
# the run's samples (the points and the movement windows) ride after the marker for the results file
"$PY" - "$RUN/steps.txt" <<'PYEOF'
import json, sys
doc = {"points": [], "moving": []}
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("SAMPLE "):
        try:
            s = json.loads(ln[len("SAMPLE "):])
        except ValueError:
            continue
        doc["moving" if s.get("kind") == "moving" else "points"].append(s)
print("@MARK@")
print(json.dumps(doc))
PYEOF
if [ "$POINT_FAIL" = 0 ] && [ "$MOVE_FAIL" = 0 ]; then
  say "mu1-reconcile PASS"; exit 0
fi
say "mu1-reconcile FAIL (points $([ "$POINT_FAIL" = 0 ] && echo pass || echo FAIL), the engine gap during movement $([ "$MOVE_FAIL" = 0 ] && echo pass || echo FAIL))"; exit 1
# NOTE: the scenario never cleans up its run folder ($GATE_OUT/run-mu1-reconcile-*): it is kept for inspection
# (the engine log, the steps, the gap samples) and its cfg.json is a copy of the install's config, carrying the
# api_key at rest under the user's cache (the reference's run folders do the same - the key never leaves the box
# and is never printed).  Remove the folder by hand once the run's results are read.
"""


def _mu1_scenario_script(a) -> str:
    """The mu1-reconcile scenario (PLAN-p3-mu1-quiet-point, the manager's ruling 12-20): the tool's own - no
    script on the host.  The Mac's method in the tree: the server starts on the gate's own port from a copy of
    the install's own config (the run's folder carries the log, the sessions and the profile save - nothing
    written in the tree), the engine's pid comes from the config's exe, the load is one short chat + the
    arena's line + a settle, then four quiet points (at-load / after-100K / after-give-way / after-drop) -
    each taken by tools/mu1_quiet.py's point at a quiet moment (the external footprint against the ledger's
    total within the bar, the engine's same-instant gap agreeing with the external one) - and the engine's
    gap watched every 5 s during each ~100K conversation (every sample within the bar).  The bars and the
    timing are mu1_quiet's own (the one source).  Its exit code is the verdict; its samples ride after the
    marker for the results file."""
    return (MU1_SCENARIO_TEMPLATE
            .replace("@BETA@", shlex.quote(a.beta))
            .replace("@PICK@", RG._config_pick(a))
            .replace("@WRAP@", _wrap("mac", a, "claim"))
            .replace("@PORTFREE@", RG._port_free())
            .replace("@PORT@", str(a.port))
            .replace("@TOL@", str(MQ.MU1_TOL_MIB))
            .replace("@AGREE@", str(MQ.MU1_AGREE_MIB))
            .replace("@QUIET@", str(MQ.MU1_QUIET_S))
            .replace("@MAXWAIT@", str(MQ.MU1_MAXWAIT_S))
            .replace("@MOVEEVERY@", str(MQ.MU1_MOVE_EVERY_S))
            .replace("@MARK@", MEASURED_MARK))


def checks_for(host: str, a) -> list:
    """The host's P3 exit checks, in run order: each {"name", "timing", "wrap", "script" | "notrun"}.  A
    "notrun" entry carries the reason the check cannot run here (a missing input the caller must name) and is
    recorded NOT-RUN - never passed silently (the g3 COVERAGE rule's shape)."""
    checks = []

    def add(name, *, timing=False, wrap="none", script=None, notrun=None):
        checks.append({"name": name, "timing": timing, "wrap": wrap, "script": script, "notrun": notrun})

    add("gs", wrap="claim",
        script=_gate_script(host, a, "GS", "", "claim"))
    add("gm", wrap="full",
        script=_wrap(host, a, "full") + RG._step_long_ctx(a.beta, a))
    add("g1", wrap="full",
        script=_gate_script(host, a, "G1", "", "full"))
    # PLAN-bench-hold-unloaded: the hold rides on the timing check only - the gate's card hold and pre-unload
    # keep the fronting swap's model off the cards through the measurement (the KEYFILE's path rides on the command
    # line; its content never does - the gate reads it on the host and sends it as a header from the file).
    hold_extra = (f" --hold-unloaded {shlex.quote(a.hold_unloaded)}"
                  if getattr(a, "hold_unloaded", None) else "")
    if a.g3_baseline:
        add("g3", timing=True, wrap="full",
            script=_gate_script(host, a, "G3",
                                f" --g3-baseline {shlex.quote(a.g3_baseline)}{hold_extra}", "full"))
    else:
        add("g3", timing=True, wrap="full",
            notrun=("no --g3-baseline named - PERF-1 is always against the previous release (fix: name the "
                    "tag or folder, e.g. --g3-baseline v1.3.10)"))
    # g3-metrics reads the BETA's own /metrics: the beta server on the kit's own port, started by the check
    # when it is not up - a model step's card protocol (12-19/20: reading the config's port measured the
    # production install).  --metrics-url naming a server elsewhere loads nothing: no wrap, as before.
    add("g3-metrics", wrap=("none" if a.metrics_url else "full"),
        script=_metrics_script(host, a))
    add("g4", wrap="full",
        script=_gate_script(host, a, "G4", "", "full"))
    add("g4-saves", wrap="full",
        script=_wrap(host, a, "full") + RG._step_restart_saves(a.beta, a))
    add("g4-smoke", wrap="full",
        script=_wrap(host, a, "full") + RG._step_served_smoke(a.beta, a))
    add("step-overhead", wrap="none", script=_step_overhead_script(a))
    if host == "mac":
        # mu1-reconcile is the tool's own (PLAN-p3-mu1-quiet-point): the generated quiet-point scenario, no
        # script on the host needed - --mac-scenario stays arena-regrow's
        add("mu1-reconcile", timing=False, wrap="claim", script=_mu1_scenario_script(a))
        for name, timing in MAC_SCENARIOS:
            if a.mac_scenario:
                add(name, timing=timing, wrap="claim", script=_mac_scenario_script(a, name))
            else:
                add(name, timing=timing, wrap="claim",
                    notrun=(f"no --mac-scenario named - the {name} scenario (MU-2: the arena-regrow scenario, "
                            f"DESIGN-metal-unify 4; the reference is saguaro/q1-mac-arena-fill, not merged "
                            f"code) has no tool in this tree; fix: --mac-scenario <the script on the Mac, run "
                            f"as `bash <script> {name}>"))
    if getattr(a, "only", None):
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        checks = [c for c in checks if c["name"] in want]
    return checks


# ------------------------------------------------------------------------------------------------ the guard
def timing_guard(host: str, facts: dict) -> list:
    """The pure refusal list for starting a TIMING check on `host` with the host's `facts` (what
    collect_facts read over ssh): "" per met rule, the reason per unmet one.  The rules (the plan: copy how
    release_gate does it):
      * no CLAIM line of ANOTHER run in the host's card log - the cards are claimed;
      * clocks locked on a multi-card NVIDIA host (mangonel's 4x T4 - PERF-6; the state unreadable also
        refuses - the gate may not call a measurement clock-locked it cannot read; mortar is AMD and Paul's
        box single-card, so the clause does not apply there);
      * on Paul's box: GPU 1 idle and its use readable (the box is idle only, GPU 1 only - GPU 0 is his own).
    The hold rule is not refused here: the script establishes the hold (touch before, trap rm after) exactly
    as release_gate does."""
    refusals = []
    tag = claim_tag(host)
    own = re.compile(r"CLAIM\s+" + re.escape(tag) + r"(?=$|[\s:])")
    foreign = [ln.strip() for ln in (facts.get("status") or "").splitlines()
               if re.match(r"\s*CLAIM\s+", ln) and not own.match(ln.strip())]
    if foreign:
        refusals.append("the host's card log carries another run's CLAIM line(s): " + "; ".join(foreign[:3])
                        + " - the cards are claimed; wait for that run to finish and remove its line before "
                          "measuring on them")
    vendor = GATERUN.HOST_VENDORS.get(host)
    cards = GATERUN.HOST_CARDS.get(host)
    if vendor == "nvidia" and (cards or 0) >= 2:
        state = GATERUN.clocks_state(*(facts.get("clocks") or (None, "")), GATERUN.clock_pin(host))   # (the pin: gate-run-preflight)
        if state is not True:
            cmd = os.environ.get("SAGUARO_CLOCK_CMD") or GATERUN.CLOCK_CMD_DEFAULT
            why = "unlocked" if state is False else "unreadable"
            refusals.append(f"the clocks are {why} on a multi-card NVIDIA host ({cards} cards) - an unpinned "
                            f"timing measurement is void (PERF-6); fix: run `{cmd} status` by hand and lock "
                            f"them (`{cmd} lock`) before the check")
    if host == "paul":
        used = facts.get("gpu1_used_mib")
        if used is None:
            refusals.append("GPU 1's use cannot be read on Paul's box (nvidia-smi did not answer) - the box "
                            "is idle only; fix: check GPU 1 by hand before the check")
        elif used > PAUL_GPU1_MIB:
            refusals.append(f"GPU 1 shows {used} MiB used - Paul's box is idle only (and GPU 1 only: GPU 0 is "
                            "his own); fix: wait for the other program to finish, or ask Paul")
    return refusals


def collect_facts(host: str, ssh, a) -> dict:
    """The host's facts for the timing guard, read over ssh (the only reader; the tests pass a fake): the card
    log's text, the clock state when the clock-lock clause applies (a multi-card NVIDIA host), and - on Paul's
    box - GPU 1's used MiB.  A read that fails for any reason is None / "", never a false pass."""
    facts = {"status": "", "clocks": None, "gpu1_used_mib": None}
    rc, out = ssh(host, f"cat {RG.STATUS_FILE} 2>/dev/null")
    facts["status"] = out if rc == 0 else ""
    vendor = GATERUN.HOST_VENDORS.get(host)
    cards = GATERUN.HOST_CARDS.get(host)
    if vendor == "nvidia" and (cards or 0) >= 2:
        cmd = (os.environ.get("SAGUARO_CLOCK_CMD") or GATERUN.CLOCK_CMD_DEFAULT).split() + ["status"]
        rc2, out2 = ssh(host, " ".join(shlex.quote(c) for c in cmd))
        facts["clocks"] = (rc2, out2)
    if host == "paul":
        rc3, out3 = ssh(host, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 "
                              "2>/dev/null | head -1")
        m = re.search(r"\d+", out3 or "")
        if rc3 == 0 and m:
            facts["gpu1_used_mib"] = int(m.group())
    return facts


# --------------------------------------------------------------------------- the /metrics verdict (the g3-metrics check)
def metrics_verdict(body) -> tuple:
    """The pure pass rule on the parsed /metrics body: -> (ok, detail, measured).  The P3 exit's hard rule is
    saguaro_grow_stall_total == 0 in G3 (PERF-9: growth is backed ahead of need, off the step); the step host
    seconds per class are required to be REPORTED and are recorded (PERF-9's budget itself is enforced by the
    step_overhead CI check - the per-step mean needs the engine's step count, which /metrics does not carry);
    saguaro_quiet_wait_seconds and saguaro_return_after_give_total are recorded when the build reports them
    and their absence is a note, never a fail (this tree's engine does not emit them yet)."""
    if not isinstance(body, dict):
        return False, ("the /metrics body is not a JSON object - the install's server is not answering, or "
                       "its reply was cut"), {}
    engine = body.get("engine")
    if not isinstance(engine, dict):
        return False, ("the /metrics body carries no engine section - the install's server is not answering, "
                       "or is not a P3 build's"), {}
    measured = {k: engine[k] for k in METRIC_REQUIRED + METRIC_RECORDED if k in engine}
    missing = [k for k in METRIC_REQUIRED if k not in engine]
    if missing:
        return False, ("the engine did not report " + ", ".join(missing)
                       + " - the P3 exit reads them off /metrics (PERF-9 / ARCH 2.4: the engine reports them "
                         "and the server spreads the INFO facts in verbatim)"), measured
    stall = engine["saguaro_grow_stall_total"]
    if isinstance(stall, bool) or not isinstance(stall, (int, float)):
        return False, f"saguaro_grow_stall_total is not a number ({stall!r})", measured
    if stall != 0:
        return False, (f"saguaro_grow_stall_total is {stall} - the P3 exit requires 0 in G3 (PERF-9: growth "
                       "is backed ahead of need, off the step; a counted stall is the step waiting for it)"), measured
    absent = [k for k in METRIC_RECORDED if k not in engine]
    note = ("; not reported by this build: " + ", ".join(absent)) if absent else ""
    return True, (f"saguaro_grow_stall_total 0; step host seconds decode="
                  f"{engine['saguaro_step_host_seconds_decode']} "
                  f"prefill={engine['saguaro_step_host_seconds_prefill']}" + note), measured


# ------------------------------------------------------------------------------------------------ the record
def parse_measured(out: str):
    """The measured numbers off a check's combined output: the JSON after the marker (the gate's result file,
    or the /metrics body), raw_decode so trailing ssh stderr does not spoil it; None when the check printed
    no marker (its verdict is its exit code and its output tail)."""
    text = out or ""
    if MEASURED_MARK not in text:
        return None
    tail = text.split(MEASURED_MARK, 1)[1].strip()
    try:
        obj, _ = json.JSONDecoder().raw_decode(tail)
        return obj
    except ValueError:
        return {"raw": tail[-2000:]}


def mark_disturbed(row: dict, measured) -> dict:
    """PLAN-bench-hold-unloaded: a check whose gate's result JSON says the fronting server reloaded the model
    mid-measurement (hold_unloaded.disturbed) carries the results row marked "disturbed" - the verdict can
    drop or flag it.  Pure."""
    hu = measured.get("hold_unloaded") if isinstance(measured, dict) else None
    if isinstance(hu, dict) and hu.get("disturbed"):
        row["disturbed"] = True
    return row


def host_verdict(results: list) -> str:
    """The host's verdict over its checks' rows: FAIL when any check FAILed; PASS when EVERY check PASSed;
    INCOMPLETE otherwise (a REFUSED / NOT-RUN check without any FAIL - the exit is not proven until every
    check passes, and a check the tools cannot produce is not a pass)."""
    if any(r.get("verdict") == "FAIL" for r in results):
        return "FAIL"
    if results and all(r.get("verdict") == "PASS" for r in results):
        return "PASS"
    return "INCOMPLETE"


def results_path(out_dir: Path, host: str) -> Path:
    return Path(out_dir) / f"p3-exit-{host}.json"


def write_results(path: Path, host: str, a, results: list) -> dict:
    """The host's ONE results file: the run's facts, every check's row (verdict, detail, measured) and the
    host's verdict."""
    doc = {"ts": RG.now(), "host": host, "beta": a.beta, "config": a.config, "note": a.note or "",
           "checks": results, "verdict": host_verdict(results)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    return doc


def load_results(out_dir: Path) -> list:
    """The recorded results files, one per host (the --table's input)."""
    out = []
    for p in sorted(Path(out_dir).glob("p3-exit-*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return out


def table_text(docs: list) -> str:
    """The recorded table: one block per host results file, a line per check, and the host's verdict."""
    if not docs:
        return "no P3 exit results recorded yet (scratch/p3-exit/p3-exit-<host>.json)"
    lines = []
    for doc in docs:
        lines.append(f"the P3 exit on {doc.get('host', '?')} ({doc.get('ts', '?')}): {doc.get('verdict', '?')}")
        lines.append(f"  beta {doc.get('beta', '?')}, config {doc.get('config') or '(the most recently used)'}")
        for r in doc.get("checks") or []:
            lines.append(f"  {r.get('verdict', '?'):<9} {r.get('name', '?'):<14} {r.get('detail', '')}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the run
def run_host(host: str, a, out_dir: Path, ssh=None) -> tuple:
    """The host's run: every check in order over ssh; a timing check's guard first (a refusal is recorded
    REFUSED with the reason and the check is not started - the run continues with the checks that do not need
    the cards' quiet); a FAIL stops the host's run (release_gate's rule - the rest are recorded NOT-RUN);
    Paul's box's agents are held with /tmp/paul.hold on mangonel around each of its model checks (PAUL_HOLD's
    pattern).  Returns (exit code, the results doc)."""
    ssh = ssh or RG.ssh_run
    results = []
    checks = checks_for(host, a)
    stopped = None
    for c in checks:
        name = c["name"]
        if stopped is not None:
            results.append({"name": name, "verdict": "NOT-RUN",
                            "detail": f"the run stopped at {stopped} - not reached"})
            continue
        if c.get("notrun"):
            results.append({"name": name, "verdict": "NOT-RUN", "detail": c["notrun"]})
            continue
        if c["timing"]:
            facts = collect_facts(host, ssh, a)
            refusals = timing_guard(host, facts)
            if refusals:
                results.append({"name": name, "verdict": "REFUSED", "detail": "; ".join(refusals),
                                "facts": {k: facts[k] for k in ("clocks", "gpu1_used_mib")}})
                print(f"REFUSED {name} ({host}): {refusals[0]}", flush=True)
                continue
        hold = RG.PAUL_HOLD if (host == "paul" and c["wrap"] == "full") else None
        if hold:
            ssh(hold[0], f"touch {hold[1]}")
        try:
            rc, out = ssh(host, c["script"])
        finally:
            if hold:
                ssh(hold[0], f"rm -f {hold[1]}")
        measured = parse_measured(out)
        metrics_detail = None
        if rc == 0 and name == "g3-metrics":
            # the check's verdict is the pure rule on the body (a 200 curl is not a pass when the stall
            # counter says otherwise - the plan's "saguaro_grow_stall_total 0 in G3")
            ok, metrics_detail, measured = metrics_verdict(measured)
            rc = 0 if ok else 1
        if rc == 0:
            row = {"name": name, "verdict": "PASS", "detail": "the check passed"}
            if name == "g3-metrics":
                row["detail"] = metrics_detail
            if measured is not None:
                row["measured"] = measured
            results.append(mark_disturbed(row, measured))
            print(f"PASS {name} ({host})", flush=True)
        elif rc == RG.AWAY_RC:
            why = out.strip().splitlines()[-1] if out.strip() else "the check refused to run here"
            results.append({"name": name, "verdict": "REFUSED", "detail": f"AWAY: {why}"})
            print(f"REFUSED {name} ({host}): AWAY - {why}", flush=True)
        else:
            tail = "\n".join(out.strip().splitlines()[-6:])
            row = {"name": name, "verdict": "FAIL", "detail": metrics_detail or f"exit {rc}", "tail": tail}
            if measured is not None:
                row["measured"] = measured
            results.append(mark_disturbed(row, measured))
            print(f"FAIL {name} ({host}, exit {rc}):\n{tail}", flush=True)
            stopped = name
    doc = write_results(results_path(out_dir, host), host, a, results)
    return (0 if doc["verdict"] == "PASS" else 1 if doc["verdict"] == "FAIL" else 2), doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", nargs="?", help="the host: " + ", ".join(HOSTS))
    ap.add_argument("--table", action="store_true", help="the recorded per-host table")
    ap.add_argument("--beta", default=RG.BETA_DEFAULT,
                    help=f"the beta install on the host (default {RG.BETA_DEFAULT}; never the production "
                         f"install)")
    ap.add_argument("--config", default=None, help="the host's run config (default: the install's most "
                                                   "recently used saguaro-*.json)")
    ap.add_argument("--note", default="P3 exit (1.4.0)", help="the CLAIM line's note")
    ap.add_argument("--g3-baseline", default=None,
                    help="the G3 baseline: a git ref or a Saguaro folder (PERF-1 is always against the "
                         "previous release, e.g. v1.3.10); without it g3 is recorded NOT-RUN")
    ap.add_argument("--mac-scenario", default=None, metavar="SCRIPT",
                    help="the Mac's scenario script (run as `bash <script> <name>`): the arena-regrow scenario "
                         "(MU-2); without it arena-regrow is recorded NOT-RUN.  mu1-reconcile is the tool's own "
                         "(PLAN-p3-mu1-quiet-point) and needs no script on the host")
    ap.add_argument("--metrics-url", default=None, metavar="URL",
                    help="the g3-metrics check's /metrics URL: a server elsewhere - no config pick, no start, "
                         "no key (default: the beta server on the kit's own --port, started by the check when "
                         "it is not up)")
    ap.add_argument("--key-file", default=None, metavar="F",
                    help="a file holding the production server's API key for the prod-clear's in-flight wait "
                         "(release_gate's key handling: sent as x-api-key, never printed)")
    ap.add_argument("--hold-unloaded", default=None, metavar="URL,MODEL,KEYFILE",
                    help="keep the fronting llama-swap's MODEL unloaded through the g3 timing check "
                         "(PLAN-bench-hold-unloaded): tools/gate/run.py's --hold-unloaded rides on the g3 "
                         "check - the card hold (production's starts refuse while it runs) and the pre-unload, "
                         "and a run whose model was loaded at the end comes back marked \"disturbed\". "
                         "KEYFILE is a file ON THE HOST holding the front's API key (the gate reads it there "
                         "and sends it as a header from the file - never on a command line, never in a log)")
    ap.add_argument("--port", type=int, default=8091, help="the gate's own port for the model steps and the "
                                                             "g3-metrics check's beta server (never production's)")
    ap.add_argument("--start-timeout", type=int, default=600, help="the g3-metrics check's wait for the beta "
                                                                    "server it starts (release_gate's default)")
    ap.add_argument("--longctx-tokens", type=int, default=200000, help="the gm step's grown conversation "
                                                                       "(release_gate's long-ctx default)")
    ap.add_argument("--longctx-timeout", type=int, default=3600, help="the gm step's one-request timeout")
    ap.add_argument("--build-dir", default=None, help="the install's build dir for the step-overhead check "
                                                       "(default: the install's own engine build, picked from "
                                                       "the config's backend - CUDA build/qfn, HIP "
                                                       "build-hip/qfn, Metal build-metal)")
    ap.add_argument("--out", default=OUT_DEFAULT, help=f"where the results files land (default {OUT_DEFAULT})")
    ap.add_argument("--only", default=None, metavar="A,B",
                    help="run only these checks (a re-run after a fix; the earlier run's file keeps the rest)")
    ap.add_argument("--dry-run", action="store_true", help="print the host's check scripts, run nothing")
    a = ap.parse_args(argv)

    if a.table:
        if a.host:
            ap.error("--table takes no host")
        print(table_text(load_results(Path(a.out))))
        return 0
    if not a.host:
        ap.error("give <host> (or --table)")
    if a.host not in HOSTS:
        print(f"unknown host {a.host!r}: the P3 exit's hosts are " + ", ".join(HOSTS))
        return 2
    if a.hold_unloaded:
        try:
            HU.parse_spec(a.hold_unloaded)          # the spec refuses here too, before any script is built
        except ValueError as e:
            print(f"refused: {e}")
            return 2
    beta = a.beta.rstrip("/") or "/"
    if beta == RG.PRODUCTION or Path(beta).name == "saguaro":
        print(f"refused: {a.beta} is the production install - the P3 exit only ever touches the beta install "
              f"({RG.BETA_DEFAULT}) and its own ports")
        return 2
    a.beta = beta
    a.prod_key = ""
    if a.key_file:
        try:
            a.prod_key = Path(a.key_file).read_text(encoding="utf-8-sig").strip()
        except OSError as e:
            print(f"cannot read the key file {a.key_file}: {e.strerror or e}")
            return 2

    checks = checks_for(a.host, a)
    if a.only:
        want = {x.strip() for x in a.only.split(",") if x.strip()}
        unknown = want - {c["name"] for c in checks}
        if unknown:
            print(f"--only names checks this host does not have: {', '.join(sorted(unknown))}")
            return 2
        checks = [c for c in checks if c["name"] in want]
    if a.dry_run:
        print(f"the P3 exit on {a.host} ({RG.HOSTS[a.host]['desc']}): beta {a.beta}, "
              f"config {a.config or '(the most recently used)'}")
        print("the card protocol: every model check claims the cards (a "
              f"\"CLAIM {claim_tag(a.host)}: ...\" line in the host's {RG.STATUS_FILE}, removed by the "
              "script's trap), holds the host's agents, stops production once its own /metrics says nothing "
              "is in flight and ALWAYS restores it (mangonel: llama-swap's unload, llama-swap stays up; "
              "mortar: the saguaro service only if it was active; Paul's box: ONLY its production Qwen4 "
              "server process, GPU 1 re-checked, the VRAM check on GPU 1 only; the Mac: never wrapped - its "
              "scripts carry the claim line only).  The timing check (g3) is refused unless the host's rules "
              "are met: no other run's CLAIM line, clocks locked on mangonel's 4x T4, GPU 1 idle on Paul's "
              "box.")
        for c in checks:
            print(f"\n--- {c['name']} ---   (ssh {a.host} {' '.join(RG.remote_shell(a.host))})"
                  + ("   [TIMING - guarded]" if c["timing"] else ""))
            print((c["notrun"] and f"NOT-RUN: {c['notrun']}") or RG._mask_key(c["script"], a).rstrip("\n"))
        return 0
    rc, doc = run_host(a.host, a, Path(a.out))
    print(f"\nthe P3 exit on {a.host}: {doc['verdict']} - results: {results_path(Path(a.out), a.host)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())