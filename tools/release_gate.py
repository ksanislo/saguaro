"""tools/release_gate.py - the deployment gate (docs/RELEASE-CHECKS.md): a real stock deployment of the candidate
on the four test hosts before any release.  Every release - hotfixes included - starts as a prerelease
(vX.Y.Z-rcN, VERSION X.Y.Z-rcN, `gh release create --prerelease`); this tool deploys it with the STOCK commands
into the beta install (/opt/llm/saguaro-beta - a second install beside production: around the steps that load a
model production is stopped and ALWAYS restored - the plan gate-prod-stop - but the gate never writes into the
production install, nor uses its ports), runs the gate's per-host steps over ssh, and records a PASS / FAIL / AWAY table.

    python tools/release_gate.py <host> <ref> [--dry-run]        # the gate's steps on one host, over ssh
    python tools/release_gate.py <host> <ref> --away "reason"    # record the host AWAY, run nothing
    python tools/release_gate.py --table [ref]                   # the recorded PASS / FAIL / AWAY table
    python tools/release_gate.py --release <rc-tag>              # the release commands - ONLY for a passing rc

`<host> <ref>` is also the "test release": any ref (a feature branch, a commit) is deployed into the beta install
with the stock commands on every host to verify it is operational - card tests run against the beta install's
server, not a dev tree's binary.  Hosts: mangonel (4x T4, CUDA 13, AVX1, llama-swap), mortar (RX 9070 XT, HIP),
paul (Tesla P40, sm_61, CUDA 12 - the toolkit that broke 1.2.14's build), mac (Apple Silicon, Metal).

Each host, in order (each step's exit code is its verdict; a FAIL stops the host's run):
  update        the stock install/update: clone when missing, fetch, checkout <ref>, ./saguaro.sh --yes --no-start
  build-log     the build/setup logs carry no stop ([X]) or error line
  report        ./saguaro.sh --report writes saguaro-report.txt
  served-smoke  tools/qwen4/served_smoke.py - answer / stream / thinking / tool / parallel / drafting - against
                the beta install's own server.py (--root is the install), on the gate's own port (--port, never
                production's)
  monitor       ./saguaro.sh monitor --once against the install's own server (started with the stock start when
                it is not already up, and stopped again when the gate started it)
  page          the web app, headless: tools/page_check.py against the install's own server (started with the
                stock start when it is not already up, and stopped again when the gate started it) - the chat,
                Models, Monitor and Settings pages in headless chromium, any console error or failed request a
                FAIL; a host with no browser prints SKIP and passes (the Mac opens its page by hand)
  restart-saves tools/qwen4/saves_check.py --items disk --served: a conversation, the server restarted, the
                next turn read from disk
  load          (--load only, for the engines that changed) tools/parity_load.py --steady-s <n>

Around the steps that load a model - served-smoke, monitor, page, restart-saves and the load step (1.3.4: its mangonel rc1 and
mortar rc2 failed served-smoke because production was loaded beside the beta engine; Paul had to stop his Qwen4
by hand) - the gate clears production off the cards first, per host: a CLAIM line in the host's /tmp/gpu-status
(removed after), the host's agents held, production stopped, and ALWAYS restored (a trap EXIT - the script's
try/finally).  The stop waits on the server's OWN state first (plan gate-inflight-check - the log-quiet wait
cut answers under --batch, 12-10 08:31 / 09:10: 4 + 3 production answers cut, because the engine writes no
per-second progress then): after the hold the gate polls GET <server>/metrics until live.active == 0 and
live.queued == 0, up to 10 min, then AWAY (never stop with answers running) - mangonel through llama-swap's
/upstream/<model id>/metrics, mortar through the service's /metrics, Paul's box through his server's own port's
/metrics (read-only);  --metrics-url names one when a default is not it and --key-file holds the production
server's API key (the gate's key handling: sent as x-api-key, never printed, never written to the host).  The
log quiet check stays only as the fallback when /metrics does not answer (not loaded = nothing in flight).
mangonel: the model unloaded (llama-swap stays up), /tmp/mangonel.hold;  mortar: the saguaro
service, stopped only if it was active and started only if it was;  Paul's box: ONLY its production Qwen4 server
process (`serve/server.py ... saguaro-qwen4-35b-a3b-ud-q4_k_xl.json`, SIGTERM, wait), never llama-swap's unload
API, and the agents held with /tmp/paul.hold on mangonel (llama-swap reloads the pinned model on demand
afterwards);  the Mac runs its own gate locally: unchanged.  Before a model step, a card whose VRAM another process holds mostly is a FAIL
naming it (served_smoke.py already NOTEs it; the gate fails).  On Paul's box GPU 1 is re-checked right before
the step - llama-swap may reload at once for an in-flight request: stopped once more, else the host is AWAY with
the reason (the step's exit 254).

The gate passes when the rc passed on EVERY host that is available to run it: the table records each host as
PASS / FAIL / AWAY with the reason (unreachable, on hold by its owner, hardware down).  A reachable host that was
not run is a FAIL, not AWAY - --release refuses while any host has no recorded run - and at least one host must
have PASSed: a release needs basic checks that ran.  The release notes' check line (printed with the release
commands) lists which hosts the rc passed on.

Before any host is touched, the gate runs tools/check_non_linux.py on the checkout it is run from: the Mac
build's platform/ and core/ sources compiled in both worlds (the Linux definitions and the non-Linux stubs a Mac
compiles) and their symbols compared - a Linux-only signature change whose stub was not updated (12-05's
numa_bind broke the macOS link and was found only on the Mac) refuses the deployment here, on the box with the
compiler, instead of on a deploy.  The check SKIPs - exit 0 - on a box with no C++ compiler; --dry-run prints
and runs nothing, so it never reaches the pre-check.

The beta install is set up once with the stock commands (its model, its own port, beside production); the gate
updates its code and runs the checks.  The served-smoke and restart-saves steps run the install's own run config
(--config, or its most recently used saguaro-*.json) on the gate's own port.

Exit code: 0 a PASS or a recorded AWAY, 1 a FAIL, 2 nothing ran (unknown host, the production
install as --beta, an unreachable host, a step's own AWAY - its exit 254 - the non-Linux stubs pre-check refusing
the checkout, or --release refused).
The pure parts (the steps' command generation, the table, the release plan) need no ssh and no GPU:
tools/test_release_gate.py.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/ksanislo/saguaro.git"
BETA_DEFAULT = "/opt/llm/saguaro-beta"
PRODUCTION = "/opt/llm/saguaro"          # the gate never touches it, nor its ports
GATE_JSONL = "scratch/release-gate.jsonl"
RC_TAG = re.compile(r"^v(\d+\.\d+\.\d+)-rc\d+$")

# the four test hosts (docs/RELEASE-CHECKS.md): desc = what it is, note = the release notes' check line's words,
# said = how the table and the refusal lines name it.  The ssh alias is the host's name (the owner's ~/.ssh/config).
HOSTS = {
    "mangonel": {"desc": "4x Tesla T4, CUDA 13, AVX1, llama-swap",
                 "note": "mangonel 4x T4 (CUDA 13)", "said": "mangonel"},
    "mortar": {"desc": "RX 9070 XT (HIP)",
               "note": "mortar RX 9070 XT (HIP)", "said": "mortar"},
    "paul": {"desc": "Tesla P40 (sm_61, CUDA 12 - the toolkit that broke 1.2.14's build)",
             "note": "Paul's Tesla P40 (CUDA 12)", "said": "Paul's box",
             "run_as": "llm"},   # (the installs there belong to the service user: the steps run as it)
    "mac": {"desc": "Apple Silicon (Metal)",
            "note": "Mac M2 Max (Metal)", "said": "the Mac"},
}

# The steps that load the model (the plan gate-prod-stop): around them the gate claims the cards, stops
# production and ALWAYS restores it.  The Mac runs its own gate locally: never wrapped.
MODEL_STEPS = ("served-smoke", "monitor", "page", "restart-saves", "load")   # monitor/page start the server when none is up
MANGONEL_LOG = "/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"   # read only: the quiet wait before the stop
STATUS_FILE = "/tmp/gpu-status"    # the host's card log: one CLAIM line per run, removed after
AWAY_RC = 254                      # a step's "cannot run here now" verdict: the host is recorded AWAY with the script's reason
# Paul's box: production is the Qwen4 server llama-swap pins (ttl 0 - it never unloads by itself).
P40_LOG = "/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log"   # the server's own log: the requests are its lines (llama-swap's journal does NOT log requests)
P40_CFG = "saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"
# The in-flight wait (plan gate-inflight-check): the release gate's "quiet" log check cut answers under
# --batch (12-10 08:31 / 09:10: 4 + 3 production answers cut - under --batch the engine writes no per-second
# progress, so the log can be quiet while answers are running).  The stop now waits on the server's OWN state
# instead: GET <server>/metrics -> live.active == 0 and live.queued == 0, up to INFLIGHT_MIN after the agents'
# hold, then AWAY (never stop with answers running).  The log quiet check stays only as the fallback when
# /metrics does not answer (not loaded = nothing in flight).  The endpoints are the hosts' facts: mangonel's
# read goes through llama-swap's /upstream/<model id>/metrics (the swap's port and the model's id default to
# what the hosts run), mortar's to the service's port, Paul's to his server's own port (read from the
# production config, read-only);  --metrics-url names one when a default is not it, and --key-file holds the
# production server's API key (the gate's key handling: read here, sent as x-api-key, never printed, never
# written to the host).
INFLIGHT_MIN = 10          # the plan: up to 10 min after the hold, then AWAY
INFLIGHT_EVERY = 5         # the poll's own sleep, seconds (the loop counts INFLIGHT_MIN * 60 / INFLIGHT_EVERY)
MANGONEL_METRICS = "http://127.0.0.1:8080/upstream/qwen4-35b-a3b/metrics"   # (llama-swap's default port, the model's llama-swap id)
# mangonel's model comes off the cards through llama-swap's own unload call: llama-swap itself is never stopped - it also
# carries live sessions to the other hosts.  It loads the model again on the next request.
MANGONEL_UNLOAD = "http://127.0.0.1:8080/api/models/unload/Qwen4-35B-A3B-UD-Q4_K_XL"
MANGONEL_KEY_FILE = "$HOME/.config/llama-swap-claude-key"                   # (on the host; read there, never printed)
MORTAR_METRICS = "http://127.0.0.1:8080/metrics"                            # (the service's port: the setup's default)
# The hold that keeps the agents off during Paul's box's model steps: the agents that manage Paul's box run
# on mangonel (the plan: /tmp/paul.hold on mangonel), so the gate touches and removes it over ssh to mangonel
# around each of those steps (run_host).  mangonel's own hold (/tmp/mangonel.hold) is inside its step's script.
PAUL_HOLD = ("mangonel", "/tmp/paul.hold")


# ------------------------------------------------------------------------------------------------ the steps
def steps_for(host: str, ref: str, a) -> list:
    """(name, shell script) per step, in the order the gate runs them - the pure command generation the tests pin.
    Every script stays inside the beta install (a.beta) and on the gate's own ports: production and its ports are
    never named - except the per-host prod-clear blocks around the model steps (the plans gate-prod-stop and
    gate-inflight-check), which name only what the plans give (the production logs, the production config's port
    for the in-flight read, the production server's command line).  A step's exit code is its verdict; a step's
    exit 254 (AWAY_RC) is the host's AWAY with the script's reason."""
    beta = shlex.quote(a.beta)
    steps = [("update", _step_update(ref, beta)),
             ("build-log", _step_build_log(beta)),
             ("report", _step_report(beta)),
             ("served-smoke", _step_served_smoke(beta, a)),
             ("monitor", _step_monitor(beta, a)),
             ("page", _step_page(beta, a)),
             ("restart-saves", _step_restart_saves(beta, a))]
    if a.load:
        steps.append(("load", _step_load(beta, a)))
    return [(name, _clear_around(host, ref, a, name, script)) for name, script in steps]


# ------------------------------------------------------------------ clearing production off the cards (gate-prod-stop)
def _clear_around(host: str, ref: str, a, name: str, script: str) -> str:
    """The plan (gate-prod-stop): around the steps that load a model the gate claims the cards, stops production
    and ALWAYS restores it.  The Mac is never wrapped (it runs its own gate locally)."""
    if host == "mac" or name not in MODEL_STEPS:
        return script
    return _prod_wrap(host, ref, a) + script


def _prod_wrap(host: str, ref: str, a) -> str:
    """The block before a model step: claim the cards (a CLAIM line in the host's /tmp/gpu-status, removed after),
    hold the host's agents, stop production - once its own /metrics says nothing is in flight (plan
    gate-inflight-check) - and check the cards are clear.  A trap EXIT restores all of it - the script's
    try/finally: however the step ends (pass, fail, or its own AWAY), production is back and the claim is gone."""
    return (_claim_block(ref)
            + _restore_block(host)
            + _hold_block(host)
            + _stop_block(host, a)
            + (_paul_recheck() if host == "paul" else "")
            + _vram_block(host))


def _claim_block(ref: str) -> str:
    """The claim: one line in the host's /tmp/gpu-status (the repo's convention - tools/ik2/claim.sh writes the
    same kind), removed by the trap after the step.  The ref is assigned plain (shlex.quote) and read back with
    $GATE_REF, so its text is never re-parsed."""
    return (f"GATE_REF={shlex.quote(ref)}\n"
            + 'GATE_CLAIM="CLAIM release-gate: $GATE_REF $(date \'+%Y-%m-%d %H:%M:%S %Z\')"\n'
            + f"touch {STATUS_FILE}\n"
            + f'echo "$GATE_CLAIM" >> {STATUS_FILE}\n')


def _claim_release() -> str:
    """Our CLAIM line out again (the claim.sh pattern: the exact line, through a temp file)."""
    return (f'grep -vxF "$GATE_CLAIM" {STATUS_FILE} > {STATUS_FILE}.gate.$$ 2>/dev/null\n'
            f'cat {STATUS_FILE}.gate.$$ > {STATUS_FILE}\n'
            f'rm -f {STATUS_FILE}.gate.$$\n')


def _restore_block(host: str) -> str:
    """The trap EXIT's restore, per host - production back (mangonel: nothing to do, llama-swap
    loads the model on the next request; mortar: only if it was active;
    Paul: nothing to do, llama-swap reloads the pinned Qwen4 on demand), the hold out, the claim out."""
    if host == "mangonel":
        return ("gate_restore() {\n"
                "  rm -f /tmp/mangonel.hold\n"
                + _claim_release() + "}\n"
                "trap gate_restore EXIT\n")
    if host == "mortar":
        return ("gate_restore() {\n"
                '  if [ "$GATE_WAS_ACTIVE" = 1 ]; then\n'
                '    sudo -n systemctl start saguaro 2>/dev/null || echo "NOTE: the saguaro service was not started again"\n'
                "  fi\n"
                + _claim_release() + "}\n"
                "trap gate_restore EXIT\n")
    return ("gate_restore() {\n"
            + _claim_release() + "}\n"
            "trap gate_restore EXIT\n")


def _hold_block(host: str) -> str:
    """The agents held while the cards are the gate's.  mangonel's agent is local (/tmp/mangonel.hold); Paul's
    box's agents run on mangonel and the gate holds them itself over ssh (PAUL_HOLD, run_host); mortar's plan
    names no hold."""
    if host == "mangonel":
        return ("# hold the local agents while the cards are the gate's\n"
                "touch /tmp/mangonel.hold\n")
    return ""


def _metrics_url_for(host: str, a) -> str:
    """The /metrics URL the in-flight wait reads: --metrics-url when given, else the host's default.  Paul's
    box has no default here - its script builds the URL from the production config's port (the plan: his
    server's /metrics on its port)."""
    if getattr(a, "metrics_url", None):
        return a.metrics_url
    return {"mangonel": MANGONEL_METRICS, "mortar": MORTAR_METRICS}.get(host, "")


def _inflight_wait(host: str, a) -> str:
    """The in-flight wait block of a host's prod-clear (plan gate-inflight-check), between the hold and the
    stop: the server's own /metrics says whether an answer is running (live.active / live.queued) and the stop
    happens only at 0 / 0 - up to INFLIGHT_MIN after the hold, then AWAY (AWAY_RC), never a stop that cuts an
    answer.  The log quiet check (the plan's fallback) runs only when /metrics does not answer: mangonel's and
    Paul's log checks stay as they were; mortar's plan names no log, so there a dead /metrics proceeds with a
    NOTE (the service's stop is graceful: an in-flight request is wrapped up, SAGUARO_ENGINE_WRAP_S).  The key
    (--key-file, a.prod_key) goes out as x-api-key and is never printed; the parse runs on the beta install's
    own python - a read that fails for any reason is "down", the fallback, never a false idle."""
    py = f"{shlex.quote(a.beta)}/.venv/bin/python"
    key = shlex.quote(getattr(a, "prod_key", "") or "")
    url = _metrics_url_for(host, a)
    head = ""
    if host == "paul" and not url:
        # the plan: Paul's read is his server's own /metrics on its port - the port from the production
        # config (read-only, like the log), 8080 when the config does not say
        head = (f"# Paul's in-flight read (the plan): his server's own /metrics on its port - the port\n"
                f"# from the production config (read-only), {P40_CFG} does not say it or it cannot be read:\n"
                f"# 8080\n"
                f'P40_PORT=$("{py}" -c \'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))\' '
                f'"{PRODUCTION}/$P40_CFG" 2>/dev/null)\n'
                'case "$P40_PORT" in \'\'|*[!0-9]*) P40_PORT=8080;; esac\n'
                'GATE_METRICS_URL="http://127.0.0.1:$P40_PORT/metrics"\n')
    else:
        head = f"GATE_METRICS_URL={shlex.quote(url)}\n"
    if host == "mangonel":
        fallback = ("      # the fallback (the plan): the log quiet check, only when /metrics does not answer\n"
                    '      if [ -z "$(find "$PLOG" -newermt "-20 seconds" 2>/dev/null)" ]; then gate_inflight=1; fi\n')
    elif host == "paul":
        fallback = ("      # the fallback (the plan): the last REQUEST line's age (the housekeeping lines -\n"
                    "      # RAM pressure etc. - are not use); no log or an old last request: nothing in flight\n"
                    '      last=$(tail -c 4000000 "$P40_LOG" 2>/dev/null | grep -aE "^[0-9-]+ [0-9:.]+ '
                    '(\\[saguaro\\] done:|saguaro serve: prompt )" | tail -1 | cut -c1-19)\n'
                    '      if [ ! -f "$P40_LOG" ] || [ -z "$last" ] || [ $(( $(date +%s) - $(date -d "$last" +%s) )) '
                    '-ge 300 ]; then gate_inflight=1; fi\n')
    else:
        fallback = ("      # the plan names no log for mortar: a dead /metrics proceeds with the stop - the\n"
                    "      # service's stop is graceful (an in-flight request is wrapped up: SAGUARO_ENGINE_WRAP_S),\n"
                    "      # so nothing is cut\n"
                    '      echo "NOTE: /metrics did not answer and mortar has no log fallback: proceeding with the stop (graceful)"\n'
                    "      gate_inflight=1\n")
    polls = INFLIGHT_MIN * 60 // INFLIGHT_EVERY
    return (head
            + "# --- the in-flight wait (plan gate-inflight-check): the server's own /metrics says whether an\n"
            + "# answer is running - live.active / live.queued - and the stop happens only at 0 / 0.  The log\n"
            + "# quiet check is the fallback only when /metrics does not answer (not loaded = nothing in\n"
            + "# flight).  Up to 10 min after the hold, then AWAY - never stop with answers running.  (12-10:\n"
            + "# the log wait cut 4 + 3 production answers under --batch - the engine writes no per-second\n"
            + "# progress, so the log is quiet while answers run.)\n"
            + f"GATE_KEY={key}\n"
            + f"GATE_PY={py}\n"
            + "gate_metrics_idle() {\n"
            + "  # idle | busy | down: the server's own state; down = the read failed (-> the fallback)\n"
            + "  local body st\n"
            + '  if [ -n "$GATE_KEY" ]; then\n'
            + '    body=$(curl -fsS --max-time 5 -H "x-api-key: $GATE_KEY" "$GATE_METRICS_URL" 2>/dev/null) || { echo down; return; }\n'
            + "  else\n"
            + '    body=$(curl -fsS --max-time 5 "$GATE_METRICS_URL" 2>/dev/null) || { echo down; return; }\n'
            + "  fi\n"
            + "  st=$(printf '%s' \"$body\" | \"$GATE_PY\" -c '\n"
            + "import json, sys\n"
            + "try:\n"
            + '    live = json.load(sys.stdin).get("live") or {}\n'
            + "except Exception:\n"
            + '    print("down")\n'
            + "    sys.exit(0)\n"
            + 'a, q = live.get("active"), live.get("queued")\n'
            + "if a is None or q is None:\n"
            + '    print("down")\n'
            + "elif int(a) == 0 and int(q) == 0:\n"
            + '    print("idle")\n'
            + "else:\n"
            + '    print("busy %s %s" % (a, q))\n'
            + "' 2>/dev/null)\n"
            + "  case \"$st\" in\n"
            + "    idle|busy*|down) printf '%s\\n' \"$st\" ;;\n"
            + "    *) echo down ;;\n"
            + "  esac\n"
            + "}\n"
            + "gate_inflight=''\n"
            + f"for _ in $(seq 1 {polls}); do            # ({INFLIGHT_MIN} min: {polls} x {INFLIGHT_EVERY} s)\n"
            + "  st=$(gate_metrics_idle)\n"
            + '  case "$st" in\n'
            + "    idle) gate_inflight=1 ;;\n"
            + "    down)\n"
            + fallback
            + "  esac\n"
            + '  [ -n "$gate_inflight" ] && break\n'
            + f"  sleep {INFLIGHT_EVERY}\n"
            + "done\n"
            + 'if [ -z "$gate_inflight" ]; then\n'
            + '  echo "AWAY: production still had answers running after ' + str(INFLIGHT_MIN) + ' min (the last /metrics said: $st) - not stopped; never cut one"\n'
            + f"  exit {AWAY_RC}\n"
            + "fi\n")


def _stop_block(host: str, a) -> str:
    """Production stopped, per host - the plan's ways, never anything else's.  Each way waits on the
    in-flight wait first (plan gate-inflight-check): the stop happens only once the server's own /metrics
    says nothing is in flight (live.active == 0 and live.queued == 0), up to 10 min, then AWAY."""
    if host == "mangonel":
        # an answer in flight is never cut: the agents are held above, so wait (<= 10 min) on the server's
        # own /metrics, then unload the model (12-09 03:10 / 03:23, 12-10 08:31 / 09:10: stops mid-answer)
        return (f'PLOG={MANGONEL_LOG}\n'
                + _inflight_wait("mangonel", a)
                + f"printf 'header = \"Authorization: Bearer %s\"\\n' \"$(cat {MANGONEL_KEY_FILE})\" | "
                  f"curl -fsS -m 180 -o /dev/null -K - -X POST {MANGONEL_UNLOAD} "
                  '|| { echo "could not unload the production model"; exit 1; }\n'
                + "sleep 5\n")
    if host == "mortar":
        wait = _inflight_wait("mortar", a)
        return ('GATE_WAS_ACTIVE=""\n'
                "if sudo -n systemctl is-active --quiet saguaro; then GATE_WAS_ACTIVE=1; fi\n"
                'if [ -n "$GATE_WAS_ACTIVE" ]; then\n'
                + wait
                + '  sudo -n systemctl stop saguaro || { echo "could not stop the saguaro service (sudo -n refused?)"; exit 1; }\n'
                "fi\n")
    # Paul: ONLY the production Qwen4 server process (never llama-swap's unload API), and only once its own
    # state says nothing is in flight (plan gate-inflight-check) - a log still being written is the fallback.
    return (f"P40_LOG={P40_LOG}\nP40_CFG={P40_CFG}\n"
            + _inflight_wait("paul", a)
            + "# stop ONLY the production Qwen4 server process (SIGTERM, wait); the gate's own beta install is\n"
            "# excluded by name, and llama-swap's unload API is never touched\n"
            "p40_stop() {\n"
            "  pids=''\n"
            '  for p in $(pgrep -f "serve/server.py.*$P40_CFG" 2>/dev/null || true); do\n'
            "    tr '\\0' ' ' < \"/proc/$p/cmdline\" 2>/dev/null | grep -q saguaro-beta && continue\n"
            '    pids="$pids $p"\n'
            "  done\n"
            '  [ -n "$pids" ] || { echo "no production Qwen4 server process running - nothing to stop"; return 0; }\n'
            '  echo "stopping production Qwen4:$pids (SIGTERM, waiting)"\n'
            "  kill $pids 2>/dev/null\n"
            "  for _ in $(seq 1 45); do\n"
            "    alive=''\n"
            "    for p in $pids; do\n"
            '      kill -0 "$p" 2>/dev/null && alive="$alive $p"\n'
            "    done\n"
            '    [ -z "$alive" ] && return 0\n'
            "    sleep 2\n"
            "  done\n"
            "  kill -9 $pids 2>/dev/null\n"
            "  sleep 3\n"
            "  for p in $pids; do\n"
            '    kill -0 "$p" 2>/dev/null && return 1\n'
            "  done\n"
            "  return 0\n"
            "}\n"
            'p40_stop || { echo "could not stop the production Qwen4 server process"; exit 1; }\n')


def _paul_recheck() -> str:
    """Right before the step: GPU 1's VRAM - llama-swap may have reloaded production at once for an in-flight
    request (the plan).  Loaded: stop once more; still loaded: the host is AWAY with the reason."""
    return ("# llama-swap may have reloaded production for an in-flight request: GPU 1's VRAM, right\n"
            "# before the step; back: stop once more; still there: AWAY with the reason\n"
            "p40_gpu1_used() {\n"
            "  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | head -1 | tr -d ' '\n"
            "}\n"
            "used=$(p40_gpu1_used)\n"
            "case \"$used\" in ''|*[!0-9]*) used=0;; esac\n"
            "if [ \"$used\" -gt 1024 ]; then\n"
            '  echo "GPU 1 shows ${used} MiB used - production was likely reloaded (an in-flight request); stopping it once more"\n'
            "  p40_stop || true\n"
            "  used=$(p40_gpu1_used)\n"
            "  case \"$used\" in ''|*[!0-9]*) used=0;; esac\n"
            "  if [ \"$used\" -gt 1024 ]; then\n"
            '    echo "AWAY: GPU 1 still shows ${used} MiB after one more stop - production Qwen4 will not stay off the cards"\n'
            f"    exit {AWAY_RC}\n"
            "  fi\n"
            "fi\n")


def _vram_block(host: str = "") -> str:
    """The cards are the gate's now: a process holding most of a card's VRAM is a fail-fast, naming it (the
    plan; served_smoke.py already NOTEs it - the gate does not merely note it).  nvidia-smi where there is one,
    rocm-smi on the AMD box; neither here is a NOTE, not a verdict."""
    return ("# the cards are the gate's now: another process holding most of a card's VRAM fails the step,\n"
            "# naming it (served_smoke.py already NOTEs it; the gate fails fast)\n"
            "if ! command -v nvidia-smi >/dev/null 2>&1 && ! command -v rocm-smi >/dev/null 2>&1; then\n"
            '  echo "NOTE: no nvidia-smi/rocm-smi here: the VRAM check could not run"\n'
            "fi\n"
            "gate_vram_held() {\n"
            "  if command -v nvidia-smi >/dev/null 2>&1; then\n"
            "    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits"
            + (" -i 1" if host == "paul" else "") + " 2>/dev/null |\n"   # Paul: GPU 1 only - GPU 0 is his own
            "      awk -F', *' '$2+0 > ($3+0)/2 { print \"GPU \" $1 \": \" $2 \" MiB used of \" $3 \" MiB\" }'\n"
            "  elif command -v rocm-smi >/dev/null 2>&1; then\n"
            "    rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F', *' '\n"
            "      NR==1 { for (i = 1; i <= NF; i++) { if ($i ~ /Used/ && $i ~ /Memory/) used = i; else if ($i ~ /Memory/) tot = i }; next }\n"
            "      tot && used && $(used)+0 > $(tot)+0/2 { print \"GPU \" $1 \": \" $(used) \" MiB used of \" $(tot) \" MiB\" }'\n"
            "  fi\n"
            "}\n"
            "held=$(gate_vram_held)\n"
            'if [ -n "$held" ]; then\n'
            '  echo "the cards are not clear: another process holds most of a card\'s VRAM:"\n'
            '  echo "$held"\n'
            "  if command -v nvidia-smi >/dev/null 2>&1; then\n"
            "    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true\n"
            "  else\n"
            "    rocm-smi --showpidgpus 2>/dev/null | head -20 || true\n"
            "  fi\n"
            "  exit 1\n"
            "fi\n")


def _step_update(ref: str, beta: str) -> str:
    """The stock install/update: a missing beta install is cloned and set up (the README's clone line, then the
    setup at the ref with the recommended answers, --no-start so the gate owns the server's lifecycle); an existing
    one takes the stock update (./saguaro.sh --update --ref: the ref checked out, then the engines of EVERY installed
    config whose source changed rebuilt - not the last setup's model alone, 1.3.3-rc1's gate on the Mac)."""
    return f"""set -e
BETA={beta}
if [ ! -d "$BETA/.git" ]; then
  git clone {REPO_URL} "$BETA"
  cd "$BETA"
  git checkout {shlex.quote(ref)}
  ./saguaro.sh --yes --no-start
  exit 0
fi
cd "$BETA"
git fetch origin --tags
./saguaro.sh --update --ref {shlex.quote(ref)}
"""


def _step_build_log(beta: str) -> str:
    """The build log clean: the setup's whole output (maya-setup.log) carries no stop marker ([X]), and the compile
    logs (build-engine.log, build-vision.log - rewritten by every compile step) no error line.  A missing log is
    clean: nothing was compiled this run."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
rc=0
if [ -f maya-setup.log ] && grep -q '\\[X\\]' maya-setup.log; then
  echo "maya-setup.log: the setup stopped:"
  grep -n '\\[X\\]' maya-setup.log | tail -3
  rc=1
fi
for lg in build-engine.log build-vision.log; do
  if [ -f "$lg" ] && grep -qE '(^| )error:|FAILED:|ninja: build stopped' "$lg"; then
    echo "$lg: the compile stopped:"
    grep -nE '(^| )error:|FAILED:|ninja: build stopped' "$lg" | tail -3
    rc=1
  fi
done
exit $rc
"""


def _step_report(beta: str) -> str:
    return f"""BETA={beta}
cd "$BETA" || exit 1
./saguaro.sh --report || exit 1
test -f saguaro-report.txt || {{ echo "saguaro-report.txt was not written"; exit 1; }}
"""


def _config_pick(a) -> str:
    """The CFG block shared by the steps that run against the install's own server (monitor, page): the config
    named with --config when there is one (and it must exist), else the beta install's most recently used config -
    listed by the install's own tools/config_names.py (the house idiom of the page step's browser gate), so the
    sidecars beside a config are never taken for one (its conversation labels - 1.3.5's <config>.conv-sessions.json -
    or a bench result: the list skips them by name and by content).  No config means the install is not set up,
    and the step says so."""
    cfg = shlex.quote(a.config) if a.config else ""
    return (f'if [ ! -f {cfg} ]; then echo "the config {a.config} is not on the host"; exit 1; fi\n'
            f'CFG={cfg}\n' if a.config else
            'CFG=$("$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); import config_names; '
            'ps = config_names.list_configs("."); '
            'print(max(ps, key=lambda p: p.stat().st_mtime) if ps else "")\' 2>/dev/null)\n'
            'if [ -z "$CFG" ]; then echo "no run config in $BETA: the beta install is not set '
            'up"; exit 1; fi\n')


def _server_up(a) -> str:
    """The PORT/start block shared by those steps: the config's port (8080 when the config does not say), and -
    when the server is not already answering on it - the stock start in its own process group (setsid where it
    exists; macOS has no setsid(1), so there the install's own python does os.setsid() and execs the stock start -
    1.3.5-rc4's Mac gate: a start that was no group of its own survived `kill -- -pid` and kept :8091), waited
    for until /health answers or $started dies, the wait a.start_timeout seconds long.  After it, $started names
    the process the step started ('' when the server was already up) and $PORT the port - _server_down stops it."""
    waits = max(1, a.start_timeout // 2)
    return f"""PORT=$("$BETA/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))' "$CFG" 2>/dev/null)
[ -n "$PORT" ] || PORT=8080
started=''
if ! curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
  echo "the install's server is not answering on its port $PORT: starting it (the stock start)"
  if command -v setsid >/dev/null 2>&1; then
    setsid nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &   # own process group: the stop takes the server too
  else
    # macOS has no setsid(1): the install's own python makes the child its own session and group leader (os.setsid)
    # and execs the stock start - $! is then the group's leader, as on the setsid path
    "$BETA/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &
  fi
  started=$!
  up=''
  for _ in $(seq 1 {waits}); do
    if curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then up=1; break; fi
    if ! kill -0 "$started" 2>/dev/null; then
      echo "the start ended; saguaro-gate-server.log:"
      tail -5 saguaro-gate-server.log
      exit 1
    fi
    sleep 2
  done
  if [ -z "$up" ]; then
    echo "the server did not come up in {a.start_timeout} s; saguaro-gate-server.log:"
    tail -5 saguaro-gate-server.log
    kill -- -"$started" 2>/dev/null; sleep 5; kill -9 -- -"$started" 2>/dev/null   # (an error page outlives a plain TERM of the wrapper)
{_port_free()}    exit 1
  fi
fi
"""


def _port_free() -> str:
    """The port check after the group stop (1.3.6: the Mac rc4 gate's stop left its server on :8091 - macOS has no
    setsid(1), so the start was no group of its own and `kill -- -pid` missed it): whatever still holds the port
    is named (ps) and killed, TERM then -9.  A host without lsof skips the check."""
    return """holders=$(command -v lsof >/dev/null 2>&1 && lsof -ti ":$PORT" 2>/dev/null)
if [ -n "$holders" ]; then
  echo "the port $PORT is still held after the stop - what holds it:"
  for pid in $holders; do ps -p "$pid" -o pid=,command= 2>/dev/null || echo "  pid $pid (already gone)"; done
  kill $holders 2>/dev/null
  sleep 3
  holders=$(lsof -ti ":$PORT" 2>/dev/null)
  if [ -n "$holders" ]; then
    echo "still held after the TERM - KILL:"
    for pid in $holders; do ps -p "$pid" -o pid=,command= 2>/dev/null || echo "  pid $pid (already gone)"; done
    kill -9 $holders 2>/dev/null
  fi
fi
"""


def _server_down() -> str:
    """The stop block for what _server_up started: SIGTERM, a moment, then -9, then the port verified free
    (_port_free names and kills whatever still holds it) - only when the step started it (a server that was
    already up, a service of the install, is never touched)."""
    return """if [ -n "$started" ]; then
  kill -- -"$started" 2>/dev/null
  sleep 5
  kill -9 -- -"$started" 2>/dev/null
""" + _port_free() + """fi
"""


def _step_monitor(beta: str, a) -> str:
    """The CLI: ./saguaro.sh monitor --once against the install's own server.  When the server is not already up
    on the config's port, the step starts it with the stock start (and stops it again when it started it); a host
    whose install runs as a service is monitored as it is."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}{_server_up(a)}echo "the CLI: ./saguaro.sh monitor --once (the install's own port $PORT)"
./saguaro.sh monitor --once --config "$CFG"
rc=$?
{_server_down()}exit $rc
"""


def _step_page(beta: str, a) -> str:
    """The web app, headless (t3): tools/page_check.py against the install's own server - it loads every page the
    server serves (the chat, the Models, Monitor and Settings views) in headless chromium and fails on any console
    error or failed request, naming the first line.  A host with no browser (the Mac) prints SKIP and passes: the
    browser check runs BEFORE the server start, so a host that cannot check never pays for a model load.  The
    server itself is the install's own, started and stopped as the monitor step does (_server_up/_server_down);
    a loaded model is the check's precondition - while it loads every page answers with the loading screen, which
    passes, so the step is run against the install the monitor step just monitored."""
    browser_gate = ('if ! "$BETA/.venv/bin/python" -c \'import sys; sys.path.insert(0, "tools"); '
                    'import page_check; sys.exit(0 if page_check.find_browser() else 1)\' 2>/dev/null; then\n'
                    '  echo "SKIP page: no chromium/chromium-browser/google-chrome on this host - the pages were '
                    'not loaded; open the install\'s page by hand"\n'
                    '  exit 0\n'
                    'fi\n')
    return f"""BETA={beta}
cd "$BETA" || exit 1
{browser_gate}{_config_pick(a)}{_server_up(a)}echo "the pages: tools/page_check.py against the install's own server (its port $PORT)"
"$BETA/.venv/bin/python" tools/page_check.py "http://127.0.0.1:$PORT"
rc=$?
{_server_down()}exit $rc
"""


def _step_served_smoke(beta: str, a) -> str:
    """answer / stream / thinking / tool / parallel / drafting (tools/qwen4/served_smoke.py's items): the install's
    own run config, copied by the tool with only its port, log and saved conversations moved, served by the install's
    own server.py (--root) on the gate's own port."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}.venv/bin/python tools/qwen4/served_smoke.py --config "$CFG" --root "$BETA" --port {a.port}
"""


def _step_restart_saves(beta: str, a) -> str:
    """A restart with saves: tools/qwen4/vision_smoke.py --saves on the install's own config - a picture
    conversation, the server restarted, the follow-up read back from disk (and the picture items)."""
    return f"""BETA={beta}
cd "$BETA" || exit 1
{_config_pick(a)}.venv/bin/python tools/qwen4/vision_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --saves
"""


def _step_load(beta: str, a) -> str:
    """The short load run, for the engines that changed (--load): tools/parity_load.py --steady-s <n>."""
    return f"""cd {beta} || exit 1
if [ ! -f tools/parity_load.py ]; then echo "SKIP load: tools/parity_load.py is not in this tree"; exit 0; fi
.venv/bin/python tools/parity_load.py --steady-s {a.steady_s}
"""


# ------------------------------------------------------------------------------------------------ the record
def jsonl_path(a) -> Path:
    return Path(a.jsonl) if a.jsonl else ROOT / GATE_JSONL


def record(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def load_rows(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def latest_by_host(rows: list, ref: str | None = None) -> dict:
    """(ref, host) -> the newest recorded row (a host run twice: the last run is the table's row)."""
    out = {}
    for r in rows:
        if ref is not None and r.get("ref") != ref:
            continue
        key = (r.get("ref"), r.get("host"))
        if key not in out or str(r.get("ts", "")) >= str(out[key].get("ts", "")):
            out[key] = r
    return out


def gate_verdict(verdicts: dict) -> str:
    """PASS when every host is PASS or AWAY and at least one PASSed: a FAIL or a host with no recorded run is a
    FAIL (a reachable host that was not run is a FAIL, not an AWAY), and a release needs basic checks that ran."""
    if not any(v == "PASS" for v in verdicts.values()):
        return "FAIL"
    for host in HOSTS:
        if verdicts.get(host) not in ("PASS", "AWAY"):
            return "FAIL"
    return "PASS"


def table_text(ref: str | None, rows: list) -> str:
    """The recorded table: one block per ref (or the one named), a line per host, and the gate's verdict."""
    latest = latest_by_host(rows, ref)
    refs = sorted({r.get("ref") for r in rows if ref is None or r.get("ref") == ref})
    lines = []
    for r in refs:
        lines.append(f"the release gate: {r}")
        verdicts = {}
        for host in HOSTS:
            row = latest.get((r, host))
            if row is None:
                verdicts[host] = "NOT RUN"
                why = "no gate run recorded - a reachable host that was not run is a FAIL, not an AWAY"
            elif row.get("verdict") == "PASS":
                verdicts[host] = "PASS"
                why = " ".join(row.get("steps") or ())
            elif row.get("verdict") == "AWAY":
                verdicts[host] = "AWAY"
                why = row.get("reason") or "(no reason recorded)"
            else:
                verdicts[host] = "FAIL"
                why = row.get("reason") or " ".join(k for k, v in (row.get("steps") or {}).items() if v == "FAIL")
            lines.append(f"  {host:<9} {verdicts[host]:<7} {why}")
        verdict = gate_verdict(verdicts)
        counts = " ".join(f"{w}: {sum(1 for v in verdicts.values() if v == w)}"
                          for w in ("PASS", "FAIL", "AWAY", "NOT RUN"))
        lines.append(f"  gate: {verdict} ({counts})")
    if not lines:
        lines.append("no gate runs recorded yet")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ the release
def release_plan(ref: str, latest: dict) -> tuple:
    """(ok, lines): the release commands for the rc - printed ONLY when the rc passed on every host that was
    available to run it (every host PASS or AWAY with its reason, at least one PASS); otherwise the refusal says
    why.  Pure: the lines are the commands and the release notes' check line (which hosts the rc passed on)."""
    m = RC_TAG.match(ref or "")
    if not m:
        return False, [f"refused: {ref} is not a prerelease tag (vX.Y.Z-rcN).",
                       "The first rule: every release - hotfixes included - starts as a PRERELEASE: tag the "
                       "candidate vX.Y.Z-rcN (VERSION X.Y.Z-rcN), gh release create --prerelease, run the gate on "
                       "it (tools/release_gate.py <host> <ref> on every test host); only after the gate passes is "
                       "the SAME commit tagged vX.Y.Z (VERSION bump commit only) and released."]
    version = m.group(1)
    bad, away, passed = [], [], []
    for host, info in HOSTS.items():
        row = latest.get((ref, host))
        if row is None:
            bad.append(f"{host}: no gate run recorded - a reachable host that was not run is a FAIL, not an AWAY")
        elif row.get("verdict") == "FAIL":
            bad.append(f"{host}: FAIL ({row.get('reason') or 'the steps failed'})")
        elif row.get("verdict") == "AWAY":
            away.append(f"{info['said']} AWAY ({row.get('reason') or 'no reason recorded'})")
        elif row.get("verdict") == "PASS":
            passed.append(info["note"])
        else:
            bad.append(f"{host}: an unreadable gate row (verdict {row.get('verdict')!r})")
    if bad:
        return False, [f"refused: the rc {ref} has no passing gate table:", *bad,
                       "run the gate on every host (or record an AWAY with its reason: --away), then ask again."]
    if not passed:
        return False, [f"refused: no test host ran the rc {ref} - every host is AWAY. A release needs basic "
                       "checks that ran; bring a host back and run the gate on it."]
    check = (f"Checked as prerelease {ref}, a stock install on every test host: {', '.join(passed)} - all PASS."
             if not away else
             f"Checked as prerelease {ref}, a stock install on the test hosts that were available: "
             f"{', '.join(passed)} - all PASS; " + "; ".join(away) + ".")
    verdicts = ", ".join(f"{HOSTS[h]['said']} {latest[(ref, h)].get('verdict', '?')}" for h in HOSTS)
    return True, [f"the rc passed: {ref} ({verdicts})",
                  "the release commands (the rc's commit, a VERSION bump commit only, then the tag and the "
                  "release):",
                  "",
                  f"  git checkout {ref}        # the rc's commit - the code the gate passed",
                  f"  echo {version} > VERSION",
                  f"  git commit -am \"Saguaro {version}\"",
                  f"  git tag v{version}",
                  f"  git push origin v{version}         # (and the branch the rc was cut from)",
                  f"  gh release create v{version} --title \"Saguaro {version}\" --notes-file <the release notes>",
                  "",
                  "the release notes' check line (which hosts the rc passed on):",
                  "",
                  f"  {check}",
                  "",
                  "after the release: update production with the same stock commands (docs/RELEASE-CHECKS.md); "
                  "the rc stays offered to beta-channel installs only."]


# ------------------------------------------------------------------------------------------------ the run
def remote_shell(host: str) -> list:
    """The host's shell for a step: `bash -s`, or as the host's run_as user (`sudo -n -u USER -H bash -s`) where the
    installs belong to a service user (Paul's box: llm - as the login user the build's configure is refused)."""
    user = HOSTS.get(host, {}).get("run_as")
    return ["sudo", "-n", "-u", user, "-H", "bash", "-s"] if user else ["bash", "-s"]


def ssh_run(host: str, script: str) -> tuple:
    """One step over ssh: the script on stdin, the host's shell (remote_shell).  The only function that touches ssh -
    the tests never call it.  Returns (exit code, output); ssh's own errors come back as 255."""
    import socket
    here = host == socket.gethostname().split(".")[0]   # (the gate on its own host: no ssh to itself)
    p = subprocess.run((remote_shell(host) if here else ["ssh", "-o", "ConnectTimeout=10", host, *remote_shell(host)]),
                       input=script, text=True, capture_output=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_host(host: str, ref: str, a, path: Path) -> int:
    """The host's run: each step over ssh until one FAILs (its output's tail is the reason); an unreachable host
    (ssh's own error, 255) is recorded AWAY, not FAIL; a step's own AWAY (its exit 254, the plan's GPU-1 reload
    that will not stay off) is recorded AWAY with the script's reason.  Around Paul's box's model steps the
    agents are held with /tmp/paul.hold on mangonel (the plan: the agents that manage it run there).  Returns
    the exit code."""
    steps = steps_for(host, ref, a)
    results, failed, tail = {}, None, ""
    for name, script in steps:
        print(f"--- {name} ({host}: {ref}) ---", flush=True)
        hold = PAUL_HOLD if (host == "paul" and name in MODEL_STEPS) else None
        if hold:
            rc_h, out_h = ssh_run(hold[0], f"touch {hold[1]}")
            if rc_h != 0:
                print(f"NOTE: could not hold the agents ({hold[1]} on {hold[0]}): {out_h.strip()}")
        try:
            rc, out = ssh_run(host, script)
        finally:
            if hold:
                ssh_run(hold[0], f"rm -f {hold[1]}")
        if rc == AWAY_RC:
            why = out.strip().splitlines()[-1] if out.strip() else "the step refused to run here"
            record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "AWAY",
                          "reason": why, "steps": results})
            print(f"AWAY {host}: {why}")
            return 2
        if rc == 255:
            why = out.strip().splitlines()[-1] if out.strip() else "ssh could not reach the host"
            record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "AWAY",
                          "reason": f"unreachable: {why}", "steps": results})
            print(f"AWAY {host}: unreachable ({why})")
            return 2
        results[name] = "PASS" if rc == 0 else "FAIL"
        if rc != 0:
            failed, tail = name, out
            print(f"FAIL {name} (exit {rc}):")
            print("\n".join(out.strip().splitlines()[-8:]))
            break
        print(f"PASS {name}", flush=True)
    if failed:
        lines = tail.strip().splitlines()
        record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "FAIL",
                      "reason": failed + (f": {lines[-1]}" if lines else ""),
                      "steps": results})
        return 1
    record(path, {"ts": now(), "ref": ref, "host": host, "verdict": "PASS", "reason": "", "steps": results})
    print(f"PASS {host}: the gate's steps all passed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", nargs="?", help="the test host: " + ", ".join(HOSTS))
    ap.add_argument("ref", nargs="?", help="the candidate: an rc tag (vX.Y.Z-rcN), a branch or a commit")
    ap.add_argument("--dry-run", action="store_true", help="print the host's step commands, run nothing")
    ap.add_argument("--away", default=None, metavar="REASON",
                    help="record the host AWAY with the reason (unreachable, on hold by its owner, hardware down), "
                         "run nothing")
    ap.add_argument("--table", action="store_true", help="the recorded PASS / FAIL / AWAY table (all refs, or the "
                                                         "ref given)")
    ap.add_argument("--release", default=None, metavar="REF",
                    help="the release commands for the rc REF - refused unless its gate table passed")
    ap.add_argument("--beta", default=BETA_DEFAULT, help=f"the beta install on the host (default {BETA_DEFAULT}; "
                                                         "never the production install)")
    ap.add_argument("--gguf", default=None, help="(ignored since 1.3.3: the steps run the install's own config)")
    ap.add_argument("--exe", default=None, help="the engine binary (served_smoke / saves_check's --exe; their "
                                                "default when not given)")
    ap.add_argument("--port", type=int, default=8091, help="the gate's own port for the smoke and saves servers "
                                                            "(never production's)")
    ap.add_argument("--gpu", default="0", help="the card(s) the checks run on (as the tools take them)")
    ap.add_argument("--mtp", default="3", help="drafting: 3 (the model file's MTP block) or an MTP GGUF's path; "
                                                 "'none' skips the drafting item")
    ap.add_argument("--split-gpus", type=int, default=0, help="N: the layers split over the first N --gpu cards")
    ap.add_argument("--engine-args", default="", help="more engine args for the smoke / saves servers")
    ap.add_argument("--ctx", type=int, default=16384, help="the checks' context")
    ap.add_argument("--config", default=None, help="the beta install's run config (default: its most recently "
                                                   "used saguaro-*.json)")
    ap.add_argument("--load", action="store_true", help="the short load run, for the engines that changed "
                                                        "(tools/parity_load.py)")
    ap.add_argument("--steady-s", type=int, default=120, help="--load's steady window (seconds)")
    ap.add_argument("--saves-items", default="disk", help="the restart-saves step's items (saves_check.py)")
    ap.add_argument("--start-timeout", type=int, default=600, help="the monitor step's wait for the install's "
                                                                     "server to come up (seconds)")
    ap.add_argument("--metrics-url", default=None, metavar="URL",
                    help="the production server's /metrics URL for the in-flight wait (plan gate-inflight-check; "
                         "default: mangonel " + MANGONEL_METRICS + " via llama-swap, mortar " + MORTAR_METRICS +
                         ", Paul's box his server's own port read from the production config)")
    ap.add_argument("--key-file", default=None, metavar="F",
                    help="a file holding the production server's API key (the gate's key handling for the "
                         "in-flight wait's /metrics reads: sent as x-api-key, never printed, never written to "
                         "the host; --dry-run prints it masked)")
    ap.add_argument("--jsonl", default=None, help=f"the gate's record (default {GATE_JSONL})")
    a = ap.parse_args(argv)

    if a.release:
        if a.host or a.table:
            ap.error("--release takes only the ref")
        ok, lines = release_plan(a.release, latest_by_host(load_rows(jsonl_path(a)), a.release))
        print("\n".join(lines))
        return 0 if ok else 2
    if a.table:
        if a.host and a.ref:
            ap.error("--table takes only a ref")
        print(table_text(a.ref or a.host, load_rows(jsonl_path(a))))
        return 0
    if not a.host or not a.ref:
        ap.error("give <host> <ref> (or --table [ref] / --release <ref>)")
    if a.host not in HOSTS:
        print(f"unknown host {a.host!r}: the gate's hosts are " + ", ".join(HOSTS))
        return 2
    beta = a.beta.rstrip("/") or "/"
    if beta == PRODUCTION or Path(beta).name == "saguaro":
        print(f"refused: {a.beta} is the production install - the gate only ever touches the beta install "
              f"({BETA_DEFAULT}) and its own ports")
        return 2
    a.beta = beta
    a.prod_key = ""
    if a.key_file:
        try:
            a.prod_key = Path(a.key_file).read_text(encoding="utf-8-sig").strip()
        except OSError as e:
            print(f"cannot read the key file {a.key_file}: {e.strerror or e}")
            return 2
    path = jsonl_path(a)
    if a.away is not None:
        record(path, {"ts": now(), "ref": a.ref, "host": a.host, "verdict": "AWAY", "reason": a.away, "steps": {}})
        print(f"AWAY {a.host}: {a.away} (recorded)")
        return 0
    steps = steps_for(a.host, a.ref, a)
    if a.dry_run:
        print(f"the gate on {a.host} ({HOSTS[a.host]['desc']}): {a.ref}")
        print(f"beta install: {a.beta} - the gate never writes into the production install, nor uses its ports")
        if a.host != "mac":
            print("around the model steps (served-smoke, monitor, page, restart-saves, load): the cards are claimed "
                  f"(a CLAIM line in the host's {STATUS_FILE}, removed after), production is stopped once its own "
                  "/metrics says nothing is in flight (live.active / live.queued at 0 / 0 - up to "
                  f"{INFLIGHT_MIN} min after the hold, then AWAY, never a stop that cuts an answer; the log quiet "
                  "check is the fallback when /metrics does not answer - plan gate-inflight-check): "
                  "mangonel: llama-swap, read through its /upstream/<model id>/metrics; mortar: the saguaro "
                  "service, only if it was active; Paul's box: ONLY its production Qwen4 server process, read "
                  "through its server's own port) and ALWAYS restored; a card whose VRAM another process holds "
                  "mostly is a FAIL naming it")
        if a.host == "paul":
            print("Paul's box's agents are held for its model steps: /tmp/paul.hold on mangonel, "
                  "touched and removed around each of them")
        for name, script in steps:
            print(f"\n--- {name} ---   (ssh {a.host} {' '.join(remote_shell(a.host))})")
            print(_mask_key(script, a).rstrip("\n"))
        return 0
    # the non-Linux stubs pre-check (the module docstring): on this checkout, before any host is touched - a
    # tree whose non-Linux stubs drifted from its Linux definitions cannot build on the Mac, and the gate does
    # not deploy it to find that out there.  (The check SKIPs - exit 0 - on a box with no C++ compiler.)
    print("--- stubs (local: tools/check_non_linux.py on this checkout) ---", flush=True)
    check = subprocess.run([sys.executable, str(ROOT / "tools" / "check_non_linux.py")],
                           capture_output=True, text=True)
    print((check.stdout or "") + (check.stderr or ""), end="")
    if check.returncode != 0:
        print(f"refused: the non-Linux stubs check failed on this checkout - the Mac build breaks where its "
              f"non-Linux stubs drifted from the Linux definitions (12-05, numa_bind); fix it before the gate "
              f"deploys {a.ref}")
        return 2
    return run_host(a.host, a.ref, a, path)


def _mask_key(script: str, a) -> str:
    """--dry-run's printout with the production key masked: the key file's content is read here and embedded
    in the step's script (it travels over ssh's stdin, never printed, never written to the host) - --dry-run
    must not be the one place it leaks."""
    key = getattr(a, "prod_key", "")
    if key:
        script = script.replace(f"GATE_KEY={shlex.quote(key)}", "GATE_KEY='***'")
    return script


if __name__ == "__main__":
    sys.exit(main())