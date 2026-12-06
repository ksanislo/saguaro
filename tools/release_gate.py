"""tools/release_gate.py - the deployment gate (docs/RELEASE-CHECKS.md): a real stock deployment of the candidate
on the four test hosts before any release.  Every release - hotfixes included - starts as a prerelease
(vX.Y.Z-rcN, VERSION X.Y.Z-rcN, `gh release create --prerelease`); this tool deploys it with the STOCK commands
into the beta install (/opt/llm/saguaro-beta - a second install beside production, which the gate never touches,
nor its ports), runs the gate's per-host steps over ssh, and records a PASS / FAIL / AWAY table.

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
install as --beta, an unreachable host, the non-Linux stubs pre-check refusing the checkout, or --release refused).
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


# ------------------------------------------------------------------------------------------------ the steps
def steps_for(host: str, ref: str, a) -> list:
    """(name, shell script) per step, in the order the gate runs them - the pure command generation the tests pin.
    Every script stays inside the beta install (a.beta) and on the gate's own ports: production and its ports are
    never named.  A step's exit code is its verdict."""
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
    return steps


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
    named with --config when there is one (and it must exist), else the beta install's most recently used
    saguaro-*.json - no config means the install is not set up, and the step says so."""
    cfg = shlex.quote(a.config) if a.config else ""
    return (f'if [ ! -f {cfg} ]; then echo "the config {a.config} is not on the host"; exit 1; fi\n'
            f'CFG={cfg}\n' if a.config else
            'CFG=$(ls -t "$BETA"/saguaro-*.json 2>/dev/null | grep -v "/saguaro-bench.json$" | head -1)\n'
            'if [ -z "$CFG" ]; then echo "no run config (saguaro-*.json) in $BETA: the beta install is not set '
            'up"; exit 1; fi\n')


def _server_up(a) -> str:
    """The PORT/start block shared by those steps: the config's port (8080 when the config does not say), and -
    when the server is not already answering on it - the stock start (nohup ./saguaro.sh --config), waited for
    until /health answers or $started dies, the wait a.start_timeout seconds long.  After it, $started names the
    process the step started ('' when the server was already up) and $PORT the port - _server_down stops it."""
    waits = max(1, a.start_timeout // 2)
    return f"""PORT=$("$BETA/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))' "$CFG" 2>/dev/null)
[ -n "$PORT" ] || PORT=8080
started=''
if ! curl -fsS -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
  echo "the install's server is not answering on its port $PORT: starting it (the stock start)"
  nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &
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
    kill "$started" 2>/dev/null
    exit 1
  fi
fi
"""


def _server_down() -> str:
    """The stop block for what _server_up started: SIGTERM, a moment, then -9 - only when the step started it
    (a server that was already up, a service of the install, is never touched)."""
    return """if [ -n "$started" ]; then
  kill "$started" 2>/dev/null
  sleep 5
  kill -0 "$started" 2>/dev/null && kill -9 "$started" 2>/dev/null
fi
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
    (ssh's own error, 255) is recorded AWAY, not FAIL.  Returns the exit code."""
    steps = steps_for(host, ref, a)
    results, failed, tail = {}, None, ""
    for name, script in steps:
        print(f"--- {name} ({host}: {ref}) ---", flush=True)
        rc, out = ssh_run(host, script)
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
    path = jsonl_path(a)
    if a.away is not None:
        record(path, {"ts": now(), "ref": a.ref, "host": a.host, "verdict": "AWAY", "reason": a.away, "steps": {}})
        print(f"AWAY {a.host}: {a.away} (recorded)")
        return 0
    steps = steps_for(a.host, a.ref, a)
    if a.dry_run:
        print(f"the gate on {a.host} ({HOSTS[a.host]['desc']}): {a.ref}")
        print(f"beta install: {a.beta} - production and its ports are never touched")
        for name, script in steps:
            print(f"\n--- {name} ---   (ssh {a.host} {' '.join(remote_shell(a.host))})")
            print(script.rstrip("\n"))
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


if __name__ == "__main__":
    sys.exit(main())