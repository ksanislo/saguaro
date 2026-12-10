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
paul (Tesla P40, sm_61, CUDA 12 - the toolkit that broke 1.2.14's build), mac (Apple Silicon, Metal), win (the
Windows 11 VM on mortar - the Windows source builds' host, no GPU passthrough yet).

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

The win host (the Windows 11 VM on mortar) has no GPU passthrough yet, so its steps are the ones that hold
without a card - the steps the 1.3.5 Windows source builds never had a gate over (a tester's RTX 3070 found the
probe PATH, the reserve and the sm_86 arch bugs; docs/TROUBLESHOOTING.md carries all three).  In order:
  update        the stock install/update: clone when missing, fetch, checkout <ref>; an existing install also takes
                the stock update (saguaro.py --update --ref <ref>: every installed config's changed engines rebuilt)
  check         the stock PC check (saguaro.py --check - what START-SAGUARO.bat --check runs; the .bat itself is
                not: its `if errorlevel 1 pause` hangs an unattended run and masks the exit code behind it), with
                the card rules faked: a stand-in nvidia-smi.exe (the tester's RTX 3070: 8 GB, cc 8.6, a CUDA 13-era
                driver) compiled with the .NET Framework's own csc.exe and put at the front of PATH - the VM has no
                card, so nvidia-smi does not answer, and the check would refuse a PC with none
  setup         the stock setup up to the engine build (saguaro.py --setup --model qwen4 --yes --no-start
                --cuda-arch <n>): the card rules faked as above, --cuda-arch names the build's architectures (the
                tester's 3070's, 86, by default), and --yes takes the model download's no - the setup stops at
                "Nothing was downloaded" with the engine built.  The step then holds it to the build: the engine
                exe is there and its stamp (build/MAYA-BUILD.json) carries every architecture asked for
  build-log     the build/setup logs carry no stop ([X]) or error line - and no compiler warning line either
                (MSVC's "warning Cxxxx", clang's / nvcc's "warning: "; CMake's own "Warning:" is not one): the
                Windows builds have never been gated, and a build that warns is a FAIL here
  probe         the engine's DLL path: build/qfn/saguaro-qfn.exe --version (the engine's own word, before any GPU
                is touched) with the stamp's lib_dirs first on the search path - the rule the setup's probe runs
                under.  The tester's 0xC0000135 (a DLL not found: CUDA installed in the same session, its folder
                not on the console's PATH) fails this step with the code decoded
  update-running the stock update replacing a running engine: the engine file is held with a handle that carries
                exactly the lock a running .exe does (a write-open refused, a rename allowed - no process runs the
                engine, which would need a GPU, a model and a server), the stamp's src staled and an engine source
                touched so the update must rebuild it and its link must reach the held file, and saguaro.py
                --update --config <the gate's own config> must replace the held engine through the file-in-use rule
                (the one from before aside as <exe>.update-running) and exit 0 - a ref without the rule fails here
                (the link cannot write the held file; the update rolls back)
  served-smoke, monitor, page, restart-saves, load
                the model steps - the same steps the Linux hosts run, with the install's own commands - SKIP
                (and pass) while nvidia-smi does not answer: they apply once the VM gets a GPU.  Each prints its
                SKIP line before anything else, so a cardless VM never pays for a model load

The gate passes when the rc passed on EVERY host that is available to run it: the table records each host as
PASS / FAIL / AWAY with the reason (unreachable, on hold by its owner, hardware down).  A reachable host that was
not run is a FAIL, not AWAY - --release refuses while any host has no recorded run - and at least one host must
have PASSed: a release needs basic checks that ran.  The release notes' check line (printed with the release
commands) lists which hosts the rc passed on.

The beta install is set up once with the stock commands (its model, its own port, beside production); the gate
updates its code and runs the checks.  The served-smoke and restart-saves steps run the install's own run config
(--config, or its most recently used saguaro-*.json) on the gate's own port.

Exit code: 0 a PASS or a recorded AWAY, 1 a FAIL, 2 nothing ran (unknown host, the production
install as --beta, an unreachable host, or --release refused).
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
    "win": {"desc": "Windows 11 VM on mortar (no GPU passthrough yet): the Windows source builds' host",
            "note": "mortar win11 VM (Windows source build)", "said": "the Windows VM"},
}


# ------------------------------------------------------------------------------------------------ the steps
def steps_for(host: str, ref: str, a) -> list:
    """(name, shell script) per step, in the order the gate runs them - the pure command generation the tests pin.
    Every script stays inside the beta install (a.beta) and on the gate's own ports: production and its ports are
    never named.  A step's exit code is its verdict.  The win host's steps are PowerShell (the VM's shell over
    ssh); the others are bash."""
    if host == "win":
        return steps_for_win(ref, a)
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


# ----------------------------------------------------------------- the Windows host (the win11 VM on mortar)
#
# The VM has no GPU passthrough yet, so these are the steps that hold without a card: the stock PC check, the
# stock setup up to the engine build (the card rules faked - a stand-in nvidia-smi saying the tester's RTX 3070 -
# and --cuda-arch naming the build's architectures), the build log (its warnings included: the Windows builds
# have never been gated), the engine's DLL path (the tester's 0xC0000135), and the stock update replacing a
# running engine file.  The model steps (served-smoke, monitor, page, restart-saves, load) are the same steps the
# Linux hosts run, with the install's own commands; each SKIPs while nvidia-smi does not answer and runs once the
# VM gets a GPU.  The transport is ssh to the VM's OpenSSH server (Win11's optional feature) with PowerShell as
# the remote shell - the win2 tasks themselves left no remote mechanism in the tree (the 12-07/08 builds were
# hand runs at the VM's console), so the gate's own ssh alias mechanism is the one it reuses.
#
# The steps never run START-SAGUARO.bat: its `if errorlevel 1 pause` hangs an unattended run (pause waits for a
# keypress on the console) and it masks the exit code behind that pause - the steps run the python entry the bat
# reaches, with the bat's own .venv bootstrap.  A bare-name spawn on Windows only ever finds .exe on PATH (never
# a .bat shim), which is why the stand-in nvidia-smi is compiled to an .exe with the .NET Framework's own csc.exe
# (in-box on Windows 11) rather than dropped on PATH as a script.

def _psq(s) -> str:
    """A PowerShell single-quoted string: literal, the one escape being a doubled single quote."""
    return "'" + str(s).replace("'", "''") + "'"


def _win_venv() -> str:
    """The .venv bootstrap, START-SAGUARO.bat's own: its repair of a .venv from an earlier run that failed
    half-way (a python but no pip), its :findpy pick of a working 64-bit Python 3.10+ - the py launcher, then
    python on PATH (the probe rejects the Microsoft Store stub and a too-old one), then the per-user folders -
    and its :venv create.  Nothing is pip-installed here: saguaro.py installs what the run needs into the .venv
    itself (the bat pip-installs nothing before a run either)."""
    return """if (Test-Path ".venv\\Scripts\\python.exe") {
  # a .venv from an earlier run that failed half-way has a python but no pip: start it again (the bat's repair)
  & ".venv\\Scripts\\python.exe" -m pip --version *> $null
  if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force ".venv" }
}
if (-not (Test-Path ".venv\\Scripts\\python.exe")) {
  $pyExe = $null
  $pyPre = @()
  if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" *> $null
    if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyPre = @("-3") }
  }
  if (-not $pyExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    & python -c "import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)" *> $null
    if ($LASTEXITCODE -eq 0) { $pyExe = "python" }
  }
  if (-not $pyExe) {
    foreach ($v in "313", "312", "311", "310") {
      $cand = Join-Path $env:LOCALAPPDATA "Programs\\Python\\Python$v\\python.exe"
      if (Test-Path $cand) { $pyExe = $cand; break }
    }
  }
  if (-not $pyExe) {
    Write-Output "no 64-bit Python 3.10+ on this PC: install it (winget install -e --id Python.Python.3.12 --scope user), then run the gate again"
    exit 1
  }
  & $pyExe @($pyPre + @("-m", "venv", ".venv"))
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path ".venv\\Scripts\\python.exe")) { Write-Output "the .venv was not created"; exit 1 }
}
"""


def _win_fake_card() -> str:
    """The card rules faked: the VM has no GPU passthrough, so nvidia-smi does not answer and the check / setup
    would refuse a PC with no card.  A stand-in nvidia-smi.exe - the tester's RTX 3070 (8 GB, compute capability
    8.6, a CUDA 13-era driver: 581.80, over the 580 CUDA 13 asks) - compiled with the .NET Framework's own csc.exe
    into the install's scratch folder and put at the front of PATH, so the card rules run against that card
    exactly as they would against the tester's (the 8 GB is what drives the small-card rules, the 8.6 the arch)."""
    return """$fake = Join-Path $BETA "scratch\\gate-fake"
New-Item -ItemType Directory -Force -Path $fake | Out-Null
$csc = Join-Path $env:WINDIR "Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe"
if (-not (Test-Path $csc)) { $csc = Join-Path $env:WINDIR "Microsoft.NET\\Framework\\v4.0.30319\\csc.exe" }
if (-not (Test-Path $csc)) { Write-Output "no .NET Framework csc.exe to compile the stand-in nvidia-smi with (Windows 11 carries it in-box)"; exit 1 }
$cs = @(
  'using System;',
  'class FakeNvidiaSmi {',
  '  static void Main(string[] a) {',
  '    string s = string.Join(" ", a);',
  '    if (s.Contains("memory.used")) { Console.WriteLine("0, 0"); return; }',
  '    if (s.Contains("query-gpu")) {',
  '      if (s.Contains("display_active")) { Console.WriteLine("0, NVIDIA GeForce RTX 3070, 8192, 8.6, 581.80, 00000000:01:00.0, Disabled"); return; }',
  '      Console.WriteLine("0, NVIDIA GeForce RTX 3070, 8192, 8.6, 581.80, 00000000:01:00.0"); return;',
  '    }',
  '  }',
  '}'
)
Set-Content -Path (Join-Path $fake "FakeNvidiaSmi.cs") -Value $cs
& $csc /nologo "/out:${fake}\\nvidia-smi.exe" (Join-Path $fake "FakeNvidiaSmi.cs")
if (-not (Test-Path (Join-Path $fake "nvidia-smi.exe"))) { Write-Output "the stand-in nvidia-smi did not compile"; exit 1 }
$env:PATH = $fake + ";" + $env:PATH
"""


def _win_gpu_gate(name: str) -> str:
    """The model steps' card gate: nvidia-smi not answering (the VM has no GPU passthrough yet) is a SKIP, not a
    FAIL - the step applies once the VM gets a GPU (docs/RELEASE-CHECKS.md's browser-gate idiom: a host that
    cannot check never pays for a model load, and a SKIP is a pass, not a failed release)."""
    return f"""$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $smi) {{ Write-Output "SKIP {name}: no nvidia-smi on this host - the model steps apply once the VM has a GPU"; exit 0 }}
& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {{ Write-Output "SKIP {name}: nvidia-smi did not answer - the model steps apply once the VM has a GPU"; exit 0 }}
"""


def _win_config_pick(a) -> str:
    """The CFG block the steps that run against the install's own server share (the Linux _config_pick's shape):
    the config named with --config when there is one (and it must exist), else the beta install's most recently
    used saguaro-*.json - no config means the install is not set up, and the step says so."""
    cfg = _psq(a.config) if a.config else ""
    return (f"if (-not (Test-Path {cfg})) {{ Write-Output \"the config {a.config} is not on the host\"; exit 1 }}\n"
            f"$CFG = {cfg}\n" if a.config else
            '$CFG = (Get-ChildItem "$BETA\\saguaro-*.json" -ErrorAction SilentlyContinue |\n'
            '        Where-Object { $_.Name -ne "saguaro-bench.json" } |\n'
            '        Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName\n'
            'if (-not $CFG) { Write-Output "no run config (saguaro-*.json) in $BETA: the beta install is not set up - the setup step stops before the model download on purpose; run saguaro.py --setup --model qwen4 --download-model once, then run the gate again"; exit 1 }\n')


def _win_server_up(a) -> str:
    """The PORT/start block the monitor and page steps share (the Linux _server_up's shape): the config's port
    (8080 when the config does not say), and - when the server is not already answering on it - the stock start
    (saguaro.py --config, in its own process), waited for until /health answers or the start dies, the wait
    a.start_timeout seconds long.  After it, $started names the process the step started ($null when the server
    was already up); _win_server_down stops it.  (Windows: stopping the started saguaro.py ends its server and
    engine too - the setup's job object closes with the process, end_with_me's rule.)"""
    waits = max(1, a.start_timeout // 2)
    return f"""$PORT = & ".venv\\Scripts\\python.exe" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port", 8080))' "$CFG" 2>$null
if (-not $PORT) {{ $PORT = 8080 }}
$health = "http://127.0.0.1:$PORT/health"
$started = $null
$up = $false
curl.exe -fsS -o NUL --max-time 5 $health 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) {{ $up = $true }}
if (-not $up) {{
  Write-Output "the install's server is not answering on its port $PORT: starting it (the stock start)"
  $started = Start-Process -FilePath (Join-Path $BETA ".venv\\Scripts\\python.exe") -WorkingDirectory $BETA -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $BETA "saguaro-gate-server.log") -RedirectStandardError (Join-Path $BETA "saguaro-gate-server.err.log") -ArgumentList ('saguaro.py --config "' + $CFG + '"')
  for ($i = 0; $i -lt {waits}; $i++) {{
    curl.exe -fsS -o NUL --max-time 5 $health 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {{ $up = $true; break }}
    if (-not (Get-Process -Id $started.Id -ErrorAction SilentlyContinue)) {{
      Write-Output "the start ended; saguaro-gate-server.err.log:"
      Get-Content (Join-Path $BETA "saguaro-gate-server.err.log") -Tail 5 -ErrorAction SilentlyContinue
      exit 1
    }}
    Start-Sleep -Seconds 2
  }}
  if (-not $up) {{
    Write-Output "the server did not come up in {a.start_timeout} s; saguaro-gate-server.err.log:"
    Get-Content (Join-Path $BETA "saguaro-gate-server.err.log") -Tail 5 -ErrorAction SilentlyContinue
    Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
    exit 1
  }}
}}
"""


def _win_server_down() -> str:
    """The stop block for what _win_server_up started: terminate, a moment, then taskkill /T - only when the step
    started it (a server that was already up, a service of the install, is never touched)."""
    return """if ($started) {
  Stop-Process -Id $started.Id -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 5
  if (Get-Process -Id $started.Id -ErrorAction SilentlyContinue) { taskkill /F /T /PID $started.Id 2>$null | Out-Null }
}
"""


def steps_for_win(ref: str, a) -> list:
    """The win host's steps, in the order the gate runs them (the docstring's list)."""
    beta = a.beta.rstrip("\\").rstrip("/") or "\\"
    steps = [("update", _step_update_win(ref, beta)),
             ("check", _step_check_win(beta)),
             ("setup", _step_setup_win(beta, a)),
             ("build-log", _step_build_log_win(beta)),
             ("probe", _step_probe_win(beta)),
             ("update-running", _step_update_running_win(ref, beta)),
             ("served-smoke", _step_served_smoke_win(beta, a)),
             ("monitor", _step_monitor_win(beta, a)),
             ("page", _step_page_win(beta, a)),
             ("restart-saves", _step_restart_saves_win(beta, a))]
    if a.load:
        steps.append(("load", _step_load_win(beta, a)))
    return steps


def _step_update_win(ref: str, beta: str) -> str:
    """The stock install/update: a missing beta install is cloned (the README's clone line) and the checkout moved
    to <ref> - the setup step sets it up (its card rules are faked, which a fresh install's stock setup cannot do
    on a cardless VM); an existing one takes the stock update too (saguaro.py --update --ref: the ref checked out
    above, then every installed config's changed engines rebuilt - the Linux gate's ./saguaro.sh --update --ref)."""
    return (f"BETA={_psq(beta)}\n"
            f"$env:GATE_REF = {_psq(ref)}\n"
            + """if (-not (Test-Path (Join-Path $BETA ".git"))) {
  git clone {REPO_URL} $BETA
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Set-Location $BETA
git fetch origin --tags
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git checkout $env:GATE_REF
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (Test-Path ".venv\\Scripts\\python.exe") {
  # an existing install takes the stock update; a fresh clone has no config and no .venv yet - the setup step
  # does it (with the card rules faked)
  & ".venv\\Scripts\\python.exe" saguaro.py --update --ref $env:GATE_REF
  exit $LASTEXITCODE
}
exit 0
""".replace("{REPO_URL}", REPO_URL))


def _step_check_win(beta: str) -> str:
    """The stock PC check: saguaro.py --check - what START-SAGUARO.bat --check runs (the .bat itself is not: its
    pause hangs an unattended run and masks the exit code).  The card rules run against the stand-in nvidia-smi
    (the tester's RTX 3070): the VM has no card, so the check would otherwise refuse a PC with none."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_venv() + _win_fake_card()
            + 'Write-Output "the stock PC check (the card rules faked: a stand-in nvidia-smi saying the tester RTX 3070)"\n'
            + '& ".venv\\Scripts\\python.exe" saguaro.py --check\n'
            + "exit $LASTEXITCODE\n")


def _step_setup_win(beta: str, a) -> str:
    """The stock setup up to the engine build: --setup --model qwen4 --yes --no-start --cuda-arch <n>, the card
    rules faked as the check step's, --cuda-arch naming the build's architectures (the tester's 3070's by
    default), --yes taking the model download's no - the setup stops at "Nothing was downloaded" with the engine
    built (saguaro.py's main: a setup with no config written exits 0).  The step then holds it to the build: the
    engine exe is there, and its stamp carries every architecture asked for - the tester's sm_86 bug was an
    engine built for the wrong architecture, and the stamp is the build's own word on what it built for."""
    return (f"BETA={_psq(beta)}\n"
            f"$env:GATE_CUDA_ARCH = {_psq(a.cuda_arch)}\n"
            + "Set-Location $BETA\n"
            + _win_venv() + _win_fake_card()
            + 'Write-Output "the stock setup up to the engine build (the card rules faked; --cuda-arch '
            + str(a.cuda_arch) + ' names the build\'s architectures; the model download is left: --yes takes its no)"\n'
            + f'& ".venv\\Scripts\\python.exe" saguaro.py --setup --model qwen4 --yes --no-start --cuda-arch {_psq(a.cuda_arch)}\n'
            + "$rc = $LASTEXITCODE\n"
            + "if ($rc -ne 0) { exit $rc }\n"
            + _win_engine_check())


def _win_engine_check() -> str:
    """The setup step's hold on the build: the engine exe is there, the stamp exists, and the stamp carries every
    architecture --cuda-arch asked for (the tester's RTX 3070 found an engine built for the wrong architecture)."""
    return """$exe = "build\\qfn\\saguaro-qfn.exe"
if (-not (Test-Path $exe)) { Write-Output "the setup finished but the engine is not there ($exe)"; exit 1 }
$stamp = Get-Content "build\\MAYA-BUILD.json" -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp (build\\MAYA-BUILD.json): the engine was not compiled here"; exit 1 }
$have = @($stamp.archs | ForEach-Object { [int]$_ })
$bad = @()
foreach ($w in ($env:GATE_CUDA_ARCH -replace ';', ',' -split ',')) {
  $w = $w.Trim()
  if ($w -and $have -notcontains [int]$w) { $bad += $w }
}
if ($bad.Count -gt 0) {
  Write-Output ("the engine was not built for every architecture asked for (missing sm_" + ($bad -join ", sm_") + "; the stamp says " + ($stamp.archs -join ",") + ")")
  exit 1
}
Write-Output "the engine is built: $exe (the stamp's archs: $($stamp.archs -join ','))"
exit 0
"""


def _step_build_log_win(beta: str) -> str:
    """The build log clean - and warning-free: the setup's whole output (maya-setup.log, when the TUI wrote it)
    carries no stop marker ([X]), and the compile logs (build-engine.log, build-vision.log - rewritten by every
    compile step) no error line and no compiler warning line either.  The Windows builds have never been gated,
    and the plan names the build log's warnings: MSVC's "warning Cxxxx" and clang's / nvcc's "warning: " fail the
    step (CMake's own "CMake Warning:" is not a compiler warning and does not).  A missing log is clean: nothing
    was compiled this run."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + """$rc = 0
if (Test-Path "maya-setup.log") {
  $stopped = @(Select-String -Path "maya-setup.log" -Pattern '\\[X\\]')
  if ($stopped.Count -gt 0) {
    Write-Output "maya-setup.log: the setup stopped:"
    $stopped | Select-Object -Last 3 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
}
foreach ($lg in @("build-engine.log", "build-vision.log")) {
  if (-not (Test-Path $lg)) { continue }
  $errs = @(Select-String -Path $lg -Pattern '(^| )error:|error C[0-9]|FAILED:|ninja: build stopped')
  if ($errs.Count -gt 0) {
    Write-Output "${lg}: the compile stopped:"
    $errs | Select-Object -Last 3 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
  $warns = @(Select-String -Path $lg -Pattern 'warning C[0-9]+|warning: ' -CaseSensitive)
  if ($warns.Count -gt 0) {
    Write-Output "${lg}: $($warns.Count) warning line(s) - the gate fails a build that warns:"
    $warns | Select-Object -Last 5 | ForEach-Object { Write-Output $_.Line }
    $rc = 1
  }
}
exit $rc
""")


def _step_probe_win(beta: str) -> str:
    """The probe's DLL path: build/qfn/saguaro-qfn.exe --version (the engine's own word, answered before any GPU
    is touched) with the stamp's lib_dirs first on the search path - the rule the setup's probe runs under (the
    server's child_env rule in one helper).  The tester's RTX 3070 died here with 0xC0000135 (a DLL not found:
    CUDA installed in the same session, its folder not on the console's PATH); an engine that cannot load its
    DLLs fails this step with the code decoded."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + """$stamp = Get-Content "build\\MAYA-BUILD.json" -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp (build\\MAYA-BUILD.json): the setup step builds the engine"; exit 1 }
foreach ($d in @($stamp.lib_dirs)) {
  if ($d -and (Test-Path $d)) { $env:PATH = $d + ";" + $env:PATH }
}
Write-Output ("the engine's probe: build\\qfn\\saguaro-qfn.exe --version (the stamp's lib_dirs first on PATH: " + (@($stamp.lib_dirs) -join "; ") + ")")
& "build\\qfn\\saguaro-qfn.exe" --version
$rc = $LASTEXITCODE
if ($rc -lt 0) { $rc = $rc + 4294967296 }   # NTSTATUS exits come back signed (0xC0000135 as -1073741515)
if ($rc -eq 3221225781) { Write-Output "0xC0000135: a DLL the engine needs was not found - the CUDA folder the build names is not reachable (the folders searched: " + (@($stamp.lib_dirs) -join "; ") + ")" }
if ($rc -eq 3221225785) { Write-Output "0xC0000139: an entry point was not found - the engine was built against a different CUDA than the one on this PC" }
if ($rc -eq 3221225477) { Write-Output "0xC0000005: the engine died with an access violation" }
if ($rc -eq 3221226505) { Write-Output "0xC0000409: the engine fast-failed (a stack check / security failure)" }
exit $rc
""")


def _step_update_running_win(ref: str, beta: str) -> str:
    """The stock update replacing a running engine: on Windows a running engine .exe cannot be written over,
    though it can be renamed - the update's file-in-use rule moves the one from before aside
    (<exe>.update-running) and the build writes the new one at its place (win2-update's rule).  The gate holds
    the engine file with a handle that carries exactly the lock a running .exe does for the two things the rule
    does to it (a write-open refused, a rename allowed): no process runs the engine - that would need a GPU, a
    model and a server - but what the rule interacts with is the file's lock, not the process.  The stamp's src
    is staled and an engine source touched, so the update must rebuild the engine and its link must reach the
    held file: the aside rule's moment is the rebuild that follows, the only way to tell the rule works from a
    build that never touched the locked file (a ref without the rule fails here: the link cannot write the held
    file, and the update rolls back).  (A failed rebuild rolls the update back: the engine from before comes
    back and the stamp with it.)"""
    return (f"BETA={_psq(beta)}\n"
            f"$env:GATE_REF = {_psq(ref)}\n"
            + "Set-Location $BETA\n"
            + """$exe = "build\\qfn\\saguaro-qfn.exe"
if (-not (Test-Path $exe)) { Write-Output "no engine at $exe: the setup step builds it"; exit 1 }
$hold = $null
try { $hold = [System.IO.File]::Open((Resolve-Path $exe).Path, "Open", "Read", "ReadDelete") }
catch { Write-Output "the engine file could not be held ($($_.Exception.Message))"; exit 1 }
if (-not $hold) { Write-Output "the engine file could not be held"; exit 1 }
$cfg = Join-Path $BETA "scratch\\gate-update-config.json"
New-Item -ItemType Directory -Force -Path (Split-Path $cfg) | Out-Null
$exe_abs = (Resolve-Path $exe).Path
[System.IO.File]::WriteAllText($cfg, (@{ exe = $exe_abs; backend = "cuda" } | ConvertTo-Json))
$stampPath = "build\\MAYA-BUILD.json"
$stamp = Get-Content $stampPath -Raw | ConvertFrom-Json
if (-not $stamp) { Write-Output "no build stamp ($stampPath): the setup step builds the engine"; exit 1 }
$stamp.src = "0000000000000000000000000000000000000000"   # staled on purpose: the update must rebuild
[System.IO.File]::WriteAllText((Resolve-Path $stampPath).Path, ($stamp | ConvertTo-Json -Depth 6))
# an engine source touched, so the rebuild has something to do: the checkout is already at the ref the setup
# built, and without a changed source ninja finds nothing to do and never relinks - the held file never reached
$units = @(Get-ChildItem "engines\\qfn\\src" -Recurse -File -ErrorAction SilentlyContinue |
  Where-Object { $_.Extension -in ".c", ".cc", ".cpp", ".cu" })
if ($units.Count -eq 0) { Write-Output "no engine sources under engines\\qfn\\src: the update has nothing to rebuild"; exit 1 }
foreach ($u in $units) { $u.LastWriteTime = Get-Date }
$rc = 0
try {
  Write-Output "the stock update with the engine file held (a write-open refused, a rename allowed - the lock a running .exe carries)"
  & ".venv\\Scripts\\python.exe" saguaro.py --update --ref $env:GATE_REF --config $cfg
  $rc = $LASTEXITCODE
} finally {
  $hold.Dispose()
}
if ($rc -ne 0) { exit $rc }
$aside = "$exe.update-running"
if (Test-Path $aside) { Write-Output "the engine from before is aside ($aside) - a leftover the next --update clears when nothing holds it" }
Write-Output "the update replaced the held engine: the new one is at $exe"
exit 0
""")


def _step_served_smoke_win(beta: str, a) -> str:
    """answer / stream / thinking / tool / parallel / drafting (tools/qwen4/served_smoke.py's items): the install's
    own run config, on the gate's own port - the tool starts and stops its own server.  SKIPs without a card."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("served-smoke") + _win_config_pick(a)
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\served_smoke.py --config "$CFG" --root "$BETA" --port {a.port}\n'
            + "exit $LASTEXITCODE\n")


def _step_monitor_win(beta: str, a) -> str:
    """The CLI: saguaro.py monitor --once against the install's own server (started with the stock start when it
    is not already up, and stopped again when the gate started it).  SKIPs without a card."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("monitor") + _win_config_pick(a) + _win_server_up(a)
            + 'Write-Output "the CLI: saguaro.py monitor --once (the install\'s own port $PORT)"\n'
            + '& ".venv\\Scripts\\python.exe" saguaro.py monitor --once --config "$CFG"\n'
            + "$rc = $LASTEXITCODE\n"
            + _win_server_down() + "exit $rc\n")


def _step_page_win(beta: str, a) -> str:
    """The web app, headless: tools/page_check.py against the install's own server - the same pages, console
    errors and failed requests the Linux page step fails on.  A host with no browser (or no card) prints SKIP and
    passes; the browser check runs before the server start, so a host that cannot check never pays for a model
    load."""
    browser_gate = ('& ".venv\\Scripts\\python.exe" -c \'import sys; sys.path.insert(0, "tools"); '
                    'import page_check; sys.exit(0 if page_check.find_browser() else 1)\' 2>$null\n'
                    'if ($LASTEXITCODE -ne 0) {\n'
                    '  Write-Output "SKIP page: no chromium/chromium-browser/google-chrome on this host - the pages were not loaded; open the install\'s page by hand"\n'
                    '  exit 0\n'
                    '}\n')
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("page") + browser_gate + _win_config_pick(a) + _win_server_up(a)
            + 'Write-Output "the pages: tools/page_check.py against the install\'s own server (its port $PORT)"\n'
            + '& ".venv\\Scripts\\python.exe" tools\\page_check.py "http://127.0.0.1:$PORT"\n'
            + "$rc = $LASTEXITCODE\n"
            + _win_server_down() + "exit $rc\n")


def _step_restart_saves_win(beta: str, a) -> str:
    """A restart with saves: tools/qwen4/vision_smoke.py --saves on the install's own config - a picture
    conversation, the server restarted, the follow-up read back from disk (and the picture items).  SKIPs without
    a card."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("restart-saves") + _win_config_pick(a)
            + f'& ".venv\\Scripts\\python.exe" tools\\qwen4\\vision_smoke.py --config "$CFG" --root "$BETA" --port {a.port} --saves\n'
            + "exit $LASTEXITCODE\n")


def _step_load_win(beta: str, a) -> str:
    """The short load run, for the engines that changed (--load): tools/parity_load.py --steady-s <n>.  SKIPs
    without a card (and where the tree has no such tool)."""
    return (f"BETA={_psq(beta)}\n"
            + "Set-Location $BETA\n"
            + _win_gpu_gate("load")
            + 'if (-not (Test-Path "tools\\parity_load.py")) { Write-Output "SKIP load: tools/parity_load.py is not in this tree"; exit 0 }\n'
            + f'& ".venv\\Scripts\\python.exe" tools\\parity_load.py --steady-s {a.steady_s}\n'
            + "exit $LASTEXITCODE\n")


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
    installs belong to a service user (Paul's box: llm - as the login user the build's configure is refused).  The
    win host's is PowerShell reading the step from stdin (`-Command -`): the VM's OpenSSH server runs it, and the
    script's `exit N` is the step's verdict."""
    if host == "win":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"]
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
    ap.add_argument("--cuda-arch", default="86", help="the win host's --cuda-arch: the architectures the VM's engine "
                                                      "build names (the tester's RTX 3070's, 86, by default - the "
                                                      "VM has no card, so the build's arch is named, not read)")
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
    return run_host(a.host, a.ref, a, path)


if __name__ == "__main__":
    sys.exit(main())