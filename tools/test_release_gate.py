"""tools/test_release_gate.py - the deployment gate's pure parts: the steps' command generation (the stock commands
only, inside the beta install, on the gate's own ports - production and its ports never named), the record (the
newest run per host wins), the table's verdicts (a host with no recorded run is NOT RUN; a reachable host that was
not run is a FAIL, not an AWAY) and the release plan (the release commands and the notes' check line ONLY for an rc
whose table passed; the refusal for every other case).  No ssh (ssh_run is never called), no GPU, nothing written
outside the temp dirs; the generated scripts are syntax-checked with `bash -n` where bash is there - the win host's
steps are PowerShell (the VM's shell over ssh), not bash, and are pinned as text instead.

    python -m unittest tools.test_release_gate -v
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import release_gate as RG  # noqa: E402

BETA = "/opt/llm/saguaro-beta"
GGUF = "/opt/llm/models/qwen4/shard1.gguf"
WIN_BETA = r"C:\llm\saguaro-beta"
STEP_NAMES = ("update", "build-log", "report", "served-smoke", "monitor", "page", "restart-saves")
# the win host's steps, in order: the cardless-VM steps the plan names (update, check, setup, build-log, probe,
# update-running), then the model steps, which SKIP while nvidia-smi does not answer
WIN_STEP_NAMES = ("update", "check", "setup", "build-log", "probe", "update-running",
                  "served-smoke", "monitor", "page", "restart-saves")
# the production install as a path component (the beta install's name contains it as a substring, so the
# lookahead keeps /opt/llm/saguaro-beta out of the match)
PROD_RE = re.compile(re.escape(RG.PRODUCTION) + r"(?![\w-])")


def knobs(**kw) -> argparse.Namespace:
    d = dict(beta=BETA, gguf=GGUF, exe=None, port=8091, gpu="0", mtp="3", split_gpus=0, engine_args="",
             ctx=16384, config=None, load=False, steady_s=120, saves_items="disk", start_timeout=600,
             cuda_arch="86")
    d.update(kw)
    return argparse.Namespace(**d)


def steps(**kw) -> dict:
    a = knobs(**kw)
    return dict(RG.steps_for("mangonel", "v1.3.0-rc8", a))


def win_steps(**kw) -> dict:
    d = dict(kw)
    d.setdefault("beta", WIN_BETA)
    a = knobs(**d)
    return dict(RG.steps_for("win", "v1.3.0-rc8", a))


def row(ref, host, verdict, reason="", steps=None, ts="2026-12-05T01:00:00+00:00"):
    return {"ts": ts, "ref": ref, "host": host, "verdict": verdict, "reason": reason,
            "steps": steps if steps is not None else {k: "PASS" for k in STEP_NAMES}}


def run_main(*argv) -> tuple:
    """main() with its stdout captured (the modes tested here never reach ssh_run)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = RG.main(list(argv))
    return rc, out.getvalue()


class Hosts(unittest.TestCase):
    def test_the_five_test_hosts(self):
        self.assertEqual(list(RG.HOSTS), ["mangonel", "mortar", "paul", "mac", "win"])
        for host, info in RG.HOSTS.items():
            self.assertTrue(info["desc"], host)
            self.assertTrue(info["note"], host)
            self.assertTrue(info["said"], host)

    def test_the_notes_line_names_each_host_as_the_changelog_does(self):
        self.assertEqual(" ".join(info["note"] for info in RG.HOSTS.values()),
                         "mangonel 4x T4 (CUDA 13) mortar RX 9070 XT (HIP) Paul's Tesla P40 (CUDA 12) "
                         "Mac M2 Max (Metal) mortar win11 VM (Windows source build)")


class StepOrder(unittest.TestCase):
    def test_the_default_steps_in_order(self):
        self.assertEqual([name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs())], list(STEP_NAMES))

    def test_load_is_the_extra_step_and_only_with_load(self):
        self.assertNotIn("load", steps())
        self.assertEqual([name for name, _ in RG.steps_for("mangonel", "v1.3.0-rc8", knobs(load=True))],
                         list(STEP_NAMES) + ["load"])

    def test_the_win_steps_in_order(self):
        self.assertEqual([name for name, _ in RG.steps_for("win", "v1.3.0-rc8", knobs())], list(WIN_STEP_NAMES))
        self.assertEqual([name for name, _ in RG.steps_for("win", "v1.3.0-rc8", knobs(load=True))],
                         list(WIN_STEP_NAMES) + ["load"])


class UpdateStep(unittest.TestCase):
    def test_the_stock_install_and_update_commands(self):
        s = steps()["update"]
        self.assertIn(f"git clone {RG.REPO_URL}", s)                 # (the README's stock clone line)
        self.assertIn("git fetch origin --tags", s)
        self.assertIn("git checkout v1.3.0-rc8", s)
        self.assertIn("./saguaro.sh --yes --no-start", s)             # (a new install: the stock installer)
        self.assertIn("./saguaro.sh --update --ref v1.3.0-rc8", s)    # (an existing one: the stock update, every config)
        self.assertIn(f'BETA={BETA}', s)
        self.assertTrue(s.startswith("set -e"))                       # (a failed clone/checkout fails the step)

    def test_the_ref_is_quoted(self):
        a = knobs()
        s = dict(RG.steps_for("mangonel", "v1.0; rm -rf /", a))["update"]
        self.assertIn("'v1.0; rm -rf /'", s)
        self.assertNotIn(" rm -rf /", s.replace("'v1.0; rm -rf /'", ""))

    def test_the_beta_dir_is_quoted_too(self):
        s = dict(RG.steps_for("mangonel", "v1.3.0-rc8", knobs(beta="/opt/llm/my beta")))["update"]
        self.assertIn("BETA='/opt/llm/my beta'", s)


class BuildLogStep(unittest.TestCase):
    def test_the_stop_and_error_markers(self):
        s = steps()["build-log"]
        self.assertIn("maya-setup.log", s)
        self.assertIn(r"\[X\]", s)                                     # (the setup's stop marker)
        self.assertIn("build-engine.log", s)
        self.assertIn("build-vision.log", s)
        self.assertIn("error:", s)
        self.assertIn("ninja: build stopped", s)
        self.assertIn("exit $rc", s)

    def test_a_clean_run_and_a_stopped_one(self):
        """The generated script's logic, run here (bash only, no ssh): clean logs pass, a [X] or an error line
        fails, and a missing log (nothing compiled this run) passes."""
        if shutil.which("bash") is None:
            self.skipTest("no bash")
        with tempfile.TemporaryDirectory() as t:
            script = RG._step_build_log("'" + t + "'")

            def run(files):
                for f in Path(t).glob("*"):
                    f.unlink()
                for name, text in files.items():
                    (Path(t) / name).write_text(text)
                p = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                return p.returncode, p.stdout

            rc, _ = run({"maya-setup.log": "  [ok] built\n",
                         "build-engine.log": "[12/208] Building\nwarning: unused variable\n"})
            self.assertEqual(rc, 0)
            rc, out = run({"maya-setup.log": "  [X]  command failed (exit 1): cmake\n"})
            self.assertEqual(rc, 1)
            self.assertIn("the setup stopped", out)
            rc, out = run({"build-engine.log": "/x.cpp:1:1: error: no such kernel\n"})
            self.assertEqual(rc, 1)
            self.assertIn("the compile stopped", out)
            rc, _ = run({})
            self.assertEqual(rc, 0)


class ReportStep(unittest.TestCase):
    def test_the_report_command_and_its_file(self):
        s = steps()["report"]
        self.assertIn("./saguaro.sh --report", s)
        self.assertIn("saguaro-report.txt", s)
        self.assertIn(f'BETA={BETA}', s)


class ServedSmokeStep(unittest.TestCase):
    def test_the_install_config_and_root(self):
        s = steps()["served-smoke"]
        self.assertIn("tools/qwen4/served_smoke.py", s)
        self.assertIn('--config "$CFG"', s)                           # (the install's own run config)
        self.assertIn('--root "$BETA"', s)                            # (the install's own server.py, not a dev tree's)
        self.assertIn("--port 8091", s)
        self.assertIn(f"BETA={BETA}", s)
        self.assertNotIn("--gguf", s)

    def test_a_named_config_is_used(self):
        s = steps(config="/b/c.json")["served-smoke"]
        self.assertIn("CFG=/b/c.json", s)

    def test_the_port_knob(self):
        self.assertIn("--port 8123", steps(port=8123)["served-smoke"])

    def test_a_failed_load_ends_the_wait_with_the_engine_reason(self):
        sys.path.insert(0, str(ROOT / "tools" / "qwen4"))
        import served_smoke as SS   # noqa: E402
        self.assertEqual(SS.load_failure("[saguaro] still starting (119 s) - please wait ..."), "")
        why = SS.load_failure("x CUDA1 prompt path: prefill: device buffers for a chunk of 512 tokens do not fit (3 of 15944 MiB)\n"
                              "[saguaro] the model failed to load: the engine exited before it was ready\n")
        self.assertIn("do not fit", why)
        self.assertIn("failed to load", why)

class MonitorStep(unittest.TestCase):
    def test_the_cli_and_the_config_resolution(self):
        s = steps()["monitor"]
        self.assertIn("./saguaro.sh monitor --once --config \"$CFG\"", s)
        self.assertIn('CFG=$(ls -t "$BETA"/saguaro-*.json 2>/dev/null | grep -v "/saguaro-bench.json$" | head -1)', s)   # (the most recently used)
        self.assertIn("/health", s)

    def test_an_explicit_config_is_used_as_given_and_must_exist(self):
        s = steps(config="/opt/llm/saguaro-beta/saguaro-qwen4.json")["monitor"]
        self.assertIn('CFG=/opt/llm/saguaro-beta/saguaro-qwen4.json', s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("ls -t", s)

    def test_the_start_guard_and_the_stop(self):
        s = steps()["monitor"]
        self.assertIn('nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("started=$!", s)
        self.assertIn("kill \"$started\"", s)                          # (the stock start's stop: SIGTERM, then -9)
        self.assertIn("kill -9", s)
        self.assertIn("seq 1 300", s)                                  # (600 s / 2 s: the default start timeout)
        self.assertIn("seq 1 60", steps(start_timeout=120)["monitor"])

    def test_the_port_comes_from_the_config(self):
        s = steps()["monitor"]
        self.assertIn('json.load(open(sys.argv[1])).get("port", 8080)', s)


class PageStep(unittest.TestCase):
    """t3: the gate's smoke loads the web page headless - tools/page_check.py against the install's own server,
    the browser check before any start (a host with no browser, the Mac, never pays for a model load), the
    server started and stopped as the monitor step does."""

    def test_the_page_check_runs_against_the_install_own_port(self):
        s = steps()["page"]
        self.assertIn('"$BETA/.venv/bin/python" tools/page_check.py "http://127.0.0.1:$PORT"', s)
        self.assertIn(f'BETA={BETA}', s)
        self.assertTrue(s.startswith(f"BETA={BETA}\ncd \"$BETA\" || exit 1\n"))

    def test_the_browser_gate_skips_cleanly_before_any_start(self):
        s = steps()["page"]
        self.assertIn("page_check.find_browser()", s)               # (the tool's own browser pick: one source)
        self.assertIn("SKIP page:", s)
        self.assertIn("by hand", s)                                 # (the clear message where no browser exists)
        self.assertLess(s.index("SKIP page:"), s.index("nohup ./saguaro.sh"))   # (the gate runs first: no start)
        self.assertIn('exit 0\nfi', s)                              # (a SKIP is a pass, not a failed release)

    def test_the_server_is_started_and_stopped_as_the_monitor_step_does(self):
        s = steps()["page"]
        self.assertIn('nohup ./saguaro.sh --config "$CFG" > saguaro-gate-server.log 2>&1 &', s)
        self.assertIn("started=$!", s)
        self.assertIn("/health", s)
        self.assertIn('kill "$started"', s)
        self.assertIn("kill -9", s)
        self.assertIn('json.load(open(sys.argv[1])).get("port", 8080)', s)      # (the port from the config)

    def test_the_config_resolution_is_the_monitor_step_s(self):
        self.assertIn('CFG=$(ls -t "$BETA"/saguaro-*.json 2>/dev/null | grep -v "/saguaro-bench.json$" | head -1)', steps()["page"])
        s = steps(config="/opt/llm/saguaro-beta/saguaro-qwen4.json")["page"]
        self.assertIn('CFG=/opt/llm/saguaro-beta/saguaro-qwen4.json', s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("ls -t", s)

    def test_the_step_verdict_is_the_page_check_s(self):
        s = steps()["page"]
        self.assertIn("rc=$?", s)
        self.assertIn("exit $rc", s)                                # (the stop block runs between them)
        self.assertLess(s.index("rc=$?"), s.index("exit $rc"))


class RestartSavesStep(unittest.TestCase):
    def test_the_vision_smoke_saves_on_the_install_config(self):
        s = steps()["restart-saves"]
        self.assertIn("tools/qwen4/vision_smoke.py", s)
        self.assertIn('--config "$CFG"', s)
        self.assertIn("--saves", s)
        self.assertIn("--port 8091", s)
        self.assertNotIn("saves_check.py", s)

class LoadStep(unittest.TestCase):
    def test_the_parity_load_command(self):
        s = steps(load=True)["load"]
        self.assertIn("tools/parity_load.py", s)
        self.assertIn("SKIP load", s)                                  # (a tree without the tool skips, not fails)
        self.assertIn("--steady-s 120", s)
        self.assertIn("--steady-s 300", steps(load=True, steady_s=300)["load"])


class WinQuoting(unittest.TestCase):
    """The win host's steps are PowerShell: _psq is its one quoting rule (a single-quoted string, the escape a
    doubled single quote), and every interpolated ref/beta/arch goes through it."""

    def test_psq_quotes_and_doubles(self):
        self.assertEqual(RG._psq("plain"), "'plain'")
        self.assertEqual(RG._psq("it's"), "'it''s'")
        self.assertEqual(RG._psq("a\\b"), "'a\\b'")                   # (backslashes are literal in PowerShell)

    def test_the_ref_is_quoted(self):
        s = dict(RG.steps_for("win", "v1.0; rm -rf /", knobs()))["update"]
        self.assertIn("'v1.0; rm -rf /'", s)
        self.assertNotIn(" rm -rf /", s.replace("'v1.0; rm -rf /'", ""))

    def test_the_beta_dir_is_quoted_too(self):
        s = dict(RG.steps_for("win", "v1.3.0-rc8", knobs(beta=r"C:\my beta")))["update"]
        self.assertIn(r"BETA='C:\my beta'", s)

    def test_the_cuda_arch_is_quoted(self):
        s = dict(RG.steps_for("win", "v1.3.0-rc8", knobs(cuda_arch="75,86")))["setup"]
        self.assertIn("--cuda-arch '75,86'", s)
        self.assertIn("$env:GATE_CUDA_ARCH = '75,86'", s)


class WinUpdateStep(unittest.TestCase):
    def test_the_stock_install_and_update_commands(self):
        s = win_steps()["update"]
        self.assertIn(f"git clone {RG.REPO_URL} $BETA", s)             # (the README's stock clone line)
        self.assertIn("git fetch origin --tags", s)
        self.assertIn("git checkout $env:GATE_REF", s)
        self.assertIn("BETA='" + WIN_BETA + "'", s)                    # (the beta install as a PS single-quoted string)
        self.assertIn("& \".venv\\Scripts\\python.exe\" saguaro.py --update --ref $env:GATE_REF", s)
        self.assertIn("exit 0", s)                                     # (a fresh clone: the setup step sets it up)
        self.assertNotIn("saguaro.sh", s)                              # (the Linux installer is not the Windows one)

    def test_the_fresh_clone_takes_no_update(self):
        s = win_steps()["update"]
        self.assertIn('if (Test-Path ".venv\\Scripts\\python.exe") {', s)   # (only an existing install updates)
        self.assertLess(s.index('git clone'), s.index("--update --ref"))


class WinVenvBootstrap(unittest.TestCase):
    """START-SAGUARO.bat's own bootstrap, in PowerShell: the repair of a half-way .venv, the :findpy picks with
    the version probe, the per-user folders, and the :venv create - no pip install (saguaro.py does that)."""

    def test_the_bootstrap_is_the_bats(self):
        for name in ("check", "setup"):
            s = win_steps()[name]
            self.assertIn('Remove-Item -Recurse -Force ".venv"', s)    # (a .venv with a python but no pip: again)
            self.assertIn("import sys, venv, ensurepip", s)            # (the bat's probe: 3.10+, 64-bit, venv)
            self.assertIn("sys.version_info >= (3, 10)", s)
            self.assertIn("sys.maxsize > 2**32", s)
            self.assertIn('Join-Path $env:LOCALAPPDATA "Programs\\Python\\Python$v\\python.exe"', s)
            self.assertIn('& $pyExe @($pyPre + @("-m", "venv", ".venv"))', s)
            self.assertIn("the .venv was not created", s)
            self.assertNotIn("pip install", s)                         # (nothing is pip-installed before a run)


class WinFakeCard(unittest.TestCase):
    """The card rules faked: a stand-in nvidia-smi.exe - the tester's RTX 3070 - compiled with the .NET
    Framework's own csc.exe (in-box on Windows 11) and put at the front of PATH.  A .bat shim cannot work: a
    bare-name spawn on Windows only ever finds .exe on PATH."""

    def test_the_stand_in_is_compiled_and_on_path(self):
        for name in ("check", "setup"):
            s = win_steps()[name]
            self.assertIn('Join-Path $env:WINDIR "Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe"', s)
            self.assertIn("Microsoft.NET\\Framework\\v4.0.30319\\csc.exe", s)   # (the 32-bit fallback)
            self.assertIn("nvidia-smi.exe", s)                         # (an .exe, never a script)
            self.assertIn("$env:PATH = $fake + \";\" + $env:PATH", s)  # (the stand-in wins over a real one)
            self.assertLess(s.index("nvidia-smi.exe"), s.index("saguaro.py"))

    def test_the_stand_in_says_the_testers_card(self):
        s = win_steps()["check"]
        self.assertIn("NVIDIA GeForce RTX 3070", s)
        self.assertIn("8192", s)                                       # (8 GB: what drives the small-card rules)
        self.assertIn("8.6", s)                                        # (the compute capability: the sm_86 arch)
        self.assertIn("581.80", s)                                     # (a CUDA 13-era driver: over the 580 CUDA 13 asks)
        self.assertIn("memory.used", s)                                # (the used-VRAM query answers 0, 0)
        self.assertIn("query-gpu", s)


class WinCheckStep(unittest.TestCase):
    def test_the_stock_pc_check_runs(self):
        s = win_steps()["check"]
        self.assertIn('& ".venv\\Scripts\\python.exe" saguaro.py --check', s)
        self.assertIn("exit $LASTEXITCODE", s)
        self.assertNotIn("START-SAGUARO.bat", s)                       # (its pause hangs an unattended run and
        self.assertNotIn("pause", s)                                   #  masks the exit code behind it)


class WinSetupStep(unittest.TestCase):
    def test_the_stock_setup_up_to_the_engine_build(self):
        s = win_steps()["setup"]
        self.assertIn("--setup --model qwen4 --yes --no-start --cuda-arch '86'", s)
        self.assertIn("exit $rc", s)                                   # (a failed setup fails the step)
        self.assertNotIn("--download-model", s)                        # (the download is left: --yes takes its no)

    def test_the_step_holds_the_setup_to_the_build(self):
        s = win_steps()["setup"]
        self.assertIn('$exe = "build\\qfn\\saguaro-qfn.exe"', s)
        self.assertIn("build\\MAYA-BUILD.json", s)                     # (the build's own word on what it built)
        self.assertIn("$stamp.archs", s)
        self.assertIn("$env:GATE_CUDA_ARCH", s)                        # (every architecture asked for is in the stamp)
        self.assertIn("the engine is built", s)
        self.assertTrue(s.rstrip().endswith("exit 0"))

    def test_a_multi_arch_cuda_arch_names_every_one(self):
        s = win_steps(cuda_arch="75,86")["setup"]
        self.assertIn("-replace ';', ','", s)                          # (the knob accepts either separator)
        self.assertIn("-split ','", s)


class WinBuildLogStep(unittest.TestCase):
    def test_the_stop_error_and_warning_patterns(self):
        s = win_steps()["build-log"]
        self.assertIn("maya-setup.log", s)                             # (when the TUI wrote it)
        self.assertIn(r"\[X\]", s)                                     # (the setup's stop marker)
        self.assertIn("build-engine.log", s)
        self.assertIn("build-vision.log", s)
        self.assertIn(r"(^| )error:|error C[0-9]|FAILED:|ninja: build stopped", s)
        self.assertIn(r"'warning C[0-9]+|warning: ' -CaseSensitive", s)   # (MSVC's and clang's / nvcc's warnings;
        self.assertIn("the gate fails a build that warns", s)          #  the plan names the build log's warnings)
        self.assertIn("exit $rc", s)
        self.assertNotIn("CMake Warning", s)                           # (CMake's own warning is not a compiler one)


class WinProbeStep(unittest.TestCase):
    def test_the_engine_answers_its_version_with_the_lib_dirs_first(self):
        s = win_steps()["probe"]
        self.assertIn('& "build\\qfn\\saguaro-qfn.exe" --version', s)  # (the engine's own word, before any GPU)
        self.assertIn("$stamp.lib_dirs", s)
        self.assertIn('$env:PATH = $d + ";" + $env:PATH', s)           # (the stamp's lib_dirs first on the search path)
        self.assertIn("exit $rc", s)

    def test_the_ntstatus_exits_are_decoded(self):
        s = win_steps()["probe"]
        self.assertIn("$rc = $rc + 4294967296", s)                     # (NTSTATUS exits come back signed)
        self.assertIn("3221225781", s)                                 # (0xC0000135: the tester's DLL-not-found)
        self.assertIn("0xC0000135", s)
        self.assertIn("3221225785", s)                                 # (0xC0000139: an entry point not found)
        self.assertIn("3221225477", s)                                 # (0xC0000005: an access violation)
        self.assertIn("3221226505", s)                                 # (0xC0000409: a fast-fail)


class WinUpdateRunningStep(unittest.TestCase):
    """The stock update replacing a running engine: the file's lock reproduced with a handle that carries exactly
    what a running .exe's does for the rule (a write-open refused, a rename allowed - win2-update's model), the
    rebuild forced (the stamp staled, an engine source touched) so the link reaches the held file."""

    def test_the_engine_file_is_held_with_the_running_exes_lock(self):
        s = win_steps()["update-running"]
        self.assertIn('[System.IO.File]::Open((Resolve-Path $exe).Path, "Open", "Read", "ReadDelete")', s)
        self.assertIn("$hold.Dispose()", s)                            # (the hold ends whatever the update did)

    def test_the_rebuild_is_forced(self):
        s = win_steps()["update-running"]
        self.assertIn('$stamp.src = "0000000000000000000000000000000000000000"', s)   # (staled: a rebuild is due)
        self.assertIn("engines\\qfn\\src", s)                          # (an engine source touched, so ninja has
        self.assertIn("LastWriteTime", s)                              #  something to do and the link runs)
        self.assertIn("--config $cfg", s)                              # (the gate's own config, not the install's)
        self.assertIn("[System.IO.File]::WriteAllText", s)             # (no BOM: read_json would choke on one)

    def test_the_update_must_replace_the_held_engine_and_exit_zero(self):
        s = win_steps()["update-running"]
        self.assertIn("saguaro.py --update --ref $env:GATE_REF --config $cfg", s)
        self.assertIn("$aside = \"$exe.update-running\"", s)           # (the rule's aside: win2-update's name)
        self.assertIn(".update-running", s)
        self.assertIn("the update replaced the held engine", s)
        self.assertTrue(s.rstrip().endswith("exit 0"))


class WinModelSteps(unittest.TestCase):
    """The model steps: the same steps the Linux hosts run, with the install's own commands - each SKIPs (and
    passes) while nvidia-smi does not answer, so a cardless VM never pays for a model load."""

    def test_the_card_gate_skips_before_anything_else(self):
        for name in ("served-smoke", "monitor", "page", "restart-saves"):
            s = win_steps()[name]
            self.assertIn("Get-Command nvidia-smi", s)
            self.assertIn(f"SKIP {name}:", s)
            self.assertIn("the model steps apply once the VM has a GPU", s)
            self.assertLess(s.index(f"SKIP {name}:"), s.index("saguaro-*.json"))   # (the SKIP precedes the work)

    def test_the_load_step_skips_without_the_card_and_without_the_tool(self):
        s = win_steps(load=True)["load"]
        self.assertIn("SKIP load:", s)
        self.assertIn("tools\\parity_load.py", s)
        self.assertIn("--steady-s 120", s)
        self.assertIn("--steady-s 300", win_steps(load=True, steady_s=300)["load"])

    def test_the_served_smoke_runs_against_the_install_own_config(self):
        s = win_steps()["served-smoke"]
        self.assertIn('tools\\qwen4\\served_smoke.py --config "$CFG" --root "$BETA" --port 8091', s)
        self.assertIn("saguaro-*.json", s)                             # (the most recently used run config)
        self.assertIn("saguaro-bench.json", s)                         # (never the bench's)
        self.assertNotIn("--gguf", s)

    def test_an_explicit_config_must_exist(self):
        s = win_steps(config=r"C:\llm\saguaro-beta\saguaro-qwen4.json")["served-smoke"]
        self.assertIn(r"$CFG = 'C:\llm\saguaro-beta\saguaro-qwen4.json'", s)
        self.assertIn("is not on the host", s)
        self.assertNotIn("Get-ChildItem", s)                            # (named as given, never picked)

    def test_the_config_pick_says_how_to_set_the_install_up(self):
        s = win_steps()["served-smoke"]
        self.assertIn("the beta install is not set up", s)
        self.assertIn("--download-model", s)                           # (the setup step stops before it on purpose)

    def test_the_monitor_runs_the_cli_against_the_install_own_server(self):
        s = win_steps()["monitor"]
        self.assertIn('saguaro.py monitor --once --config "$CFG"', s)
        self.assertIn("/health", s)
        self.assertIn("curl.exe", s)                                   # (the health wait)
        self.assertIn("Start-Process", s)                              # (the stock start, when not already up)
        self.assertIn("Stop-Process", s)
        self.assertIn("taskkill /F /T", s)                             # (the started server's tree goes with it)

    def test_the_start_wait_comes_from_the_timeout_knob(self):
        self.assertIn("for ($i = 0; $i -lt 300; $i++)", win_steps()["monitor"])   # (600 s / 2 s by default)
        s = win_steps(start_timeout=120)["monitor"]
        self.assertIn("for ($i = 0; $i -lt 60; $i++)", s)
        self.assertIn("did not come up in 120 s", s)

    def test_the_page_step_checks_the_browser_before_the_start(self):
        s = win_steps()["page"]
        self.assertIn("page_check.find_browser()", s)                  # (the tool's own browser pick: one source)
        self.assertIn("SKIP page:", s)
        self.assertIn("by hand", s)
        self.assertLess(s.index("SKIP page:"), s.index("Start-Process"))   # (no start where no browser exists)
        self.assertIn('tools\\page_check.py "http://127.0.0.1:$PORT"', s)

    def test_the_restart_saves_runs_the_vision_smoke_with_saves(self):
        s = win_steps()["restart-saves"]
        self.assertIn('tools\\qwen4\\vision_smoke.py --config "$CFG" --root "$BETA" --port 8091 --saves', s)

    def test_the_port_knob_reaches_the_smoke_steps(self):
        self.assertIn("--port 8123", win_steps(port=8123)["served-smoke"])
        self.assertIn("--port 8123", win_steps(port=8123)["restart-saves"])


class ProductionIsNeverTouched(unittest.TestCase):
    def test_no_generated_script_names_the_production_install(self):
        for kw in ({}, {"load": True}, {"config": "/x/c.json"}, {"beta": BETA}):
            for name, script in RG.steps_for("mortar", "v1.3.0-rc8", knobs(**kw)):
                self.assertIsNone(PROD_RE.search(script), f"{name} names the production install")
        for kw in ({}, {"load": True}, {"beta": WIN_BETA}):
            for name, script in RG.steps_for("win", "v1.3.0-rc8", knobs(**kw)):
                self.assertIsNone(PROD_RE.search(script), f"win/{name} names the production install")

    def test_the_production_dir_is_refused_as_beta(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF, "--beta", RG.PRODUCTION)
        self.assertEqual(rc, 2)
        self.assertIn("production install", out)
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF, "--beta", "/opt/llm/saguaro/")
        self.assertEqual(rc, 2)


class SyntaxOfTheGeneratedScripts(unittest.TestCase):
    def test_every_script_is_valid_bash(self):
        if shutil.which("bash") is None:
            self.skipTest("no bash")
        for kw in ({}, {"load": True}, {"exe": "/b/e", "split_gpus": 2, "engine_args": "--x 1",
                                             "config": "/b/c.json", "mtp": "none", "gpu": "0,1", "port": 8123,
                                             "saves_items": "disk,pause", "gguf": "/m/it's.gguf"}):
            for host in RG.HOSTS:
                if host == "win":
                    continue        # (the win host's steps are PowerShell - the VM's shell over ssh; no pwsh is
                    # assumed here, and the generated scripts are pinned as text in the Win*Step classes above)
                for name, script in RG.steps_for(host, "v1.3.0-rc8", knobs(**kw)):
                    p = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
                    self.assertEqual(p.returncode, 0, f"{host}/{name}: {p.stderr}")


class Record(unittest.TestCase):
    def test_round_trip_and_a_corrupt_line(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "sub" / "gate.jsonl"
            RG.record(p, row("v1.3.0-rc8", "mangonel", "PASS"))
            RG.record(p, row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"))
            p.write_text(p.read_text() + "not json\n", encoding="utf-8")
            rows = RG.load_rows(p)
            self.assertEqual(len(rows), 2)                             # (the corrupt line is skipped, not fatal)
            self.assertEqual(rows[1]["reason"], "hardware down")
            self.assertEqual(RG.load_rows(Path(t) / "none.jsonl"), [])

    def test_the_newest_run_per_host_wins(self):
        rows = [row("v1.3.0-rc8", "mangonel", "FAIL", "build-log", ts="2026-12-05T01:00:00+00:00"),
                row("v1.3.0-rc8", "mangonel", "PASS", ts="2026-12-05T02:00:00+00:00"),
                row("v1.3.0-rc8", "mortar", "PASS", ts="2026-12-05T01:30:00+00:00"),
                row("v1.3.1-rc1", "mangonel", "FAIL", ts="2026-12-05T03:00:00+00:00")]
        latest = RG.latest_by_host(rows, "v1.3.0-rc8")
        self.assertEqual(latest[("v1.3.0-rc8", "mangonel")]["verdict"], "PASS")
        self.assertEqual(latest[("v1.3.0-rc8", "mortar")]["verdict"], "PASS")
        self.assertNotIn(("v1.3.1-rc1", "mangonel"), latest)           # (the ref filter)
        self.assertEqual(RG.latest_by_host(rows)[("v1.3.1-rc1", "mangonel")]["verdict"], "FAIL")


class Table(unittest.TestCase):
    def test_the_verdict_rule(self):
        all_pass = {h: "PASS" for h in RG.HOSTS}
        self.assertEqual(RG.gate_verdict(all_pass), "PASS")
        away = dict(all_pass, mortar="AWAY")
        self.assertEqual(RG.gate_verdict(away), "PASS")                # (the rc passed on every available host)
        self.assertEqual(RG.gate_verdict(dict(all_pass, mortar="FAIL")), "FAIL")
        self.assertEqual(RG.gate_verdict({h: "AWAY" for h in RG.HOSTS}), "FAIL")   # (nothing ran: no basic check)
        self.assertEqual(RG.gate_verdict({h: "NOT RUN" for h in RG.HOSTS}), "FAIL")
        self.assertEqual(RG.gate_verdict({"mangonel": "PASS"}), "FAIL")            # (a host with no recorded run)

    def test_the_table_lines(self):
        rows = [row("v1.3.0-rc8", "mangonel", "PASS"),
                row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"),
                row("v1.3.0-rc8", "paul", "FAIL", "build-log: the compile stopped",
                    steps={"update": "PASS", "build-log": "FAIL"})]
        text = RG.table_text("v1.3.0-rc8", rows)
        self.assertIn("the release gate: v1.3.0-rc8", text)
        self.assertIn("mangonel  PASS", text)
        self.assertIn("mortar    AWAY    hardware down", text)
        self.assertIn("paul      FAIL    build-log: the compile stopped", text)
        self.assertIn("mac       NOT RUN", text)
        self.assertIn("win       NOT RUN", text)
        self.assertIn("no gate run recorded", text)
        self.assertIn("gate: FAIL (PASS: 1 FAIL: 1 AWAY: 1 NOT RUN: 2)", text)

    def test_the_empty_table(self):
        self.assertEqual(RG.table_text(None, []), "no gate runs recorded yet")


class ReleasePlan(unittest.TestCase):
    def latest(self, rows):
        return RG.latest_by_host(rows)

    def test_a_non_rc_ref_is_refused_with_the_first_rule(self):
        ok, lines = RG.release_plan("v1.3.0", {})
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("not a prerelease tag", text)
        self.assertIn("PRERELEASE", text)
        self.assertIn("gh release create --prerelease", text)
        self.assertIn("VERSION bump commit only", text)

    def test_a_missing_host_run_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "mortar", "paul")]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("mac: no gate run recorded", text)
        self.assertIn("win: no gate run recorded", text)
        self.assertIn("a reachable host that was not run is a FAIL, not an AWAY", text)

    def test_a_failed_host_is_refused_with_its_reason(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "paul", "mac")]
        rows.append(row("v1.3.0-rc8", "mortar", "FAIL", "build-log: the compile stopped"))
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        self.assertIn("mortar: FAIL (build-log: the compile stopped)", "\n".join(lines))

    def test_an_unreadable_row_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "mortar", "paul", "mac")]
        rows.append({"ts": "2026-12-05T02:00:00+00:00", "ref": "v1.3.0-rc8", "host": "mac",
                     "verdict": "MAYBE", "reason": "", "steps": {}})
        ok, _ = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)

    def test_every_host_away_is_refused(self):
        rows = [row("v1.3.0-rc8", h, "AWAY", "on hold") for h in RG.HOSTS]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertFalse(ok)
        self.assertIn("no test host ran the rc", "\n".join(lines))

    def test_a_passing_table_prints_the_release_commands_and_the_check_line(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in RG.HOSTS]
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertTrue(ok)
        text = "\n".join(lines)
        self.assertIn("git checkout v1.3.0-rc8", text)
        self.assertIn("echo 1.3.0 > VERSION", text)                    # (the VERSION bump commit only)
        self.assertIn('git commit -am "Saguaro 1.3.0"', text)
        self.assertIn("git tag v1.3.0", text)
        self.assertIn("gh release create v1.3.0", text)
        self.assertNotIn("--prerelease", text)                         # (the release itself is not a prerelease)
        self.assertIn("Checked as prerelease v1.3.0-rc8, a stock install on every test host: "
                      "mangonel 4x T4 (CUDA 13), mortar RX 9070 XT (HIP), Paul's Tesla P40 (CUDA 12), "
                      "Mac M2 Max (Metal), mortar win11 VM (Windows source build) - all PASS.", text)
        self.assertIn("update production with the same stock commands", text)

    def test_an_away_host_is_listed_with_its_reason(self):
        rows = [row("v1.3.0-rc8", h, "PASS") for h in ("mangonel", "paul", "mac", "win")]
        rows.append(row("v1.3.0-rc8", "mortar", "AWAY", "hardware down"))
        ok, lines = RG.release_plan("v1.3.0-rc8", self.latest(rows))
        self.assertTrue(ok)
        text = "\n".join(lines)
        self.assertIn("the test hosts that were available: mangonel 4x T4 (CUDA 13), Paul's Tesla P40 (CUDA 12), "
                      "Mac M2 Max (Metal), mortar win11 VM (Windows source build) - all PASS; "
                      "mortar AWAY (hardware down).", text)
        self.assertIn("mortar AWAY", text)

    def test_the_version_comes_from_the_rc_tag(self):
        for ref, want in (("v1.3.0-rc8", "1.3.0"), ("v10.20.30-rc11", "10.20.30"), ("v1.3.1-rc1", "1.3.1")):
            rows = [row(ref, h, "PASS") for h in RG.HOSTS]
            ok, lines = RG.release_plan(ref, self.latest(rows))
            self.assertTrue(ok, ref)
            self.assertIn(f"echo {want} > VERSION", "\n".join(lines))
            self.assertIn(f"git tag v{want}", "\n".join(lines))


class MainModes(unittest.TestCase):
    """The CLI's pure modes (no ssh, no GPU): the refusals, --dry-run, --away, --table and --release."""

    def test_an_unknown_host_is_refused(self):
        rc, out = run_main("nosuchhost", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF)
        self.assertEqual(rc, 2)
        self.assertIn("unknown host", out)

    def test_no_gguf_is_needed(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertNotIn("--gguf is needed", out)

    def test_dry_run_prints_every_step_and_runs_nothing(self):
        rc, out = run_main("mangonel", "v1.3.0-rc8", "--dry-run", "--gguf", GGUF)
        self.assertEqual(rc, 0)
        for name in STEP_NAMES:
            self.assertIn(f"--- {name} ---", out)
        self.assertIn(f"the gate on mangonel ({RG.HOSTS['mangonel']['desc']}): v1.3.0-rc8", out)
        self.assertIn("production and its ports are never touched", out)
        self.assertIn("./saguaro.sh --yes --no-start", out)

    def test_win_dry_run_prints_every_step_and_runs_nothing(self):
        rc, out = run_main("win", "v1.3.0-rc8", "--dry-run", "--beta", WIN_BETA)
        self.assertEqual(rc, 0)
        for name in WIN_STEP_NAMES:
            self.assertIn(f"--- {name} ---", out)
        self.assertIn(f"the gate on win ({RG.HOSTS['win']['desc']}): v1.3.0-rc8", out)
        self.assertIn("production and its ports are never touched", out)
        self.assertIn("powershell -NoProfile -ExecutionPolicy Bypass -Command -", out)   # (the VM's shell over ssh)
        self.assertNotIn("saguaro.sh", out)

    def test_away_records_and_the_table_shows_it(self):
        with tempfile.TemporaryDirectory() as t:
            j = str(Path(t) / "gate.jsonl")
            rc, out = run_main("mortar", "v1.3.0-rc8", "--away", "hardware down", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("AWAY mortar: hardware down (recorded)", out)
            rows = RG.load_rows(Path(j))
            self.assertEqual(rows[0]["verdict"], "AWAY")
            self.assertEqual(rows[0]["reason"], "hardware down")
            rc, out = run_main("--table", "v1.3.0-rc8", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("mortar    AWAY    hardware down", out)
            self.assertIn("gate: FAIL", out)                           # (the other four hosts have no recorded run)

    def test_release_without_a_table_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = run_main("--release", "v1.3.0-rc8", "--jsonl", str(Path(t) / "none.jsonl"))
            self.assertEqual(rc, 2)
            self.assertIn("refused", out)

    def test_release_with_a_passing_table_prints_the_commands(self):
        with tempfile.TemporaryDirectory() as t:
            j = str(Path(t) / "gate.jsonl")
            for h in RG.HOSTS:
                RG.record(Path(j), row("v1.3.0-rc8", h, "PASS"))
            rc, out = run_main("--release", "v1.3.0-rc8", "--jsonl", j)
            self.assertEqual(rc, 0)
            self.assertIn("the rc passed: v1.3.0-rc8", out)
            self.assertIn("gh release create v1.3.0", out)

    def test_table_without_any_record(self):
        with tempfile.TemporaryDirectory() as t:
            rc, out = run_main("--table", "--jsonl", str(Path(t) / "none.jsonl"))
            self.assertEqual(rc, 0)
            self.assertIn("no gate runs recorded yet", out)




class RunAs(unittest.TestCase):
    def test_paul_runs_as_the_service_user(self):
        self.assertEqual(RG.remote_shell("paul"), ["sudo", "-n", "-u", "llm", "-H", "bash", "-s"])

    def test_the_others_run_as_the_login(self):
        for h in ("mangonel", "mortar", "mac"):
            self.assertEqual(RG.remote_shell(h), ["bash", "-s"])

    def test_win_runs_powershell_over_ssh(self):
        # (the VM's OpenSSH server with PowerShell as the remote shell: the steps arrive on stdin, and
        # -Command - reads them there; the win2 tasks left no other remote mechanism in the tree)
        self.assertEqual(RG.remote_shell("win"),
                         ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "-"])

if __name__ == "__main__":
    unittest.main()
