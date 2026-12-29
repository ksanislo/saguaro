"""tools/check_tests_leave_nothing.py - the check tests-tmp-144's fix promised: a list of quick tests, each run
alone with TMPDIR set to a fresh empty folder of this worktree's scratch/, whose folder must be empty after the
run ends.  A test that leaves a folder or file behind - the run's own, a killed run's, a failed check's - fails
the check by name (exit 1).  A test whose own checks failed but whose folder is empty passed this check's
contract: it is reported as FAILED, not bad - session_dir_test's cap check flakes about 1 run in 5 that way,
and the fix's guards are what make even that flake leave nothing.  The C++ programs are looked for in the
build folders given (--build-dir, repeatable; or
SAGUARO_TEST_BUILD_TOP / SAGUARO_TEST_BUILD_QFN; or ./build and ./build/qfn) and skipped, saying so, when a
build folder names no binary.  No GPU: both visible-device variables are emptied for every child.

    python3 tools/check_tests_leave_nothing.py
    python3 tools/check_tests_leave_nothing.py --build-dir scratch/tmp144/build-top --build-dir scratch/tmp144/build-qfn
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

# (the quick tests of both suites' fix classes: the Python modules whose temp folders the fix's addCleanup /
#  atexit removals guard, and the C++ programs whose guards and stale sweeps the fix added.  Each runs alone,
#  its own TMPDIR; the list is the report's table's quick half - the slow programs stay in the suite.)
PYTHON_MODULES = [
    "test_setup_ds4",            # (the setUp roots and the ~36 mkdtemp sites' addCleanups)
    "test_setup_qwen4",          # (the module-level _scratch's atexit removal)
    "test_setup_qfn",            # (the same, and test_setup_plan's one leak was this module's)
    "test_setup_glimmer",        # (the run_mac helper's and write_cfg's roots)
    "test_setup_mm3",
    "test_setup_dash",
    "test_ds4_vision_pack",
    "test_maya_quants",
    "test_qwen4_dmtp",
    "test_settings_refusal_start",   # (the install lock's folder of its own: tests-tmp-144 step 4)
    "serve.test_img1",
    "serve.test_ds4_vision",
    "serve.test_mm3_vision",
    "serve.test_update",
    "serve.test_host_copies",
    "serve.test_model_host",
]
CPP_PROGRAMS = [
    "sm61_join_off_test",
    "ik2_gguf_ik2_test",
    "ik2_metal_engine_test",
    "direct_file_async_test",
    "ds4_engram_reader_test",
    "ds4_pool_test",
    "session_dir_test",
    "conversation_file_test",
    "idle_host_ram_test",
    "host_loop_test",
]
TIMEOUT_S = 900


def child_env(tmp: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("TMPDIR", "TMP", "TEMP", "SAGUARO_HOLD_DIR")}
    env.update({"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
                # (the hold folder lives beside the checked one: run_tests.py's own split - a hold is the
                #  product's, not the test's folder, and this check is about what the TEST leaves)
                "SAGUARO_HOLD_DIR": str(tmp.parent / (tmp.name + "-hold")),
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": os.pathsep.join([str(ROOT / "tools"), str(ROOT)]),
                "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""})
    return env


def leftovers(tmp: Path) -> list[str]:
    try:
        return sorted(p.name for p in tmp.iterdir())
    except OSError:
        return ["<the folder itself is gone>"]


def run_python(mod: str, work: Path) -> tuple[str, str]:
    tmp = work / f"py-{mod.replace('.', '_')}"
    tmp.mkdir(parents=True)
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-m", "unittest", mod], cwd=ROOT, env=child_env(tmp),
                           capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", f"{TIMEOUT_S} s"
    secs = time.monotonic() - t0
    tail = [ln for ln in (p.stderr or "").splitlines() if ln.strip()]
    verdict = tail[-1] if tail else ""
    left = leftovers(tmp)
    if left:
        return "LEFT", f"{len(left)} entr{'y' if len(left) == 1 else 'ies'}: {', '.join(left[:8])}"
    if p.returncode != 0:
        # (the check's contract is the empty folder: a test whose own checks failed and still left nothing
        #  passed it - reported, not bad; session_dir_test's cap check flakes about 1 run in 5 that way)
        return "FAILED", f"rc={p.returncode}, nothing left, {secs:.1f}s, {verdict}"
    return "CLEAN", f"rc=0, {secs:.1f}s, {verdict}"


def find_cpp(name: str, build_dirs: list[Path]) -> Path | None:
    for b in build_dirs:
        for cand in (b / name, b / "qfn" / name):
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand
    return None


def run_cpp(name: str, exe: Path, work: Path) -> tuple[str, str]:
    tmp = work / f"cpp-{name}"
    tmp.mkdir(parents=True)
    t0 = time.monotonic()
    try:
        p = subprocess.run([str(exe)], cwd=ROOT, env=child_env(tmp), capture_output=True, text=True,
                           timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", f"{TIMEOUT_S} s"
    secs = time.monotonic() - t0
    tail = [ln for ln in (p.stderr or "").splitlines() if ln.strip()]
    verdict = tail[-1] if tail else ""
    left = leftovers(tmp)
    if left:
        return "LEFT", f"{len(left)} entr{'y' if len(left) == 1 else 'ies'}: {', '.join(left[:8])}"
    if p.returncode != 0:
        return "FAILED", f"rc={p.returncode}, nothing left, {secs:.1f}s, {verdict}"
    return "CLEAN", f"rc=0, {secs:.1f}s, {verdict}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-dir", action="append", default=None,
                    help="a build folder to look the C++ programs up in (repeatable; default: the "
                         "SAGUARO_TEST_BUILD_TOP / SAGUARO_TEST_BUILD_QFN env, else ./build and ./build/qfn)")
    a = ap.parse_args()
    build_dirs = [Path(x) for x in (a.build_dir or [])]
    if not build_dirs:
        build_dirs = [Path(os.environ.get("SAGUARO_TEST_BUILD_TOP", str(ROOT / "build"))),
                      Path(os.environ.get("SAGUARO_TEST_BUILD_QFN", str(ROOT / "build" / "qfn")))]
    base = ROOT / "scratch" / "check_tests_leave_nothing"
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=str(base)))
    results: list[tuple[str, str, str]] = []
    try:
        for mod in PYTHON_MODULES:
            verdict, detail = run_python(mod, work)
            results.append((f"py {mod}", verdict, detail))
            print(f"{verdict:6}  {mod:32}  {detail}", flush=True)
        for name in CPP_PROGRAMS:
            exe = find_cpp(name, build_dirs)
            if exe is None:
                results.append((f"cxx {name}", "SKIP", "no binary in the build folders"))
                print(f"SKIP    {name:32}  no binary in {', '.join(str(b) for b in build_dirs)}", flush=True)
                continue
            verdict, detail = run_cpp(name, exe, work)
            results.append((f"cxx {name}", verdict, detail))
            print(f"{verdict:6}  {name:32}  {detail}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    bad = [r for r in results if r[1] in ("LEFT", "TIMEOUT")]
    failed_clean = [r for r in results if r[1] == "FAILED"]
    skipped = [r for r in results if r[1] == "SKIP"]
    clean = len(results) - len(bad) - len(failed_clean) - len(skipped)
    print(f"\ncheck_tests_leave_nothing: {clean} clean, {len(bad)} bad (left something behind or timed out), "
          f"{len(failed_clean)} failed their own checks but left nothing, {len(skipped)} skipped (no binary)")
    for name, verdict, detail in bad + failed_clean:
        print(f"  {verdict} {name}: {detail}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())