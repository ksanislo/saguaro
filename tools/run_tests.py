#!/usr/bin/env python3
"""tools/run_tests.py - the tools suite in one command, on the setup's own .venv python.

The suite the release check and CI run - every test_*.py under tools/, the card_tests / qwen4 / saguaro_top packages
included - needs the packages the setup pip-installs into .venv (setup.py's PY_PACKAGES: jinja2, regex, ...).  Under
the system python they are missing: tools.test_setup_qfn errors its three serve.server tests (No module named
jinja2) and tools.test_setup_qwen4 fails to import at all (no regex).  This runs the suite on the .venv python
saguaro.sh makes (Windows: START-SAGUARO.bat), discovers it the way the documented command does -
`python -m unittest discover -s tools -p "test_*.py"` from the checkout, with tools/ itself the top level, since a
start directory without an __init__.py is not importable as a package - prints one summary line, and exits nonzero
on any failure or error:

    python3 tools/run_tests.py
    tools: 2371 tests in 558.7s - 2332 ok, 33 skipped, 6 failed

The unittest progress and any failure traceback go to stderr; the line above is the run's verdict on stdout.  A
test whose optional module is missing (jinja2, regex, Textual, psutil, gguf) skips with the module named in its
reason instead of erroring - the setup's .venv carries them all, so under it they run.  CPU only: no GPU, no
engine, no network; the suite writes only under scratch/ and the temp dir.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE_DIR = "tools"                  # (the suite's folder: every test_*.py under it, the packages inside included)
PATTERN = "test_*.py"                # (the release check's and CI's pattern: docs/RELEASE-CHECKS.md, tests.yml)
MARKER = "SAGUARO_TESTS_VENV"        # (set in the child: it is the .venv python now - run the suite, do not re-exec)


def venv_python() -> str:
    """The interpreter to run the suite on: the .venv python the setup makes and pip-installs into, or - when this
    checkout has no .venv - the running python if it is itself a venv's (the caller chose one); "" when neither:
    there is no python here the suite's packages can be imported on."""
    cand = ROOT / ".venv" / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    if cand.exists():
        return str(cand)
    return "" if sys.prefix == sys.base_prefix else sys.executable


def run_suite() -> int:
    os.chdir(ROOT)                                    # (the suite runs from the checkout, as CI and the release check do)
    # the card hold (PLAN card-hold): the suite's starts read a file of its own, never the box's live hold
    os.environ.setdefault("SAGUARO_HOLD_DIR", str(Path(tempfile.mkdtemp(prefix="saguaro-tests-hold-")) / "cards.hold.d"))
    os.environ.pop("SAGUARO_HOLD_TOKEN", None)
    suite = unittest.TestLoader().discover(str(ROOT / SUITE_DIR), pattern=PATTERN, top_level_dir=str(ROOT / SUITE_DIR))
    started = time.monotonic()
    result = unittest.TextTestRunner(verbosity=1).run(suite)   # (progress and tracebacks to stderr)
    ran, failed, errored = result.testsRun, len(result.failures), len(result.errors)
    skipped = len(getattr(result, "skipped", []))
    secs = time.monotonic() - started
    print(f"tools: {ran} tests in {secs:.1f}s - {ran - failed - errored - skipped} ok, {skipped} skipped, "
          f"{failed + errored} failed")
    return 0 if result.wasSuccessful() else 1


def main() -> int:
    target = venv_python()
    if target == "":
        sys.exit("no .venv in the checkout and this python is not a venv's: run ./saguaro.sh --setup "
                 "(Windows: START-SAGUARO.bat) - it makes .venv and pip-installs the suite's packages into it")
    if target != sys.executable and not os.environ.get(MARKER):
        try:
            p = subprocess.run([target, str(Path(__file__).resolve()), *sys.argv[1:]],
                               env={**os.environ, MARKER: "1"})
        except OSError as e:
            sys.exit(f"the .venv python ({target}) would not run ({e}): run ./saguaro.sh --setup again - it "
                     "rebuilds a .venv that failed half-way")
        return p.returncode
    return run_suite()


if __name__ == "__main__":
    sys.exit(main())