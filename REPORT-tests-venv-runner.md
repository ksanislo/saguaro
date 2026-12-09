# REPORT-tests-venv-runner - the tools suite on the setup's .venv python, in one command

The plan (PLAN-tests-venv-runner.md): the tools tests fail under the system python (no jinja2 / no regex); give
one runner for 1.3.6 - `tools/run_tests.py` running the suite on the install's .venv python (the one the setup
creates), discovering correctly (`discover -s tools` variants die with "Start directory is not importable"), one
summary line, nonzero on failure, optional-module tests skipping with the module named instead of ERROR; update
the docs that carry the suite; CPU only. Done, in four commits plus this report. Everything below was run on this
host with `/opt/llm/saguaro/.venv/bin/python` (the install's venv) or `python3` (the system python) - no GPU test
binary, no engine, no nvidia-smi; the suite itself is CPU-only by design.

## What changed

**Step 1 (90d4c44a6) - tools/run_tests.py (new, 76 lines).** The runner:

- **Interpreter** - the .venv python the setup makes: `<checkout>/.venv/bin/python` (`Scripts/python.exe` on
  Windows), the venv `saguaro.sh` creates and `setup.py` pip-installs into (PY_PACKAGES: numpy, jinja2, regex,
  pyyaml, tqdm, requests, cmake, ninja, pillow, psutil, jsonschema). A checkout without .venv runs on the
  caller's python when it is itself a venv's (this is how the install's venv drives the suite from a worktree
  that has no .venv); otherwise it refuses, naming `./saguaro.sh --setup` (Windows: `START-SAGUARO.bat`).
- **Re-exec** - when the target is not the running interpreter, it re-execs onto it with a `SAGUARO_TESTS_VENV`
  marker (no loop: the marker and the interpreter equality both short-circuit; a half-built .venv that will not
  run fails with a message, not a traceback).
- **Discovery** - the documented command's: every `test_*.py` under `tools/`, the `card_tests` / `qwen4` /
  `saguaro_top` packages included, from the checkout, with `tools/` itself the top level. That last part is the
  plan's failure, reproduced: `discover -s tools -t .` dies with `ImportError: Start directory is not
  importable` - a start directory without an `__init__.py` is not importable as a package. The runner passes the
  absolute start and top level, so the error cannot occur.
- **Output** - the unittest progress and any failure traceback go to stderr; stdout gets exactly one verdict
  line: `tools: 2371 tests in 450.4s - 2349 ok, 22 skipped, 0 failed`. Exit is nonzero on any failure or error.

**Step 2 (a59f6ba44) - the optional-module skips, the plan's opening pair.** Under a python without the
packages, the affected tests now skip with the module named instead of ERRORing:

- `tools/test_setup_qfn.py` - the three `import serve.server as SV` sites (the two config checks' `engine_kind`
  pin and the picture refusal) are wrapped: `ModuleNotFoundError` skips the test naming it (jinja2, via
  serve.frontend). Before: `Ran 217 ... FAILED (errors=3, skipped=1)`. After, system python: `217 OK
  (skipped=4)` - the three now naming jinja2, the fourth the pre-existing ref/ skip.
- `tools/test_setup_qwen4.py` - the module-level `import qwen4_dayone` (regex, via strata_tokenizer) is guarded
  the house way (`test_setup_tui`'s shape): `D = None` plus a `skipIf` on the `DayOne` class naming the missing
  module - a module-level `raise SkipTest` was tried first and rejected: direct `python -m unittest
  tools.test_setup_qwen4` runs show it as a traceback, only discovery turns it into a skip. Guarding the import
  unmasked one more: `Bench.test_prompt` calls `maya.bench_chat`, which imports serve.frontend inside saguaro.py
  (jinja2) - guarded at the call, naming it. Before: the module failed to import at all (`Ran 1 test, errors=1`).
  After, system python: `106 OK (skipped=7)` - six naming regex, one naming jinja2 (verified with `-v`: every
  skip reason carries the module name).

**Step 3 (80648cc1e) - the test_maya_models leak, found while verifying.** A system-python
`discover -s tools` run died mid-suite with no summary (exit 1) and left a stray bare `.venv` in the checkout.
Root cause: `test_maya_models`'s `test_config_starts_that_one_without_the_question` calls `maya.main()` in-process
without `SAGUARO_SH=1` - under the system python `main()`'s re-start branch (saguaro.py:14320: `not WIN and
sys.prefix == sys.base_prefix and not SAGUARO_SH`) `os.execve`'d the real `saguaro.sh` on the checkout, which
made the `.venv` and ran the setup against the test's temp config until the missing pack stopped it
("maya-maya-l.json: the pack is missing"). The test patches `maya.say` to a no-op, so the exec was silent. Every
sibling maya test sets `SAGUARO_SH=1` (`test_maya_hip`'s `setUp` and friends); this one was the exception. Fixed
the sibling way (`patch.dict(os.environ, {"SAGUARO_SH": "1"})` + `import os` + the comment): under the system
python the module now runs `62 OK` with no `.venv` created; under the install's venv `62 OK` unchanged (the
branch is already skipped there). `SAGUARO_SH` is read nowhere else in saguaro.py (the serve hits are
`SAGUARO_SHUTDOWN_S`). The stray `.venv` (gitignored, bare - pip only, no jinja2/regex) was removed; a bare one
recreated for the attribution experiment below was removed too.

**Step 4 (85aa63296) - the docs.** `docs/RELEASE-CHECKS.md` - the page that carries the tools-suite command -
now names `python3 tools/run_tests.py` beside it: what it does (the same discovery on the checkout's .venv
python, a re-exec onto it, one verdict line, nonzero exit, optional-module skips naming the module) and why
`discover -s tools -t .` cannot work. The plan's "docs/tests' README" has no README of its own in the tree (no
`docs/README`, no `tests/README` in any branch - checked `git log --all`), so this is the page updated; if
another was meant it is a one-paragraph move. The section's two stale figures are brought to what the tree
carries today, counted collect-only under the install's venv: the suite is **2371** tests (they said 1849) with
**182** in `tools/card_tests/` (they said 154). The two strings `test_rename_upstream` pins in this file are
untouched and it re-runs green (37 OK).

## Tests run and their results

Post-change, one module at a time (the plan names `test_setup_qfn` and `test_setup_qwen4`; the others are the
verification of this report's own edits and the doc pin - listed here in the open):

| run | interpreter | result |
|---|---|---|
| `tools.test_setup_qfn` (plan-named) | system | **217 OK (skipped=4)** - was `FAILED (errors=3)`: the three name jinja2 |
| `tools.test_setup_qwen4` (plan-named) | system | **106 OK (skipped=7)** - was an import error: six name regex, one names jinja2 |
| `tools.test_setup_qfn` | install .venv | 217 OK (skipped=1) - unchanged |
| `tools.test_setup_qwen4` | install .venv | 106 OK - unchanged (the packages are there, every test runs) |
| `tools.test_maya_models` (step 3's edit) | system | 62 OK, **no .venv created** (was: the suite-killing exec) |
| `tools.test_maya_models` | install .venv | 62 OK |
| `tools.test_qfn_build_sh` (attribution, below) | install .venv | 10 OK in 0.062s (no .venv in the checkout) |
| `tools.test_rename_upstream` (the doc pin) | install .venv | 37 OK |
| runner: refusal path | system, no .venv | the message + **exit 1** |
| runner: re-exec path | system + a fake `.venv/bin/python` | the child got the script path and `SAGUARO_TESTS_VENV=1`; its exit 42 came back through the runner |
| runner: the suite, in process | install .venv | **`tools: 2371 tests in 450.4s - 2349 ok, 22 skipped, 0 failed`, exit 0** |
| the same suite again (a scratch harness with the runner's discovery, recording skips) | install .venv | identical: **2371, 0 failed, 22 skipped**, exit 0 - the green state reproduces |
| `py_compile`: run_tests.py, test_setup_qfn.py, test_setup_qwen4.py, test_maya_models.py | system | clean |

The 22 skips, every one naming its cause (from the recording harness, `scratch/skip_report.out`): 13x
`test_ds4_ref_gguf` (needs numpy, **torch** and gguf-py - torch is not in the venv), 2x `test_alloc_recovery`
(no installed model), 2x `test_smoke_profiles` (no ref-configs/), 1x `card_tests/test_page_load` (the sandboxed
chromium cannot reach a local http server), 1x `test_maya_winbuild` (Windows only), 1x `test_metal_serve` (Apple
Silicon only), 1x `test_setup_qfn` (ref/ is not in the checkout), 1x `test_win_syntax_check`
(SAGUARO_WIN_SYNTAX not set).

Baseline, pre-change, for the record: system-python `discover -s tools` died mid-suite (step 3's leak - no
summary, exit 1, the stray .venv); install-venv `discover -s tools -p "test_*.py"` ran **2371 tests, 6 failures
(all `test_qfn_build_sh.TheWrapperCallsTheOneRecipe`), 33 skipped** in 558.7s - the six are explained below.
The plan's "under the install's .venv all 380 pass" did not reproduce: the suite is 2371 tests, and the two
named modules together are 323 (217 + 106), all OK under the venv. The number is left as the author's
observation; nothing in the deliverable turns on it.

## The six test_qfn_build_sh failures - root cause, and why the suite is green now

`tools/qfn/build.sh:32` picks the python that runs `tools/build.py`: **`"$R/.venv/bin/python"` first**, then
`python3` (the test's fake on PATH), then `python`. The test drives build.sh with a fake `python3` that records
its argv - hermetic by design ("nothing builds, no compiler, no GPU, no network") - but with any `.venv` in the
checkout, build.sh uses that instead and the real `build.py` runs: its CUDA detection fails on this host (no
CUDA 12.x toolkit for the detected sm_61/sm_70 cards - this host has CUDA 13.x - and one test reached an actual
cmake/ninja configure, `build-engine.log`). That is the whole of the six failures: they appeared in the
pre-change run because the stray bare `.venv` (step 3's leak) was in the checkout. Proof both ways: with the
stray .venv present the module's tests fail with exactly that detection output; with it removed,
`tools.test_qfn_build_sh` runs **10 OK in 0.062s** (the fake python3 records the argv as intended). The suite's
green run above is without .venv in the checkout.

The inverse experiment (a bare `.venv` present, runner run): the runner - correctly, per the plan - re-execs onto
the checkout's .venv, so the suite ran on a python without the packages: 2164 collected (17 modules failed to
import on it), 70 failed, 98 skipped (`scratch/runner_run_withvenv.log`). A real setup's .venv carries
PY_PACKAGES, so this arises only with a half-built .venv; the runner runs whatever the checkout's .venv is, as
the plan says ("the same venv setup creates"). Left as is; a bare .venv recreated for the experiment was removed.

**Consequence for this host, stated plainly:** on a checkout that has a real .venv (any installed checkout -
the setup makes one), `test_qfn_build_sh`'s six wrapper tests fail here, environment-dependently (CUDA 13.x +
detected Volta/Pascal cards), and the runner exits nonzero. On CI (no GPU on the runner) they pass. This is
pre-existing and out of the plan's scope; the manager's call (below).

## GPU / environment tests left to the manager

No GPU test binary, engine or nvidia-smi was run by this task; the suite's own behavior (build.sh's detection
compiling a probe file with the toolkit it finds and listing the cards) is unchanged. For the manager:

1. `test_qfn_build_sh.TheWrapperCallsTheOneRecipe` (6): run on a host with a CUDA 12.x toolkit for the detected
   Pascal/Volta cards, or fix the test's isolation (build.sh:32's .venv preference defeats its fake python3 -
   e.g. hide the .venv for the test, or skip the wrapper tests when no toolkit can build for the detected cards).
2. `test_alloc_recovery` (2 skips): an installed model and the NVIDIA GPU detection (`gpu_present()`).
3. `test_ds4_ref_gguf` (13 skips): torch + gguf-py; the DS4 W4A8 KL card check is the manager's (the suite's
   `ds4_w4a8_kl` run passed here - its "FAIL: ... mean KL" line is expected script output inside a passing test).
4. `card_tests/test_page_load` (1 skip): a chromium that can reach a local http server.
5. `test_win_syntax_check` (1 skip): `SAGUARO_WIN_SYNTAX=<xwin dir>:<clang>` - the Windows toolchain.
6. `test_maya_metal` (class skip: Apple Silicon only), `test_maya_winbuild` (1: Windows only).

## Open questions

1. **The 380 figure** - did not reproduce (suite 2371; the named pair 323). Recorded, not chased.
2. **`test_update_cli.py:328`** (`test_the_update_continues_as_the_new_version`) - the latent sibling of step
   3's leak, by code reading only: under the system python, `main()` with `--update` and `SAGUARO_SH` unset (the
   test's `clear=True` env strips it) reaches saguaro.py:14320's `os.execve` - the test patches `os.execv` for
   the update re-exec, not `os.execve`. NOT confirmed by running it (running it unpatched risks a real `--update`
   against the checkout) and NOT fixed (unconfirmed, out of scope); the same one-line `SAGUARO_SH=1` patch would
   cover it. The sibling suites' runs under the system python should stay off this module until then.
3. **Other unguarded serve importers** - `test_alloc_recovery`, `test_config_names`, `test_ling_fit`,
   `test_setup_hy4`, `test_setup_intel`, `test_update_cli` import serve.* (jinja2) unguarded and still ERROR
   under the system python. The plan names the two guarded modules; the runner (venv) sidesteps all of them.
   Extending the step-2 pattern is follow-up work.
4. **"docs/tests' README"** - no such README exists in any branch; `docs/RELEASE-CHECKS.md` (the page carrying
   the tools-suite command) is updated. If another page was meant, it is a one-paragraph move.
5. **"(1.3.6, small)"** - no CHANGELOG line (the house convention: tool-only branches get none - the int-135
   report's rule) and VERSION stays 1.3.5-dev (bumped at release). The runner has no test module of its own (the
   plan does not ask for one; its three paths were verified by hand, above). `tools/maya_changed.py`'s PY_SUITES
   still prints the `discover` command (CI runs `discover` directly too) - left as is.
6. **The 33 -> 22 skip delta** between the pre-change install-venv run and the post-change state - not fully
   attributed. The post-change state reproduces 22 twice (runner + harness). Run #1 predated the changes and had
   the stray .venv in the checkout; the plausible candidates are machine state between the runs (the GPU-dependent
   detection skips) or .venv-era interference beyond build.sh. The six failures are fully root-caused (above);
   the skip delta does not change any result here.

## Hygiene

- Five commits, each its named paths (`tools/run_tests.py`; the two guarded test modules; `test_maya_models.py`;
  `docs/RELEASE-CHECKS.md`; this report) - no `git add -A`, no attribution lines, author from the repo's git
  config. The plan's "commit after each numbered step": steps 1-4 are the four commits; this report is the fifth.
- PLAN-tests-venv-runner.md stays uncommitted (the shared exclude names it - `git check-ignore` reports it, the
  path was not followed); this report is force-added past the shared exclude line that names it (931) - the
  house way.
- The stray `.venv` and the experiment's bare `.venv` are removed; `git status` is clean (the `__pycache__` and
  `build-engine.log` the runs left are gitignored).
- scratch/ (gitignored) holds the run logs (`disc1.log`, `venv_disc.log`, `runner_run.log`,
  `runner_run_withvenv.log`, `skip_report.out`), the recording harness (`skip_report.py`) and the tests' own
  artifacts.
- Relative paths only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; nothing outside the worktree read,
  listed or written, except running `/opt/llm/saguaro/.venv/bin/python` (the permitted interpreter) and git's own
  reporting of the shared exclude via `git check-ignore`. CPU only: no CUDA/HIP test binary, no engine, no
  nvidia-smi; the two named modules ran one at a time, and the full-suite runs are the plan's own verification
  action ("runs the tools suite with the install's .venv python").