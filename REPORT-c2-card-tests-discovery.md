# C2 report - the tools suite now runs tools/card_tests' own tests (1695 -> 1849)

Base: saguaro/dev (c13dfb561). Branch saguaro/q1-c2-card-tests-discovery. CPU only, no GPU touched (no
engine, no GPU test binary, no nvidia-smi), no path outside the worktree; temp files and command output under
scratch/ (TMPDIR=scratch/tmp for every run). No serve/qfn_engine.py or server.py change, so engines/qfn owes
no re-extraction.

## What changed (one command, both suites)

`python -m unittest discover -s tools -p "test_*.py"` skipped `tools/card_tests/` because a folder without an
`__init__.py` is not a package and discovery stopped walking into it since 3.11 - the plan's 154 tests passed
only module by module. The fix is the `__init__.py` itself and nothing else:

- **tools/card_tests/__init__.py (new, commit 16a27c09f)** - house-style docstring (the folder's precedent is
  tools/saguaro_top/__init__.py, the only other package under tools/, which discovery already walked into).
  No code: no test needs a path change. Each test module puts the folder on `sys.path` itself
  (`test_card_checks.py:27`, `test_ds4_w4a8_kl.py:30`, `test_page_load.py:75`, `test_park_beside.py:36`,
  `test_park_build.py:25`), fixtures are `__file__`-based (`testdata/page_load/...`, `ROOT = parents[2]`), so
  everything works unchanged when discovery imports the modules as `card_tests.test_*`. Verified all five
  pass imported that exact way, one at a time, from the repo root with `PYTHONPATH=tools` (what discovery
  does by inserting the top-level dir): **44 + 26 + 35 (1 skip) + 39 + 10 = 154 OK** - identical numbers to
  the own-module runs, so discovery's package import changes nothing.
- **docs/RELEASE-CHECKS.md (commit f28f0a7b7)** - section 1, under the suites line: the tools command runs
  **1849** tests in full, the card_tests folder's **154** included (the count the plan asked for), said to be
  CPU-only and to write only under the ignored scratch/ or the temp dir.
- **CHANGELOG.md (commit 7912e7e2e)** - the 1.2.9-draft line for the discovery fix.
- **this report (commit with -f)** - REPORT-*.md sits on the shared exclude
  (/data/llm/maya/.git/info/exclude:28); added with `git add -f`, the house way per the X1/X2/X3/X5/X6/X10/N2b
  report precedents. test_repo_tidy (which keeps task files out of the product tree at merge - its docstring
  says they ride the task branch) ran OK before the report commit and the merge drops it, as the pattern says.

## Tests run, one at a time, and results

All with TMPDIR=scratch/tmp, venv python 3.13.5, CPU only:

1. Baseline, own-module runs (pre-change): test_card_checks 44 OK; test_ds4_w4a8_kl 26 OK; test_page_load
   35 OK 1 skip (the sandboxed chromium cannot reach a local server - said skip, W1's known box state);
   test_park_beside 39 OK; test_park_build 10 OK. Total 154.
2. Baseline `discover -s tools`: **Ran 1695 ... FAILED (failures=3, skipped=91)** - all three failures are
   PRE-EXISTING on this box, none is a card_tests test (analysis under Failures).
3. The five modules imported as `card_tests.test_*` (the discovery form): each OK, 154 total (logs above).
4. After-change `discover -s tools`: **Ran 1849 tests (1695 + 154, exact), FAILED (failures=2, skipped=92)** -
   1849 - 1695 = 154 means every card_tests test is collected; zero card_tests FAIL/ERROR lines; skipped
   91 -> 92 is exactly test_page_load's sandboxed-chromium skip joining. Failure-set diff against baseline:
   test_setup_hy4's sha256 test PASSED this run (see Failures); nothing else moved. Logs:
   scratch/baseline_discover.log, scratch/after_discover.log.
5. test_repo_tidy OK after the docs/CHANGELOG edits (no task files tracked at that point).

No test writes into the tree: `git status --porcelain` is EMPTY after the full 1849-test run (and was after
the 154 module runs). What the tests do write, and where the plan's "scratch output belongs in a temp dir"
lands: the card_tests modules write under `ROOT/scratch/<module>` or `tempfile` (TMPDIR -> scratch/tmp here)
- scratch/ is the repo's own ignored test-scratch convention (.gitignore:22 `scratch/`; the merged
tools/test_ds4_w4a8_switch.py:37, test_p40_sweep_*.py and test_rename_upstream.py use the same ROOT/scratch) -
and `__pycache__` (ignored). Nothing new is written that the own-module runs did not write before; discovery
changes paths nowhere (all `__file__`-based). I did NOT touch the modules' scratch handling: moving
ROOT/scratch to mkdtemp would break the convention every merged sibling test follows, and the tree stays
clean either way - said as a deviation note, open question 2 below.

## Failures (all pre-existing, none from this change)

- **test_maya_metal.test_server_environment_for_metal** - `serve.server.child_env` starts from `dict(os.environ)`
  and never pops GPU visibility vars for a metal config; this session runs fenced with `CUDA_VISIBLE_DEVICES=''`
  in the environment, so the key is present and the `assertNotIn` fails. Verified environmental: the module is
  OK with the var unset (and HIP/ROCR unset too). A normal release box without the var passes; it passed in
  every CI shape this doc describes. Fixing child_env would mean editing serve/server.py (+ re-extracting
  qfn_engine.py) - out of this plan's scope; left to the manager.
- **test_setup_hy4.test_files_in_place_are_checked_not_downloaded / test_setup_ling.test_model_step_checks_the_sha256**
  - timing/ordering flake pair, PRE-EXISTING, not card_tests: baseline full run failed BOTH, after-change full
  run failed only ling; standalone both modules pass repeatedly (twice in the session env, once with the GPU
  vars and SAGUARO_SWITCH unset, once with hy4-then-ling in discovery's order). They exercise
  `saguaro.py:3424 sha256_checked`, whose VERIFIED book skips the re-check when size AND mtime_ns match the
  recorded ones - the tests rewrite the file at the SAME size and expect the re-check; st_mtime_ns on this
  filesystem moves per write when measured bare, so the exact misfire under suite load is unresolved - said
  plainly as unproven. Manager ticket material, not this plan's.

## GPU tests - left to the manager

None of card_tests' 154 touch a GPU (the modules shell out only to `--help`, py_compile, a mock HTTP server and
a `--disable-gpu` chromium preflight), so nothing GPU ran or is owed by this change. The manager's list:

1. The release check itself on a normal box (no fenced CUDA_VISIBLE_DEVICES): `python -m unittest discover -s
   tools -p "test_*.py"` - expect Ran 1849, the metal test green there, and judge the two setup flakes on CI.
2. The serve suite command next to it is untouched by this change (`discover -s serve -t .`).
3. The card box's own GPU rows stay as docs/RELEASE-CHECKS.md has them: the four card checks and
   page_load.py against a live server, nightly runs, benches - none of it changed here.

## Open questions

1. child_env leaving an ambient (empty) CUDA_VISIBLE_DEVICES into a metal child env is a real, if
   environment-specific, gap - serve/server.py + re-extraction is the fix; the C2 branch does not carry it.
2. The flake pair (VERIFIED memo vs same-size rewrite) deserves its own small fix (e.g. the tests forcing
   `repack`-style re-check or the memo keying on content) - deliberately not folded into a discovery change.
3. Whether the merged release-check doc should also name the serve suite's count - the plan named only the
   tools command's; I did not count serve (the plan says run only its own modules).
4. The count 1849 is as of this branch; any test added before the merge moves it - the doc line carries the
   "since C2" attribution so a drift is traceable.
