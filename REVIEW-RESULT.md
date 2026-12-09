# REVIEW-RESULT - tests-venv-runner (diff ec20e99..HEAD, 5 commits)

**VERDICT: MERGE-WITH-NITS** - the deliverable meets the plan; every claim I could check independently
reproduced; the findings below are all nits or low, none blocks a merge.

Scope reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (6 files: tools/run_tests.py new,
tools/test_setup_qfn.py, tools/test_setup_qwen4.py, tools/test_maya_models.py, docs/RELEASE-CHECKS.md,
REPORT-tests-venv-runner.md) against PLAN-tests-venv-runner.md and REPORT-tests-venv-runner.md.

## What I verified by running (the plan-named modules, one at a time, CPU only)

| run | interpreter | result | matches report |
|---|---|---|---|
| `tools.test_setup_qfn` | system python3 | 217 OK (skipped=4); the 3 new skips each name jinja2 (scratch/review_qfn_system.log) | yes |
| `tools.test_setup_qwen4` | system python3 | 106 OK (skipped=7); 6 name regex, 1 names jinja2 (scratch/review_qwen4_system.log) | yes |
| `tools.test_setup_qfn` | /opt/llm/saguaro/.venv/bin/python | 217 OK (skipped=1) - unchanged | yes |
| `tools.test_setup_qwen4` | /opt/llm/saguaro/.venv/bin/python | 106 OK - unchanged | yes |

`py_compile` clean on all four touched Python files. I did not run the full suite (450 s, not plan-named);
the runner's logic was reviewed by reading (below). No GPU test binary, engine or nvidia-smi was run.

## Code-level checks (brief's list)

- **Correctness of tools/run_tests.py** - sound. `venv_python()` (tools/run_tests.py:39) resolves
  `<checkout>/.venv/bin/python` (Scripts/python.exe on Windows) and falls back to the caller's python only when
  it is itself a venv's; `main()` (tools/run_tests.py:60) re-execs with the `SAGUARO_TESTS_VENV` marker - no loop
  (the marker and the interpreter equality both short-circuit); discovery uses `top_level_dir=tools`
  (tools/run_tests.py:50), which is exactly the documented command's shape and cannot hit "Start directory is not
  importable" (that error is `-t .` with a package-less start dir - I confirmed the claim's mechanism); the
  verdict line goes to stdout, `TextTestRunner` defaults its stream to stderr, exit is nonzero on any
  failure/error (tools/run_tests.py:57). `subprocess.run` OSError is caught with a rebuild message.
- **Feature-OFF behaviour unchanged** - the change is additive (a new runner) plus test-local guards; nothing
  in the product code paths changes. The three `serve.server` guards (tools/test_setup_qfn.py:1283, 1596, 2066)
  only fire on `ModuleNotFoundError`; under the venv (packages present) the imports succeed as before - verified
  above (217 OK skipped=1 unchanged). The `DayOne` skipIf (tools/test_setup_qwen4.py:1534) is inert when the
  import succeeds (`D is not None`); `D` is referenced nowhere outside the `DayOne` class (checked all uses).
  The `SAGUARO_SH=1` patch in tools/test_maya_models.py:228 cannot change behaviour under the venv python
  (the branch at saguaro.py:14320 requires `sys.prefix == sys.base_prefix`, false in a venv) - confirmed by
  reading saguaro.py:14320-14325.
- **Locks / threads / stdout interleaving** - no locks or threads introduced or touched; the runner keeps the
  one verdict line on stdout and all unittest progress on stderr, so interleaving is bounded as claimed.
- **Generated file** - `serve/qfn_engine.py` is not in the diff (only the 6 files above); no generated file
  changed, so the source+generator rule is not engaged.
- **Tests exercise the change** - the plan's two named modules were run under both interpreters (table above):
  under a package-less python the guarded tests now skip naming the module instead of ERRORing, which is the
  plan's requirement; under the venv everything runs as before. The runner's three paths (refusal, re-exec,
  in-process) were not re-run by me (full-suite run is the plan's verification action and out of my
  run-only-the-named-modules remit); its logic reads correctly and the report's hand-verification of all three
  is plausible and internally consistent.
- **No paths outside the repo, no secrets** - the diff introduces only ROOT-relative paths
  (tools/run_tests.py:33); the `/tmp/x` and `/bin/sh` strings in the touched files are pre-existing test/mock
  data. No tokens or keys anywhere in the diff. Single author, no Co-Authored-By/Claude-Session/Assisted-by
  trailers (checked `git log --format` trailers).
- **Docs figures** - docs/RELEASE-CHECKS.md:100 now says 2371/182; `tools/card_tests/` carries exactly 182
  `def test_` methods (counted), and the tree-wide count is 2347 defs plus generated/subTest cases - the 2371
  figure is plausible. The two strings `tools/test_rename_upstream.py:331-332` pins in that file
  ("sit on `./saguaro.sh --bench`", "`saguaro-nightly.json` in the checkout") are present exactly once each and
  untouched by the diff (verified).
- **Commits** - five, each naming only its own paths; PLAN-tests-venv-runner.md stays uncommitted (shared
  exclude), the report was force-added past the same exclude - the house way, as the report states.

## Findings by severity

**High / medium: none.**

**Low:**

1. **Half-built `.venv` gives a misleading refusal** (tools/run_tests.py:39-45): when `.venv/` exists but holds
   no `bin/python`, `venv_python()` falls through to the caller check and, on a system python, refuses with
   "no .venv in the checkout" - the directory IS there, just broken. The subprocess OSError path covers the
   exec-fails case, but not this one. A "`.venv` exists but has no python - run ./saguaro.sh --setup again"
   message would be exact. (The report's inverse experiment shows the runner does run whatever `.venv` is, per
   the plan; this is only the message.)
2. **Runner arguments are silently dropped** (tools/run_tests.py:66): `*sys.argv[1:]` is forwarded to the
   child, but `run_suite()` takes no arguments - e.g. `run_tests.py -v` passes `-v` through and then ignores
   it. Either honour the args or stop forwarding them.
3. **Six other modules still ERROR under a package-less python** (report open question 3, disclosed):
   `test_alloc_recovery`, `test_config_names` (module-level `from serve import ...` at
   tools/test_config_names.py:25), `test_ling_fit`, `test_setup_hy4`, `test_setup_intel`, `test_update_cli`
   import serve.* unguarded. The plan's sentence "tests that need an optional module skip with the module named
   instead of ERROR" is met at the runner level (the venv carries every package, so nothing ERRORs there) and
   for the plan's opening pair; extending the guard pattern suite-wide is legitimate follow-up, and the report
   says so.
4. **The latent `os.execve` leak in `test_update_cli.py:328`** (report open question 2): under a system python,
   `main()` with `--update` and `SAGUARO_SH` unset reaches saguaro.py:14320-14325 and execve's the real
   saguaro.sh; the test patches `os.execv`, not `os.execve`. Not fixed (unconfirmed, out of scope - correct
   call), but it is the same class of leak step 3 fixed, and any system-python `discover -s tools` run will hit
   it. The same one-line `SAGUARO_SH=1` patch applies. Flagging for the manager as follow-up.
5. **CI and maya_changed still run `discover` directly** (.github/workflows/tests.yml:109, tools/maya_changed.py
   PY_SUITES): the new runner is not wired into CI. The plan does not ask for it and the report discloses it;
   noted so the "one command" claim in docs/RELEASE-CHECKS.md:105 is read as the human's command, not CI's.

**Nits:**

6. **Missing trailing newline** at end of tools/run_tests.py (diff shows "\ No newline at end of file").
7. **The docstring's example verdict line shows a failing run** (tools/run_tests.py:16: "2332 ok, 33 skipped,
   6 failed" - the pre-change baseline figures) and docs/RELEASE-CHECKS.md:108-109 repeats it as the canonical
   output. A passing example ("... 0 failed") would mislead less; as is, a reader may think 6 failures are
   normal.
8. **"Exactly one verdict line on stdout"** holds only while the tests themselves print nothing to stdout; a
   test that prints would add lines. The report's harness run backs the claim for the current suite; nothing
   to fix, just the limit of the guarantee.

## GPU / environment tests left to the manager (none run here)

1. `test_qfn_build_sh.TheWrapperCallsTheOneRecipe` (6): needs a CUDA 12.x toolkit for the detected Pascal/Volta
   cards, or the test's isolation fixed (tools/qfn/build.sh:32 prefers `$R/.venv/bin/python` over the test's
   fake `python3`, so any checkout `.venv` defeats the hermetic fake - confirmed by reading build.sh:31-34).
2. `test_alloc_recovery` (2 skips): installed model + `gpu_present()`.
3. `test_ds4_ref_gguf` (13 skips): torch + gguf-py.
4. `card_tests/test_page_load` (1 skip): a chromium that can reach a local http server.
5. `test_win_syntax_check` (1 skip): Windows toolchain (`SAGUARO_WIN_SYNTAX`).
6. `test_maya_metal` (Apple Silicon only), `test_maya_winbuild` (Windows only).

## Bottom line

The plan asked for: one runner on the setup's .venv python with correct discovery, one summary line, nonzero
on failure, optional-module skips naming the module, docs updated, CPU only. All present and verified where I
could run them; the report is unusually honest (it discloses the non-reproducing 380 figure, the six
environment-dependent failures, the un-attributed skip delta and its own unguarded-sibling list). Merge after
the nits are swept at the author's discretion - none of them changes behaviour.