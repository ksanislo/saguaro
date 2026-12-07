# REVIEW-RESULT - win2-update (PART2-ALL item H: the stock update path on Windows)

Date: 2026-12-07 · Reviewer, unattended, CPU only · Diff reviewed: `ec20e9978..HEAD` (3 commits: 4a004e8af step 1
saguaro.py, 957af8f17 step 2 tools/test_update_cli.py, a3aed541a REPORT-win2-update.md) against PLAN-win2-update.md
and REPORT-win2-update.md.

**VERDICT: MERGE-WITH-NITS**

No correctness bug found. Linux behaviour is unchanged (traced path by path, and the 37 existing tests pass
unchanged). The three nits below are all test-hygiene / message-precision items, none blocking.

## Findings

### N1 - the new test class lacks the file's own git guard (tools/test_update_cli.py:440)

`UpdateWithAnEngineInUse` is the only FakeInstall-based class without
`@unittest.skipUnless(HAVE_GIT, "git is not installed")` - every other one that builds a FakeInstall carries it
(:146, :374, :731, :757, :837; the undecorated classes :619 and :867 build no FakeInstall and call no git). 8 of the
9 tests construct a FakeInstall, whose `__init__` runs `git init/commit/tag` with `check=True` (:60-67) - on a
machine without git they ERROR (FileNotFoundError) instead of skipping. The 9th test (the probe, :602) needs no git.
One-line fix. (Windows CI is unaffected - git is present there - but the file's own pattern asks for the decorator.)

### N2 - three of the new Windows paths are untested (saguaro.py:4012-4021, :4058-4060, :4066-4074)

The 9 tests cover the engine-side rule well (move-aside + rebuild, up-to-date move-back, refusal, build failure,
leftover clearing, Linux identity, the probe), but three new code paths have no test:

- saguaro.py:4012-4021 - the picture reader's move is refused: the engine's aside is undone (`os.replace(aside, exe)`)
  and only that config fails. Test 3 covers the refusal for the engine alone, not for the reader.
- saguaro.py:4058-4060 - the engine build fails while the reader was moved aside: the reader's file is put back by
  rename and its copy goes. Test 4 (build failure) has no reader in the config.
- saguaro.py:4066-4074 - the reader build fails after the engine was built, with the reader moved aside: the reader
  from before is back by the rename. Tests 5-6 only cover the reader's success paths.

All three are straightforward with the existing harness (the refusal test's `os.replace` mock aimed at the reader's
aside target; `compile_vision` patched to fail). The Linux-side equivalents are covered by UpdateWithAPictureReader,
and the untested branches are Windows-only, so this is a nit - but the reader-refusal undo (:4019) is the one piece
of the change that no test at all touches, and it is the piece that restores state after a failure.

Also noted, not counted: saguaro.py:4047-4049 (the failed build leaves a file at a moved-aside engine's place, so
the rollback goes through the `.update-prev` copy instead of the rename) is likewise unexercised - the fake build
either writes the engine or fails without writing - and it is the harder one to stage.

### N3 - clear_aside says "still in use" for an aside that no longer exists (saguaro.py:3908-3915)

`clear_aside` falls through to the "still in use" warning whenever `unlink` fails for ANY reason - including the
aside having been removed already (a rare race with a concurrent `--update`), where the message is misleading.
Harmless (the file is gone either way, and the next `--update` is the documented cleaner); `unlink(missing_ok=True)`
plus a re-check would make the message true.

### Observation (pre-existing, out of this diff's scope)

saguaro.py:1414 - `select_build_backend` derives no `.exe` for HY4_EXE / IK2_EXE / LING_EXE (unlike saguaro-glm,
saguaro-ds4, saguaro-mm3, qfn_exe at :933 and qfn_vision_exe at :815). Consistent with those targets not being
built or offered on Windows yet (1.3.5's notes), and the diff does not touch the function - noted only so the
manager does not mistake it for part of this change.

### Report accuracy (cosmetic)

REPORT-win2-update.md:47 cites "In do_update (saguaro.py:3987-4097)"; `def do_update` is at saguaro.py:3918 - the
cited range is the changed region, not the function. The report's other line references check out (helpers
:3864-3915, refresh_vision's moved_aside at :3781).

## What was verified (no finding)

- **Scope and generated files**: the diff is exactly 3 files (saguaro.py, tools/test_update_cli.py,
  REPORT-win2-update.md). `serve/qfn_engine.py` and everything under `engines/qfn` are untouched - no engine source
  changed, so the generated-file rule is engaged nowhere and no regeneration is needed.
- **Linux identical (feature OFF)**: `file_in_use` returns False for every file on Linux (gated on `WIN`,
  saguaro.py:3870-3871); `aside_if_in_use` returns `(p, None, None)` under `not WIN` without touching the
  filesystem (:3892-3893); `clear_aside` is a no-op on a None aside (:3906-3907). Every `aside is not None` /
  `vaside is not None` guard in do_update is then false, reducing the function to the pre-diff code - traced at
  :3994-4024 (aside/backup setup), :4038-4078 (both failure rollbacks: the rename branches are skipped, the
  `os.replace(backup, exe)` / `os.replace(vbackup, vexe)` paths are the original ones) and :4079-4093 (the success
  path's restore blocks are skipped, `clear_aside` no-ops). `refresh_vision`'s new gate (:3793) is
  `not vexe.exists() and not moved_aside` - identical to the old gate for every existing caller (the default
  `moved_aside=False`; do_update is the only caller, saguaro.py:4030). The 37 existing tests are textually unchanged
  (the test-file diff removes only docstring lines and FakeInstall lines, and `ext` defaults to "" so the exe names
  and fake_steps output are identical - tools/test_update_cli.py:56-58, :75, :108) and all pass. Test 8
  (tools/test_update_cli.py:589) pins Linux behaviour even with the probe forced to say every file is held.
- **Windows correctness, traced branch by branch**: a refused engine move fails only that config and moves on
  (saguaro.py:3994-3999); a refused reader move undoes the engine's move and fails only that config (:4012-4021);
  the rollbacks never replace over a running file - a moved-aside file goes back by the rename a running `.exe`
  allows (:4042-4046, :4058-4060, :4067-4070), and the copy is only replaced over a build artifact (:4047-4049,
  :4071-4072); the success path puts a moved-aside file back when nothing was built at its place (:4082-4087); a
  leftover aside is cleared only when nothing holds it (:3886-3891); the stamp still goes back with the engine on
  failure (:4054-4057, the #805/H2 rule unchanged). `refresh_engine` rebuilds at the config's path even when the
  file is missing (the `own`-dict membership test is path-based, saguaro.py:3666-3677 - no existence check), which
  is what the aside rule relies on. One edge traced and judged acceptable: if a failed build leaves a partial file
  at a moved-aside engine's place, the rollback restores from the `.update-prev` copy over it and the aside is left
  with its "still in use" warning - two copies of the old engine, self-healing at the next `--update`.
- **No locks, no threads, no stdout-interleaving risk**: the change adds no locking and no threads; the loop stays
  single-threaded and all output goes through the existing say/ok/warn helpers.
- **The tests really exercise the change**: every file move/copy/rename is the real one; only WIN and the probe are
  mocked (run_win, tools/test_update_cli.py:456-470); the refusal test mocks `os.replace` to raise only on the
  aside target and delegates the rest (:497-515); the probe test uses a real chmod-0444 stand-in, skipped as root
  (:602-617). FakeInstall's `ext` matches `select_build_backend`'s WIN-derived `.exe` names (:1411-1413).
- **My runs** (repo venv python, `CUDA_VISIBLE_DEVICES=` empty, `nice -n 19`, repo root, one module at a time):
  `tools.test_update_cli` - **46 tests OK** (the 37 existing + 9 new), confirming the report's headline;
  `py_compile` on saguaro.py and tools/test_update_cli.py - OK; `tools/build.py scratch/build-win2-review --print` -
  the configure/build recipe prints as before (no compiler invoked, nothing built). saguaro.py is byte-identical
  between step 1 and HEAD (`git diff 4a004e8af..HEAD -- saguaro.py` empty), so the 46-OK run at HEAD also stands
  for the report's per-commit claim about the code.
- **Engine build into a NEW dir: skipped, agreed.** The diff is Python-only - no engine source (C/C++/CUDA/HIP) in
  any of the three files - and `third_party/llama.cpp` is not in the worktree (verified), so a build would first
  fetch llama.cpp over the network and re-verify only the unchanged baseline. `tools/win_syntax_check.py`: not
  applicable - it checks engine C/CUDA sources through clang, and this diff changes none. Both listed for the
  manager below.
- **Hygiene**: each commit touches only its named path (4a004e8af saguaro.py only; 957af8f17
  tools/test_update_cli.py only; a3aed541a REPORT-win2-update.md only, force-added past the shared info/exclude
  that names it - the house way); no Co-Authored-By / Assisted-by / Claude-Session trailers in any of the three;
  the PLAN is left uncommitted; no paths outside the repo added (the tests' `tempfile.mkdtemp` is their own runtime
  temp, as in the existing classes); no secrets. Worktree clean at review time.

## GPU / Windows tests for the manager (none runnable here; the cards serve other work)

The diff has no GPU component - there is no Linux GPU regression test to run or needed. From the report's list,
all confirmed in scope:

1. On a real Windows PC with the server running: `START-SAGUARO.bat --update` - the engine is rebuilt at the
   config's path while the old engine keeps running from `<exe>.update-running`; the "still in use" warning is
   said; after the supervisor restarts, the new engine runs; the aside is gone by the next `--update`.
2. The same with a picture-reader config: the reader is moved aside and rebuilt too (moved_aside), or moves back
   when current.
3. A file locked by something that is not a running image (the rename refused): that config fails with "stop the
   server that runs it", rc 1, the install's other configs still update.
4. The write-open probe (`file_in_use`, saguaro.py:3864) on a real running `.exe` - the tests mock it; Windows is
   where it runs for real.
5. The `--update` re-exec on Windows (`os.execv`'s emulation, saguaro.py:3943): the update continues once as the
   new version's saguaro.py, and a failed config's rc 1 still reaches the operator.
6. `windows.yml`'s "Installer and tools tests" step (:95-101, continue-on-error): the new tests run there as-is
   (run_win pins WIN both ways); N1's decorator does not gate this, but the house pattern still asks for it.
7. Optional: the QFN engine build into a NEW dir (nice -n 19) - not a check of this diff (no engine source
   changed), listed because the plan names it.