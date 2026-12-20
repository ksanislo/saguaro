# REPORT-tools-tmp-cleanup.md

Plan: PLAN-tools-tmp-cleanup.md (base int-14j). The gate's tools left their temp dirs behind (~44 GB in the Mac's
$TMPDIR since 12-13: qwen4-long-*, qwen4-served-*, qwen4-vision-*, qwen4-longctx-*; with production's sessions
that filled the disk and a long-ctx item failed on "the session folder's cap would be crossed"). Every folder a
run makes is now removed when the run ends; a flag keeps it for debugging and prints its path then.

## What changed

1. tools/qwen4/gate_work.py - the work folders split in two:
   - the run's own folders (default_work's, under <root>/var/gate-work/<prefix><time>-XXXX) are registered as the
     run's own (_OWNED) and run_main removes them whole - the saved conversations and the logs (server.log,
     server.out, the copied config) with them - on every exit path: a return, a failure, an exception, Ctrl-C,
     SIGTERM / SIGHUP;
   - a caller's --work folder (register()) stays the caller's: its sessions/ are removed at the end as before, the
     folder itself stays;
   - set_keep (--keep-work): the run's own folders survive the run and their paths print then
     ("kept for debugging: <path>");
   - the folders were never in $TMPDIR in this tree (default_work's mkdtemp is under the install's var/, git-
     ignored, since 54ea49640) - what changed is that they now go whole at the end instead of staying behind with
     their logs; TheTmpDirPin (below) pins that no run leaves an entry in $TMPDIR, so a regression to a temp-dir
     mkdtemp fails the suite.

2. The seven served-step tools gain --keep-work (passed to gate_work.set_keep):
   tools/qwen4/long_ctx_check.py (longctx-*), tools/qwen4/long_answer_check.py (qwen4-long-*),
   tools/qwen4/served_smoke.py (qwen4-served-*), tools/qwen4/vision_smoke.py (qwen4-vision-*),
   tools/qwen4/vision_pair.py (qwen4-vpair-*), tools/qwen4/crosscheck.py (qwen4-xcheck-*),
   tools/qwen4/prepare_long_session.py (longctx-prepare-*).  The plan's $TMPDIR names are these tools' prefixes
   (long_ctx_check's is longctx-* in the tree).

3. tools/check_production_configs.py - --after-update's own work folder (gate_work.default_work's
   prod-configs-*, under var/gate-work/) is removed in a finally when the check ends; --keep-work keeps it and
   prints its path; a --work folder is the caller's and always stays.

4. tools/release_gate.py - the gate's own scratch dirs on the host:
   - scratch_cleanup_script(host, beta) removes var/gate-work/, scratch/gate-out/ and scratch/gate-soak/ under the
     beta install (bash; PowerShell on the win host; a missing install is no error; each dir removed is named).
     The step tools remove their own work folders when they end, so this is the backstop for the base and for
     whatever a hard-killed step left; the soak step's scratch/gate-soak/ (the pass-*.json replay dumps, long.out
     - consumed by the step's own verdict) goes with it;
   - run_host runs it after the steps on every verdict but an unreachable host (ssh 255: no ssh to clean it); a
     cleanup that fails is a NOTE, never a verdict change;
   - --keep-work keeps them, and propagates to the step tools' invocations (_keep_work_arg - the tools' own
     --keep-work, their paths print then), so a kept gate run keeps everything for debugging; --dry-run prints
     the removal line.  scratch/gate-out/ does not exist in this tree (the plan names it); the cleanup removes it
     when a host carries one.

5. Surveyed and already clean - no change: tools/qwen4/engram_check.py (tempfile.TemporaryDirectory context
   manager); tools/qwen4/restore_check.py (its work folder is a named log folder under /data/llm/logs, not a
   tempfile - outside the plan's scope); tools/qwen4/ckpt_reuse_bench.py, make_synthetic.py, detok.py (no
   tempfile).  The gate tools' tests all clean up after themselves already (context managers or
   tearDown/addCleanup): test_long_ctx_check.py, test_ckpt_reuse_bench.py, test_vision_smoke_saves.py,
   test_restore_check.py, test_qwen4_tools.py, test_release_gate.py, test_check_production_configs.py,
   test_gate_work.py.

## Tests

Run one at a time, CPU only, /opt/llm/saguaro/.venv/bin/python (3.13.5):

- tools.qwen4.test_gate_work - 6 OK (rewritten: a failed run's folder is seen on disk under the install with its
  session mid-run and is gone after the run; SIGTERM mid-run takes it too; --keep-work keeps it and prints its
  path; a caller's --work folder stays and loses its sessions/; TheTmpDirPin - the plan's pin: a run with TMPDIR
  named at a fresh folder leaves no new entry in it)
- tools.qwen4.test_long_ctx_check - 31 OK
- tools.qwen4.test_vision_smoke_saves - 7 OK
- tools.qwen4.test_vision_smoke_shape - 6 OK
- tools.qwen4.test_qwen4_tools - 9 OK
- tools.qwen4.test_ckpt_reuse_bench - 17 OK
- tools.qwen4.test_restore_check - 14 OK
- tools.test_check_production_configs - 14 OK (the default folder's pin follows: on disk under the tree, not /tmp,
  gone at the end; the keep pin added)
- tools.test_release_gate - 164 OK (the cleanup pins: after a PASS and after a FAIL, not on an unreachable host,
  not with --keep-work, the win script's text; the propagation pins; the bash -n pass covers the cleanup script)
- tools.test_p3_exit - 36 OK (after the _keep_work_arg getattr fix, below)
- The tools suite (python -m unittest discover -s tools), twice.  First pass: 3819 tests, 20 errors + 3 failures
  + 51 skips (scratch/tools-suite.log).  The 20 errors were all tools.test_p3_exit: _keep_work_arg read
  a.keep_work off tools/p3_exit.py's partial namespace (it embeds _step_long_ctx / _step_restart_saves /
  _step_served_smoke) - fixed with the house getattr idiom (37ae7a2db).  Second pass on the committed tree:
  3819 tests, 0 errors, 3 failures + 51 skips (scratch/tools-suite-2.log).  The 3 failures are inherited from the
  int-14j base and none names a file this plan touched:
  - tools.test_rename_upstream.RealTree x2 - the rename checks over the worktree find 38 pre-existing
    strata::/strata/ references in files this plan did not touch (rate.py, serve/test_read_rate.py,
    src/ds4/ds4_arch_defaults.cpp, ...); none of this plan's files is in the findings (grep over the failure
    output: 0 matches).
  - tools.test_repo_tidy.test_no_task_files_tracked - 26 tracked REPORT-/PLAN-*.md task files committed on the
    base (REPORT-int-14d.md ...); the test's own message: "drop them at the merge".  This report, force-added per
    the plan, joins that list at merge time (the int-1312a precedent: the merge drops the branch's task files).
- The "FAIL: the on arm's mean KL ..." line in the suite logs is the ds4_w4a8_kl tool's own stdout inside a
  passing test (a synthetic scenario running the tool's FAIL path), not a unittest failure.
- No C++/HIP/CUDA file is touched, so tools/hip_syntax_check.py is not owed by this change.

## Commits

- be39f0985 - tools/qwen4/gate_work.py + the seven tools + tools/qwen4/test_gate_work.py
- 55d12db89 - tools/check_production_configs.py + tools/test_check_production_configs.py
- 240b9cfd8 - tools/release_gate.py + tools/test_release_gate.py
- 37ae7a2db - _keep_work_arg's getattr (the suite's tools.test_p3_exit errors)

## GPU tests owed to the manager

None for this change: every file touched is a CPU-only Python tool or test, and the runs above are the whole
verification.  The cleanup itself acts on the hosts' real gate runs (the manager's schedule): under each host's
beta install, var/gate-work/, scratch/gate-out/ and scratch/gate-soak/ go after the run unless --keep-work, and
each step tool's own work folder goes when the step ends unless --keep-work.

## Open questions

1. scratch/gate-out/ does not exist in this tree - the plan names it, and the closest thing in history is the
   gate-tool-fixes-1311 lineage's <beta>/scratch/gate-out (not in this branch's history).  The cleanup removes it
   when a host carries one; if the name was meant for something else, scratch_cleanup_script's dir list is the
   one place to change.
2. The step tools' final lines still say "logs in <work>" / "logits in <work>" after the folder has gone (the
   logs are printed inline during the run; --keep-work keeps them).  Left as they were - the plan does not ask
   for a message change; say the word if the lines should name the keep flag.
3. The gate's --keep-work propagates to the five step tools that make work folders (prod-configs, served-smoke,
   restart-saves, long-answer, long-ctx); the soak step's ckpt_reuse_bench.py has no work folder (its --out is
   the gate's scratch/gate-soak/, removed after the run) and takes no flag.  vision_pair / crosscheck /
   prepare_long_session are not gate steps (manual tools) but take --keep-work directly; restore_check's work
   folder is a named log folder (not a tempfile) and engram_check's selftest folder is a context manager -
   neither needed the flag.
4. test_repo_tidy.test_no_task_files_tracked is inherited-failing on the base (26 tracked task files); the merge
   drops task files and clears it (the int-1312a precedent), this report included.