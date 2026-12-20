VERDICT: MERGE-WITH-NITS

Review of `git diff 28355857e62976f730b1fbaf7f67e1ee9ae9b886..HEAD` (5 commits, 14 files) against
PLAN-tools-tmp-cleanup.md and REPORT-tools-tmp-cleanup.md. Every plan item is done; the findings below are nits,
none blocks the merge. I re-ran the plan's named tests here, CPU only (scratch/review-tools-suite.log):
tools.qwen4.test_gate_work 6 OK; the tools suite 3819 tests, 0 errors, 3 inherited failures + 51 skips -
identical to the report's second pass.

## Findings

### Nits (no action owed before merge)

1. tools/qwen4/served_smoke.py:249 and tools/qwen4/vision_smoke.py:374 - the final PASS/FAIL line prints
   "logs in <work>" for a folder run_main removes moments later (unless --keep-work). Cosmetic; the report's
   open question 2 already flags it and the plan does not ask for a message change.
2. tools/qwen4/gate_work.py:72 - remove_owned's `shutil.rmtree(..., ignore_errors=True)` leaves a folder that
   fails to remove (busy file, permission) with no NOTE. Same pattern as the base's remove_sessions
   (tools/qwen4/gate_work.py:61); the plan asks for removal, not for a failure report. Best effort is fine.
3. tools/release_gate.py:314 - the win cleanup script ends `exit 0` unconditionally, so a failed Remove-Item on
   the win host never prints the NOTE the bash path prints (tools/release_gate.py:2142). Best effort by design
   ("a cleanup that fails is a NOTE, never a verdict change" - on win it is not even a NOTE).
4. REPORT-tools-tmp-cleanup.md:48-54 - the survey list does not name page_check.py, parity_load.py or
   config_names.py, the remaining tools the gate's steps invoke. I verified them clean here:
   tools/page_check.py:126's mkdtemp is removed in its own finally (tools/page_check.py:142-143);
   parity_load.py and config_names.py hold no tempfile/mkdtemp (grep over tools/). The conclusion stands,
   the list is just incomplete.

### Checked and clean (file:line)

- Cleanup placement in run_host: after the steps on every verdict but an unreachable host
  (tools/release_gate.py:2133-2142); an AWAY (exit 254) breaks and is still cleaned, and still returns 2
  (tools/release_gate.py:2117-2119, 2147-2148); a FAIL is cleaned too (pinned at
  tools/test_release_gate.py:824-831); a cleanup failure is a NOTE, never a verdict change
  (tools/release_gate.py:2138-2142); ssh errors are caught (tools/release_gate.py:2136-2137).
- Feature OFF is byte-identical: with keep_work false `_keep_work_arg` returns "" (tools/release_gate.py:290-294)
  and the step scripts differ from the base only by that interpolation (diff verified); the only new output is
  the --dry-run line (tools/release_gate.py:2286-2287) and the cleanup itself, which is the feature.
- The getattr fix is right for its cause: tools/p3_exit.py:260,274,276 embed the step generators with a partial
  namespace, so `_keep_work_arg` reads the flag with getattr (tools/release_gate.py:294); the suite re-run shows
  0 errors (scratch/review-tools-suite.log).
- gate_work lifecycle: owned (default_work's) vs caller's (--work) split at tools/qwen4/gate_work.py:27-28,32-50;
  run_main's nested finally removes sessions then owned folders on every exit path - return, failure, exception,
  Ctrl-C, SIGTERM/SIGHUP (tools/qwen4/gate_work.py:80-100); --keep-work keeps and prints "kept for debugging:
  <path>" (tools/qwen4/gate_work.py:68-70); check_production_configs removes its own folder in a finally and
  honours --keep-work, a --work folder always stays (tools/check_production_configs.py:159-173).
- The soak step's verdict is consumed inside the step (SOAKVERDICT reads $SOAK_DIR before the step exits,
  tools/release_gate.py:1116-1127), so removing scratch/gate-soak/ after the run is safe; the step's 0600 API
  key file (scratch/gate-soak/key) now goes with it - a small security improvement.
- Locks / threads / stdout: no locks introduced; gate_work's module lists are single-process (the tools run one
  per host); remove_owned's print is one line at run end - no interleaving.
- Generated file: serve/qfn_engine.py is not in the diff (all 14 changed files are .py/.md).
- Tests exercise the change and are strengthened, not weakened: the plan's $TMPDIR pin
  (TheTmpDirPin, tools/qwen4/test_gate_work.py:177-201); the whole-folder removal on the fail and SIGTERM paths
  observed mid-run (tools/qwen4/test_gate_work.py:88-127); keep-and-print (tools/qwen4/test_gate_work.py:151-165);
  the caller's folder stays and loses its sessions/ (tools/qwen4/test_gate_work.py:168-175); the gate cleanup
  pins - after PASS, after FAIL, none on an unreachable host, none with --keep-work, the win script's text
  (tools/test_release_gate.py:803-840); the prod-configs removal and keep pins
  (tools/test_check_production_configs.py:212-233). The base's "the small logs stay" assertion is replaced by
  whole-folder removal as the plan requires - stronger, not weaker. No test turned from answered to refused.
- No paths outside the repo: the cleanup script acts under $BETA on the remote host, which is the plan's own
  requirement ("the gate's own scratch dirs on remote hosts"); the tests write under the tree's scratch/.
  No secrets: nothing new printed; the soak key file is removed after the run.
- The suite's 3 failures are inherited, verified here: test_rename_upstream x2 - both finding lists name only
  files this plan did not touch (none of the 14 changed files appears in either, scratch/review-tools-suite.log
  lines 2075-2168); test_repo_tidy.test_no_task_files_tracked - 26 tracked task files on the base
  (git ls-tree 28355857), 27 at HEAD, the +1 being this plan's force-added REPORT, which the plan itself
  requires ("REPORT-tools-tmp-cleanup.md (git add -f)"); the test's own message says "drop them at the merge".
  The log's line 129 "FAIL: the on arm's mean KL ..." is the ds4_w4a8_kl tool's stdout inside a passing test
  (the unittest FAIL lines are 2075/2120/2171 only) - as the report says.
- GPU tests owed to the manager: none - every changed file is CPU-only Python, and my runs here were CPU only
  (no engine, no GPU test binaries, no nvidia-smi).
- CUDA/HIP: the plan names neither and the diff touches no C++/HIP/CUDA file, so tools/hip_syntax_check.py is
  not owed by this change - the report's statement is correct.
- Attribution and messages: no Co-Authored-By / Assisted-by / Claude-Session trailers on the 5 commits; the
  report uses named paths and plain messages.
- No BLOCKED.md owed: every step of the plan ran in this worktree and ran.

## Plan conformance

| # | Plan requirement | State | Commit |
|---|---|---|---|
| 1 | Find every tempfile / mkdtemp the gate's tools and their tests create, and remove each when its run ends (try/finally or a context manager; on success AND on failure) | done - gate_work's owned folders go whole in run_main's finally; check_production_configs' own folder goes in a finally; the survey's other tools verified clean (engram_check's context manager, page_check's try/finally, the tests' addCleanup/tearDown) | be39f0985, 55d12db89 |
| 2 | Keep a dir only when a flag asks to keep it for debugging, and print its path then | done - --keep-work on the seven served-step tools, check_production_configs and the gate itself; "kept for debugging: <path>" prints (gate_work.py:70); the gate's flag propagates to the step tools' invocations | be39f0985, 55d12db89, 240b9cfd8 |
| 3 | The gate's own scratch dirs on remote hosts (gate-out/, gate-work/): removed after a run unless kept | done - scratch_cleanup_script removes var/gate-work/, scratch/gate-out/, scratch/gate-soak/ under the beta install after every verdict but an unreachable host, named per dir; --keep-work keeps them (the report's open question 1: gate-out/ does not exist in this tree - the cleanup removes it when a host carries one) | 240b9cfd8 |
| 4 | A test pins it: a run leaves no new entry in $TMPDIR | done - TheTmpDirPin (tools/qwen4/test_gate_work.py:177-201), re-run here OK | be39f0985 |
| 5 | Tests: tools suite; the new test. CPU only | done - re-run here one at a time, CPU only: the new test 6 OK; the suite 3819 tests, 0 errors, 3 inherited failures + 51 skips (scratch/review-tools-suite.log) | all five commits |
| 6 | REPORT-tools-tmp-cleanup.md (git add -f). Named paths, plain messages, no attribution | done - committed and tracked; no attribution trailers on any commit | 0d9acf50c |

Rules checked: none touched (the change is tools-only Python; plans/arch-next/SPEC-saguaro.md is not in this worktree).