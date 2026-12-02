# Review of T8 (1.2.6) - serve/test_stop.py ScreenStops.test_maya_killed flaky

MERGE

Scope reviewed: `git diff 4f964d0e13e1dc9babacfe83828143d999dac82f..HEAD` = two commits
(6e950888c serve/test_stop.py 8+/1-, 327e1340d REPORT-t8-flaky-stop-test.md only).

## Verified correct

- Root cause is real and correctly diagnosed: `serve_loading()` binds and answers on the port before the
  engine exists (serve/server.py:10305-10307, "Bind the port before the engine starts... issue #20"), while the
  engine process is spawned later by the `StrataEngine` Popen (serve/server.py:2859). So `listening(port)`
  (serve/test_stop.py:432) can return with the server as the only descendant of `maya.pid` - a single
  `descendants()` sample in that window is exactly the reported `1 not greater than or equal to 2 : [<pid>]`.
  The failing assert runs **before** `maya.kill()` (serve/test_stop.py:455-458 pre-fix), i.e. it checks a
  start-up state, so the stop path is not involved; the report's "no stop-path bug" claim holds and
  serve/server.py is untouched - the right call for a test-side race.
- The fix (serve/test_stop.py:456-464) polls `descendants(maya.pid)` every 0.2 s under a 30 s deadline, the
  same shape as `StopWhileLoading.run_case` (serve/test_stop.py:333-338). The check is **not weakened**: the
  threshold `2 if FAKE_ENGINE else 1` is kept verbatim, the same `tree` feeds `assertGreaterEqual` and then
  `gone(tree)`, and on timeout the last `tree` is the assert's message, so a genuine regression still fails
  loudly with the evidence.
- Feature OFF (FAKE_ENGINE False, mock engine): `want=1`, and the server is already a live child once the
  port answers, so the loop never sleeps and the semantics are identical to the old single sample. Byte-for-
  byte no production path changed at all - the diff touches only the test file (and the REPORT);
  serve/qfn_engine.py and engines/qfn/serve/server.py are unchanged, so nothing needed the generator.
- No locks, no new threads, no stdout capture changes; the test process's own output is untouched, and the
  maya child's stdout is unpiped exactly as before - no interleaving exposure.
- The tests exercise the change: psutil 7.2.2 and regex are installed in the venv (FAKE_ENGINE True), so the
  2-process path under scrutiny is the one run.
- Evidence is genuine and re-confirmed. scratch/pre_loop_summary.txt shows run 6 FAIL with
  `AssertionError: 1 not greater than or equal to 2 : [898383]` at test_stop.py:457 (scratch/pre_run_6.log:12)
  - line 457 is the pre-fix assert (diff hunk @@ -453,8), matching the manager's mangonel failure;
  scratch/post_loop_summary.txt shows 20 PASS. Independent re-run of this review on HEAD:
  `python -m unittest serve.test_stop` x 20 -> 20 PASS, each "Ran 20 tests ... OK (skipped=1)"
  (scratch/review_run_1..20.log, scratch/review_loop_summary.txt); `serve.test_stop.ScreenStops` alone
  passes in ~0.9 s, confirming the narrow window the loop now covers. All CPU-only (fake engine); no GPU
  binary, engine, or nvidia-smi was run.
- Commits: 6e950888c contains only serve/test_stop.py, 327e1340d only the REPORT; neither has
  Co-Authored-By / Claude-Session / Assisted-by lines; the REPORT was force-added past the shared
  `REPORT-*.md` exclude, as the message says and as the house does for these files. No absolute paths
  outside the repo, no secrets in the diff.

## Nitpicks (non-blocking, no change requested)

- serve/test_stop.py:461 counts *any* two descendants, so in principle a transient non-engine child could
  satisfy `want=2` - but that is exactly the weakness the pre-fix single sample had, so this is no
  regression, and nothing in the fake-engine path spawns such a child.
- serve/test_stop.py:393 (`MayaStops.setUp`) still samples once; it is safe only because `ready:` is printed
  after the engine loads. The report flags this as an open question and leaves it - correct scoping, the
  plan names the one flaky test.

## GPU tests for the manager

None. Nothing in the diff builds or runs GPU code; serve.test_stop is CPU-only by design (fake engine).
The only suites worth a manager's box are the unchanged serve.test_stop runs themselves, already green x20 here.
