# REVIEW-RESULT - CI2 test-starting isolation (diff 433e3468..bd35e777, plan/report of the same name)

VERDICT: MERGE-WITH-NITS

Scope reviewed: `git diff 433e34680a1d39dc96f53bb1bdf85beb387b25e0..HEAD` - two commits: 99a76fbe8
(serve/server.py +11/-4, serve/test_starting.py +14/-1) and bd35e7772 (REPORT force-added past
info/exclude, as house precedent does for report files). No other file touched.

## The two diagnoses, checked against the code

- **CI's None (torn failed-load answer): the fix is real, not a timing mask.** serve/server.py:10163-10172
  now answers first and sets `failed_seen` only when the body written said `failed`. Verified on this
  interpreter that `wbufsize == 0` (socketserver.StreamRequestHandler), so `_json`'s `wfile.write`
  (serve/server.py:10095) is an unbuffered syscall: at the `set()` the whole answer is in the kernel,
  and the process ending behind it (main(): serve/server.py:11200-11203) closes gracefully over it -
  the old order set the Event before a single response byte left, so the ending could (and per the
  report's `IncompleteRead` repro, did) tear the very answer. A client gone mid-write now raises out
  of `_json` before the `set()`, the Event stays clear, and the next poll answers whole - up to the
  unchanged `failed_seen.wait(60)` at serve/server.py:11200. No timeout is raised anywhere:
  wait_health keeps its 45 s default (serve/test_starting.py:392) and the 30 s the CI test used
  (serve/test_starting.py:467). The new condition `body.get("status") == "failed"` is also more exact
  than the old `state.status` read before `health()`: the Event is set exactly when the bytes the
  supervisor saw said failed (the old order had a window where "loading" set it or "failed" did not).
- **Local Loading failure (real ROOT/.saguaro-last-good.json read back): fix is right.** `health()`
  reads the note through `read_last_good()` → `last_good_note_path()` (serve/server.py:9965, 9994-9997),
  and RealStart's children record at the real path in the child process (serve/server.py:11349), which
  only tearDown/tearDownClass (serve/test_starting.py:348-370) take back. `Loading.setUp`
  (serve/test_starting.py:71-75) patches `SV.last_good_note_path` into the test's tmpd exactly as
  `LastGood` already did (serve/test_starting.py:160-162), and cleanup order is safe (tearDown shuts
  the server before addCleanup stops the patch). No module-level cache crosses a test boundary -
  confirmed by grep: `failed_seen` exists only at serve/server.py:9872, 10171, 11200.

## Findings, by severity

1. NIT (unchanged-by-diff, adjacent to the fix): serve/server.py:11194-11203 - `--exit-on-fail`
   **without** a supervisor ends at once with no Event handshake, so a concurrent /health on that path
   can still be torn mid-write. Pre-existing (that branch never consulted the Event; per the comment
   nobody polls it), and not among the report's open questions - worth one line there next time.
2. NIT (in the diff): serve/test_starting.py:405 - `rc={p.poll()}` prints `rc=None` for a child still
   running when the poll timed out; the message's point is dead children, so `running` would read
   truer. Cosmetic.
3. PRE-EXISTING, correctly listed as open questions and out of scope: free_port's theft window
   (serve/test_starting.py:52-56, report OQ1); serve/test_load_crash.py:295-304 unlinks the real
   NOTE/SWITCH without save/restore - report OQ2, and serve/test_switch.py:119 is the same
   destructive pattern in tearDown; SAGUARO_MOCK_RELOAD_S left in the runner's env at
   serve/test_dashboard.py:32,254 - report OQ3.
   No blocking finding: none of the three is made worse by this diff.

## Brief's checklist

- **Feature-OFF / other paths unchanged**: the touched block is only the loading handler's /health;
  non-failed answers are the same `_json(503, state.health())` call, byte-identical; take_over's real
  handler untouched; the rest of the diff is test-side. No behaviour change for a successful start.
- **Locks/threads/stdout**: no lock added or nested - `_log_lock` stays taken only inside
  `_advance_progress` (serve/server.py:9916) and released before the write; Event set from the handler
  thread and waited in main() is thread-safe by design; no new print, so no stdout line interleaving.
- **Generated file**: serve/qfn_engine.py is not in the diff and cannot be - the extractor's source is
  engines/qfn/serve/server.py (tools/saguaro/extract_qfn_engine.py:9), untouched here. Re-ran it
  anyway: "153 definitions", `git status` clean - byte-identical, as the report claims.
- **Tests exercise the change**: test_health_of_a_failed_load (serve/test_starting.py:132-142) asserts
  the Event set after the full answer - it fails if the Event is set before the write or never set;
  test_a_failed_load_ends_under_llama_swap_once_its_health_saw_it covers the child end-to-end;
  the Loading isolation is exercised by every Loading test through the patched path.
- **No paths outside the repo, no secrets**: added lines use ROOT/tmpd only; nothing beyond.

## Runs here (CPU-only, stdin from /dev/null, one module at a time; no GPU touched)

- `tools/saguaro/extract_qfn_engine.py` → byte-identical, git clean.
- `python -m unittest serve.test_starting` x2: 24 tests OK each (~33 s); no `.saguaro-*.json` left.
- `python -m unittest discover -s serve -p "test_*.py" -t .`: OK, skipped=16 (the report's 1360/16),
  no leftover notes. (A few `ResourceWarning: unclosed file` lines at exit - pre-existing subprocess
  pipes elsewhere in serve's suite, present in the baseline too, not introduced here.)
- Logs: scratch/review-mod{1,2}.log, scratch/review-discover.log.

## GPU work left to the manager

None is owed by this diff (CPU-only Python; nothing built or run on a card here, per brief).
Standing card list, unchanged from the coder's report: the QFN HIP compile + ctest parity
(`tools/qfn/build_hip.sh`, CI's `qfn-hip-compile` job), and - whenever the next card session starts a
model under llama-swap - an eyeball that a failed card-side load now always answers /health until it
ends (the changed path's only visible behaviour).
