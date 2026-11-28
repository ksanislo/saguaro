# FIX-REPORT - P124s review findings (REVIEW-RESULT.md), diff after bdc5130db + the review commits

One commit per finding, as asked. Order: F1, F4, F2, F5, F3 (code first, then the report that describes it).
Everything re-verified after the last fix: `tools/run_qfn_serve_tests.py test_fatal_recovery` -> **13 tests OK**,
`cmake --build scratch/qfn-cuda75 --target strata` -> Built target, `tools/saguaro/extract_qfn_engine.py` re-run
-> `serve/qfn_engine.py` byte-identical to the committed extraction, worktree clean.

## F1 (minor correctness) - the stuck-GPU gate missed two not-drained note shapes - TAKEN

Commit "P124s review F1" (`engines/qfn/src/core/verify.cpp`, `engines/qfn/include/strata/core/verify.hpp`,
`engines/qfn/serve/test_fatal_recovery.py`).

- `verify_err_stuck_gpu` (verify.cpp:517-524) now gates on the not-drained words ALONE:
  `err.find("did not finish within 5 s")`. That phrase reaches an error string only through
  `released_note(false)` (its two uses: `timed_out_note()` at verify.cpp:548 and the `x_failed_` give-up at
  verify.cpp:4670; `release_live_verifiers`'s copy at verify.cpp:471 goes to a FILE*, never to `err`), so the
  phrase is exactly the stuck-card set. The `check_external` give-up ("verify: <gather error>; ...", whose
  `x_err_` is a PLE-gather message and never says "timed out at layer") and `done()`'s "the window never
  finished" + `timed_out_note()` (verify.cpp:4991) now `_Exit(1)` at the five serve ERR paths like the timed-out
  shape, instead of unwinding `~Verifier` onto the spin kernel and letting the pump kill -9.
- Pinned with the existing fake machinery: a `gatherexit` FAKE mode prints the prefix-less
  "ERR verify: the expert table gather failed; ... did not finish within 5 s (#267)" and `_exit(1)`s; the new
  `test_a_not_drained_note_without_the_timed_out_prefix_also_ends_the_process` asserts the request ends on the
  ERR line, the engine dies, `exit_code() == 1`, and `silent_note` stays None (this shape is NOT one of the
  pump's `FATAL_PREFIXES` lines: the plain EOF ends it - no wait, no kill needed, which is why the server-side
  classifier was deliberately left alone: the self-exit makes the kill fallback moot for this shape).
- The hpp doc comment and the verify.cpp comment say the gate is the note, not the prefix.

## F4 (nit) - the two `drive.d.failed` sites tested the shown message, not `err` - TAKEN

Commit "P124s review F4" (`engines/qfn/src/program/generate.cpp`). At generate.cpp:15157 (`batch_step`) and
23372 (solo decode window): `verify_err_stuck_gpu(shown) || verify_err_stuck_gpu(err)` - when `drive.d.fail`
(a pool message) shadows the note-carrying `err`, the stuck-card gate still fires. Comments say why.

## F2 (nit) - "exit code None" wording for an engine lingering after `ended` - TAKEN

Commit "P124s review F2" (`engines/qfn/serve/server.py` + regenerated `serve/qfn_engine.py`).

- `exit_code()` polls (`proc.poll()`) before it waits: the pump's `fatal_proc.wait(ENGINE_FATAL_EXIT_S)`
  usually reaped the process already, so the code now comes back at once.
- Reload line (server.py:5212-5216): when the code is not in yet (an older engine still inside the grace), the
  line reads "the engine had stopped (exit code not reported yet: it is still ending)" instead of
  "(exit code None)".
- Not done: re-wording the nine request-site f-strings ("the engine stopped unexpectedly (exit code None)") -
  that same sentence is spoken by fakes in engines/qfn/serve/test_server.py:2191/3139 ("exit code -9"), so
  re-wording it would reach beyond this plan's named test module, and the review's fix menu was "a poll-first
  tweak OR a word in the reload line". Also left alone: the shared server's own reload line (serve/server.py:3687) - outside the
  files P124s touched, and its `exit_code()` is `serve/qfn_engine.py`'s, which DID get the poll-first.

## F5 (nit) - the fatal fakes outlive their pump by the grace; no env override - TAKEN

Commit "P124s review F5" (`engines/qfn/serve/server.py` + regenerated `serve/qfn_engine.py`).
`ENGINE_FATAL_EXIT_S` is now read from `SAGUARO_FATAL_EXIT_S` with the `shutdown_budget_s()`-style fallbacks
(bad value -> 10 s, 0 -> kill at once = the pre-P124s shape); the module value stays a plain module value so a
test can still shorten it. The comment records the review's observation (a fatal engine nothing closes idles
inside the grace until close()'s QUIT reaps it) and this closes report open question 3. Not done: shortening
the value inside the test module - `feed()`'s fake `wait()` raises `TimeoutExpired` immediately, so the
grace costs no test time, and env-before-import from a test file would depend on the runner's import order.

## F3 (nit) - the report's steps 2-3 body was uncommitted - TAKEN

Commit "P124s review F3" (`REPORT-p124s-verify-hang.md`): the uncommitted worktree body (steps 2-3 text,
build check, files/tests/open questions) is committed, updated so the report describes the FIXED tree -
F1's note-alone gate, F4's shown-or-err, F2's poll-first and the reload wording, F5's env closing open
question 3, the build result spelled out (nvcc CUDA 13.1), 13 tests - plus a short "Review fixes" section
so the reviewed range is self-describing.

## Nits/notes NOT changed (why)

- The P124x (d) / P124s comment block (server.py:946-963; "an invalidated engine now ENDS ITSELF" at 955-963):
  the review's note said it overstates until F1 lands - F1 landed, so it now reads true and needed no edit.
- The "20 s" strings at verify.cpp timed_out_note: left as-is (report open question 2: retune only after the
  step-3 diagnostics report which side stalls next time).
- serve/server.py (the shared server): not touched by P124s or these fixes; it gets the poll-first behavior
  through `serve/qfn_engine.py`.
