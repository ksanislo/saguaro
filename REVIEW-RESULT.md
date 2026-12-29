# REVIEW-RESULT-log-size-145: the server's log does not grow without limit (fix round re-review)

MERGE

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree - verified absent; the
binding rows of ref/RULES.md were checked instead - 1.4 report-file commits via the named-path -f standing
pattern, 12-28 test cleanup, 12-29 sys.platform patching, commit hygiene - see "Checked and clean").

Verdict: MERGE. The previous review's verdict was FIX-FIRST on one HIGH finding (the server's own Vision
encoder not piped) plus four LOW/MEDIUM findings; all five are fixed here (e29859fad5, aecade15a7,
07ed4b3e5e, 1e3c3f7db1, f3190decf1), the sixth was this review's own note-and-fix-later and its deferral is
accepted (finding 6 below). Every plan item is done, every test the report names passes re-run here, and the
fix commits introduce no new finding.

Reviewed: `git diff a0a948edacebd03a6ccef31594015c2b0ac05255..HEAD` (bac9bce0e1 + report d138eaee18 + the five
fix commits + FIX-REPORT.md 12b4b6d... c90b92ae8e) against PLAN-log-size-145.md, REPORT-log-size-145.md and
FIX-REPORT.md. CPU-only re-review; no GPU anything run.

## The previous findings, verified fixed

1. **HIGH - the server's Vision encoder piped (e29859fad5): FIXED and tested.** `Vision._start`
   (serve/server.py:3421-3432) now computes `piped = logctx.needs_pipe(self.log)`, passes `subprocess.PIPE`
   as stderr when piped else the descriptor exactly as before, and pumps with `logctx.copy_lines` into the
   shared handle - the same shape as the line engine (server.py:2020-2026) and `QE.Vision`
   (qfn_engine.py:4363-4371). With `"log_max_mb": 0` `needs_pipe` is False and the off path is unchanged.
   The new `VisionEncoderGoesOnAcrossTheMoveTest` (test_log_rotation.py:195-287) stands a fake encoder under
   the real `Popen` (the test_batch_admit_fallback pattern), forces two moves, and asserts every post-move
   encoder line is whole and said once in `.log.1`, `.log.1` stays within cap + 64 (the child's writes are
   counted, not bypassing the cap), and no torn line lands in either file - the exact failure mode the old
   code had (inherited descriptor -> lines lost after the second move). This is the path the previous review
   noted no test covered; it is now covered and passes.
2. **MEDIUM - the tee's per-line flush restored (aecade15a7): FIXED.** `ServerLogTee._out`
   (server.py:12696-12705) flushes the handle after the write, inside the same `try/(OSError, ValueError)`.
   `write()` still only queues (the request path never waits on the disk); the flush is the writer thread's.
   The old `buffering=1` crash resilience is back for both `log_max_mb` states; `serve.test_disk_stall_writes`
   11 OK against it (its `SlowHandle` has the `flush`).
3. **LOW - the clamp-to-EOF readers reset after a move (07ed4b3e5e): FIXED.** All six readers now seek
   `0 if offset > size else offset` - qfn_engine.py's `start_failure_hint` (:461), `start_log_text` (:478),
   `start_log_marks` (:592), `transient_start_failure` (:613), `read_engine_stage_log` (:838) and
   server.py's `Engine._context_cost` (:2162). The normal path is unchanged (`offset <= size` seeks the same
   place); `start_log_text`'s `max(0, offset)` guard is kept. The new
   `test_the_hint_readers_read_the_new_file_after_the_move` (test_log_rotation.py:156-167) covers
   `start_log_text`/`start_log_marks` across a move - the two that returned `""`/`[]` before.
4. **LOW - `echo_requests` survives a deleted log and follows a move by inode (1e3c3f7db1): FIXED.**
   qfn_engine.py:637-657: the fresh handle is opened BEFORE the old one is closed (a failed reopen leaves
   the old handle open, so `readline` never meets a closed handle); `readline` is wrapped in
   `try/(OSError, ValueError)` reading as EOF; the move is detected by `os.fstat`/`os.stat` inode comparison
   with the size check kept as the shrink fallback. The reopen-from-0 rereads on a plain truncate are
   pre-existing behaviour, unchanged. (No test module - an infinite follower thread; verified on CPU with a
   scratch follower per the FIX-REPORT; the previous review named no test for it.)
5. **LOW - `copy_bytes` writes whole lines (f3190decf1): FIXED.** serve/logctx.py:151-165: the pump is now
   the binary twin of `copy_lines` - `iter(reader.readline, b"")`, write + flush per line - so the tee (the
   second writer on the shared handle) can only land between whole lines. The raw host pipe (`bufsize=0`) is
   wrapped in an `io.BufferedReader` so `readline` is not a syscall per byte; the `isinstance` check keeps an
   already-buffered stream unwrapped. (No test module; scratch-verified per the FIX-REPORT.)
6. **LOW - `open_log` replaces a cached handle without closing it: NOT FIXED - accepted.** This review's own
   "note-and-fix-later" (unreachable in the server's flow: `set_log_limit` is read once at server.py:13486
   before the first handle opens, so every `open_log` of the run's log gets the cached handle; a proper fix
   needs the writers to re-fetch the handle - out of proportion). The FIX-REPORT's reasoning matches; the
   note stands.

No new finding in the five fix commits: the pump threads are daemons that end when the child's pipe closes
(the existing pattern), no lock is nested (the pumps take `RotatingLog._lock` only inside `write`/`flush`),
and the off paths (`log_max_mb: 0`, no vision config, no `SAGUARO_REQUEST_LINES`) are byte-identical.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Find who writes the log per run mode, quote file:line; fix an existing limit if one failed | done (report d138eaee18; citations spot-checked in the previous round; nothing limits the log today, so step 2 adds one) |
| 2 | Cap in the one place that owns the file: default 100 MB, move to `<name>.log.1` (one older kept), no line lost/torn, engine never stopped, the open descriptor said, setting with 0 = no limit, existing big logs moved once at next start, never deleted | done - the Vision path (previous finding 1) is now piped and tested (fix 1), so every writer of the log goes through the capped handle |
| 3 | The readers (Monitor, tools, status pages) go on across the move | done - the tail/clamp readers all reset or clamp consistently after fixes 3 and 4; EngineLog/ExpertRamGaveback already restart on a shrink; tested (test_log_rotation.py:146-192) |
| 4 | List the three most frequent lines with source, say which could be once/debug; change none | done (report step 4; citations verified in the previous round; no engine file in the diff) |

Nothing required is deferred. No test changed from answered to refused; no assertion weakened (the two test
commits only ADD tests; no existing test file is in the diff).

## HIP / CUDA / GPU

The whole branch diff (`git diff --name-only a0a948edac..HEAD`: serve/logctx.py, serve/model_host.py,
serve/qfn_engine.py, serve/server.py, serve/test_log_rotation.py, docs/SETTINGS.md, the three report files)
is Python and docs - **no C, C++, CUDA or HIP file changed**, so there is no HIP part to compile (no HIP
syntax check owed, none run) and no CUDA target the change touches (no CUDA build owed, none run). No GPU
test was run here; the cards were left alone. Left to the manager (card run), the previous list plus the
fix paths:

- on a busy host the log stays at or near `log_max_mb` plus one write, and `<name>.log.1` appears when it
  moves, holding whole lines (no torn first/last line);
- the engine is never restarted by a move (no second "engine started" line, requests stream through);
- the Monitor's figures and /health's load progress keep moving across a move;
- `"log_max_mb": 0` leaves the log unlimited as today;
- with a non-elastic `"vision"` config, the encoder's stderr lines go on into the new file across a move
  (none land in `.log.1`, none are lost) - the finding-1 path, CPU-tested, owed a card confirmation;
- with the cap on, the model host's stderr lines land whole in the log across a move and the crash page
  reads them back - the finding-5 path;
- with `SAGUARO_REQUEST_LINES=1`, the request follower keeps echoing across a move - the finding-4 path.

## Tests run (CPU only, one at a time, at the final state)

- `serve.test_log_rotation` - 14 tests, OK (the 12 from the branch + the finding-1 Vision test + the
  finding-3 hint-reader test; the tests exercise the change, including the previously uncovered Vision path).
- `serve.test_qfn_logctx` - 11 tests, OK.
- `serve.test_disk_stall_writes` - 11 tests, OK (ServerLogTee's queue/drain against fix 2's per-line flush).
- `tools.test_settings_doc` - 5 tests, OK (the SETTINGS.md:2725 `"log_max_mb"` row).
- `tools/check_env_ban.py` - rc 0 (3205 reads, all in the allowlist; no new `SAGUARO_*` read).
- `python -m py_compile` on the five Python files the branch touches - OK.

## Checked and clean

- Locks: `RotatingLog._lock` never nested (write -> _rotate -> _open takes no other lock); the new pumps
  reach it only through `write`/`flush`; `ServerLogTee._lock` never held across a handle write; no nested
  acquire of a non-reentrant lock anywhere in the diff.
- Threads/stdout: one daemon pump per piped child, ending when the child's pipe closes; the tee's single
  writer thread keeps line order and now flushes per line (fix 2).
- Feature OFF (`"log_max_mb": 0`): `needs_pipe` False; the line engine, both vision encoders and the model
  host inherit the descriptor as before (server.py:3425, :2022, qfn_engine.py:1587/:4361,
  model_host.py:347-352); the tee's flush timing now matches the old `buffering=1` (fix 2).
- serve/qfn_engine.py edited directly (no generator since 12-05); no generated file touched.
- New tests remove everything they make via `addCleanup` even on failure (test_log_rotation.py:143, 220);
  no `sys.platform`-dependent rule added (os.replace/tempfile/os.stat-inode are cross-platform), so
  RULES 12-29's patch requirement does not apply.
- No paths outside the repo, no secrets in the diff; D-069: no decision by a card's product name (grep of
  the whole diff clean).
- Commit hygiene: one commit per numbered fix, each adding only its files; no Co-Authored-By /
  Claude-Session / Assisted-by lines; nothing pushed (the manager pushes).

## Notes

- RULES 1.4 keeps REPORT/review files out of the tree; the run's instructions to commit the review make the
  named-path `git add -f` the standing exception, as the coder's and previous reviews' commits do.
- This re-review wrote REVIEW-RESULT.md only (committed); no code edited. scratch/env_ban_review.out is
  this run's check_env_ban output; scratch/vision_demo.py (the previous round's demo) is left as is.