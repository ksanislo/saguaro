# FIX-REPORT-log-size-145: the review's findings, fixed

Fixes for REVIEW-RESULT-log-size-145 (verdict FIX-FIRST) against PLAN-log-size-145.md. Base
saguaro/q1-int-144; the branch's code is bac9bce0e1 + the report d138eaee18. CPU + Python only, no
card touched, nothing pushed. One commit per numbered finding below; FIX-REPORT.md itself committed
last (named-path -f past the shared git-dir exclude - RULES 14 keeps report files out of the tree, the
run's instruction to commit the report is the standing exception, as with REPORT-log-size-145.md).

Five of the six findings are fixed; the sixth is the reviewer's own "note-and-fix-later" (finding 6,
why not fixed below). The one FIX-FIRST finding (1, HIGH) is fixed and tested.

## Findings and what was done

### 1. HIGH - the server's Vision encoder was not piped: its lines were lost across a move, .log.1 grew past the cap -> FIXED (e29859fad5)

The review: serve/server.py's `Vision._start` (the common, non-elastic `"vision"` path) passed the
capped `RotatingLog` itself as the child's `stderr`; the child inherited the descriptor, so after
`RotatingLog._rotate`'s `os.replace` its lines kept landing in the moved inode (`.log.1`, past the
cap) and were lost when `.log.1` was replaced at the next move. `qfn_engine`'s `QE.Vision` was already
piped; this class was missed.

Changed: `Vision._start` (serve/server.py:3421-3432) now mirrors the pipe the line engine and
`QE.Vision` already use - `piped = logctx.needs_pipe(self.log)` (server.py:3423); the encoder's
`stderr` is `subprocess.PIPE` when piped else the descriptor as before, and a pump thread
`logctx.copy_lines(self.proc.stderr, self.log)` carries its lines into the shared handle (the same
shape as qfn_engine.py:4363-4371 and server.py:2020-2026). With `"log_max_mb": 0` `needs_pipe` is
False and the descriptor is inherited unchanged.

Test: serve/test_log_rotation.py gains `VisionEncoderGoesOnAcrossTheMoveTest` (test_log_rotation.py:195)
- a fake encoder (the test_batch_admit_fallback pattern: `sys.executable` + a script under the real
`Popen`) writes its stderr lines across two moves. It asserts every line after the first move is whole
and said once in the file the move kept, `.log.1` stays near the cap (the child's lines are counted,
not bypassing it), and no torn line lands in either file. Confirmed to FAIL on the old code
(`.log.1` grew to 566 bytes over a 400-byte cap - the child's writes bypassing it) and to PASS with
the fix. This is the path the review noted no test covered.

### 2. MEDIUM - the tee's handle lost line buffering (affected the OFF path too) -> FIXED (aecade15a7)

The review: the old tee opened the log line-buffered (`buffering=1`, every line on the file at once);
PLAN-log-size-145's shared `RotatingLog` is block-buffered (`open(path, "ab")`) and
`ServerLogTee._out` never flushed the handle per line - only `drain()` did. A killed/stuck server
(the tee's whole reason to exist) could lose up to one buffer (~8 KiB) of its last lines, for both
`log_max_mb` states. The tee's own `flush()` comment already said "the writer flushes after every
line"; the code did not.

Changed: `ServerLogTee._out` (serve/server.py:12696-12705) flushes the handle after the write
(server.py:12699). One writer thread, one line at a time - `write()` still only queues (the request
path never waits on the disk); the writer thread already pays the write's cost, so the flush is the
cost `buffering=1` paid anyway. The shared `RotatingLog` is left as-is: the pumps already flush per
line and the tee was the one writer that lost its flush.

### 3. LOW - the clamp-to-EOF readers read nothing after a move instead of the new file's start -> FIXED (07ed4b3e5e)

The review: the start hint / marks / stage / cost readers clamped their seek with `min(offset, size)`,
so after a move (the offset past the new file's end) they read from the new file's END, i.e. nothing -
a start that fails after a move loses its failure hint / stage lines / VRAM cost. The tail readers
already reset to 0 on a shrink; these did not. Not a regression (the old code also read empty past
EOF), hence LOW.

Changed: each of the six readers now seeks `0 if offset > size else offset` - the same one-line reset
the tail readers use. The normal path (`offset <= size`) is unchanged (`min(offset, size) == offset`
there):
- serve/qfn_engine.py: `start_failure_hint` (:462), `start_log_text` (:479), `start_log_marks` (:593),
  `transient_start_failure` (:614), `read_engine_stage_log` (:846);
- serve/server.py: `Engine._context_cost` (:2163).

Test: serve/test_log_rotation.py's `ReadersGoOnAcrossTheMoveTest` gains
`test_the_hint_readers_read_the_new_file_after_the_move` (test_log_rotation.py:156) - `start_log_text`
and `start_log_marks` read the new file's content across a move (they returned `""`/`[]` before).

### 4. LOW - echo_requests could die on a narrow race, and stall on a moved file -> FIXED (1e3c3f7db1)

The review: the `SAGUARO_REQUEST_LINES` follower had two narrow faults - (1) a `f.close()` that
succeeded with the `open()` after it raising (the log deleted in between) left `f` closed, and the
next `f.readline()` raised `ValueError`, uncaught (only `OSError` was), killing the thread with a
traceback; (2) the reopen test `getsize < f.tell()` never fires if the new file grows past the old
position before the reader's next EOF check, so a move could be missed.

Changed: `echo_requests` (serve/qfn_engine.py:637-657) - the fresh handle is opened BEFORE the old one
is closed (a failed reopen leaves the old handle open, so readline never meets a closed handle);
readline is wrapped in `try/(OSError, ValueError)` so a vanished log reads as EOF instead of killing
the thread; and the move is detected by an inode comparison (`os.stat(log).st_ino` vs the inode the
handle was opened on, qfn_engine.py:639), with the size check kept as a fallback for a file that
shrinks under the reader.

Verified on CPU with a scratch follower (no existing test module - an infinite follower thread; the
review named no test for this finding): it echoes the pre-move line, follows the move into the new
file (inode), survives the log being deleted out from under it, and picks the file up again when the
server recreates it - no traceback.

### 5. LOW - copy_bytes could tear lines when writers interleave -> FIXED (f3190decf1)

The review: the model host's pump (`logctx.copy_bytes`) wrote raw 64 KiB chunks into the shared
`RotatingLog`; a chunk can end mid-line and the server's tee - a second writer on the same handle -
can land between chunks, splitting the engine's line. Before PLAN-log-size-145 the child's own
`write()` syscalls were atomic per line.

Changed: `copy_bytes` (serve/logctx.py:151-164) is now the binary twin of `copy_lines` - it reads
lines (`reader.readline`, `b""` sentinel) and writes+flushes each, so every write is a whole line and
the tee can only land between whole lines. The host's pipe is raw (the model host runs with
`bufsize=0`) and a raw `FileIO`'s `readline` is a syscall per byte (measured ~34x slower than
buffered: 1 MB in 0.87 s vs 0.026 s), so the stream is wrapped in an `io.BufferedReader` for
readline's sake (logctx.py:158; `import io` added at logctx.py:19). The per-line flush matches
`copy_lines` and keeps the host's lines on the file at once - the crash page (`_ended_early`) reads
them back, and without it they would sit in the shared buffer until the tee's next flush incidentally
pushed them.

Verified on CPU with a scratch pump: lines spanning the 64 KiB boundary (up to 80022 bytes) land
whole. `copy_bytes` has no existing test module; the review named no test for this finding.
serve.test_qfn_logctx 11 OK (the logctx module the change lives in).

### 6. LOW - open_log replaces a cached handle without closing it -> NOT FIXED (the reviewer's note-and-fix-later)

Why not fixed: the review itself classes this "Note-and-fix-later", and I am carrying that out. It is
unreachable in the server's flow - `set_log_limit` is read once in main before the first handle opens
(server.py:13486), so every `open_log` of the run's log passes the same `max_bytes` and the
cached handle is returned (logctx.py:265-279); the replace-without-close path needs the limit to
change mid-process or a caller passing an explicit `max_bytes` for a path already open. And a naive
fix is incomplete: closing the old handle does not retire the writers that still hold it - a `write`
after close reopens the OLD object with the OLD `max_bytes` (logctx.py:234-235), so two handles on one
file can still coexist. Retiring them properly means the writers re-fetch the handle, a change across
the tee, the engine driver, the vision encoder and the model host - out of proportion for a path the
server never takes. Left as the review left it: noted, not fixed.

## Tests run (CPU only, one at a time; no GPU anything)

The plan's test modules, re-run at the final state:

- `serve.test_log_rotation` - 14 tests, OK (12 from the branch + the two new ones: the Vision encoder
  path of finding 1 and the hint readers of finding 3).
- `serve.test_qfn_logctx` - 11 tests, OK (logctx's stamps/streams/event log, and the module holding
  the finding-5 `copy_bytes`).
- `serve.test_disk_stall_writes` - 11 tests, OK (ServerLogTee's queue/drain against the finding-2
  per-line flush; its `SlowHandle` mock has the `flush`).
- `tools.test_settings_doc` - 5 tests, OK (the SETTINGS.md `"log_max_mb"` row, unchanged by these fixes).
- `tools/check_env_ban.py` - rc 0 (3205 reads, all in the allowlist; no new `SAGUARO_*` read added).
- `python -m py_compile` on all five Python files the branch touches - OK.

No test changed from answered to refused; no assertion weakened. The new tests remove everything they
make via `addCleanup` even on failure (RULES 12-28). No `sys.platform`-dependent rule added (the fake
encoder is `sys.executable` + a script; `os.replace`/`tempfile`/`os.stat` inode are Linux/macOS/Windows
alike), so RULES 12-29's patch requirement does not apply.

## HIP / CUDA / GPU

The whole branch diff (`git diff --name-only a0a948edac..HEAD`: serve/logctx.py, serve/model_host.py,
serve/qfn_engine.py, serve/server.py, serve/test_log_rotation.py, docs/SETTINGS.md, the report) is
Python and docs - **no C, C++, CUDA or HIP file**. There is no HIP part to compile and no CUDA target
the change touches, so **no HIP syntax check and no CUDA build are owed** and none were run (there is
nothing to run them on). No GPU test was run here; the cards were left alone.

Left to the manager (card run), the review's list plus what these fixes add:

- on a busy host the log stays at or near `log_max_mb` plus one write, and `<name>.log.1` appears when
  it moves, holding whole lines (no torn first/last line);
- the engine is never restarted by a move (no second "engine started" line, requests stream through);
- the Monitor's figures and /health's load progress keep moving across a move;
- `"log_max_mb": 0` leaves the log unlimited as today;
- with a non-elastic `"vision"` config, the encoder's stderr lines go on into the new file across a
  move (none land in `.log.1`, none are lost) - the finding-1 path, now piped and CPU-tested, owed a
  card confirmation;
- with the cap on, the model host's stderr lines land whole in the log across a move (no torn line)
  and the crash page reads them back - the finding-5 path;
- with `SAGUARO_REQUEST_LINES=1`, the request follower keeps echoing across a move and is not killed
  by the rotation - the finding-4 path.

## Notes

- serve/qfn_engine.py has no generator (edited directly, per the standing note); no generated file
  touched.
- Commit discipline: one commit per numbered fix (e29859fad5, aecade15a7, 07ed4b3e5e, 1e3c3f7db1,
  f3190decf1), each `git add`-ing only the files it changed (never `git add -A`); no Co-Authored-By /
  Claude-Session / Assisted-by lines; nothing pushed. Work stayed in the worktree, relative paths
  only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; scratch files under
  scratch/ (gitignored) and removed.