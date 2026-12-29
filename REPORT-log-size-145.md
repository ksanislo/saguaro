# REPORT-log-size-145: the server's log does not grow without limit

Plan: PLAN-log-size-145.md (base saguaro/q1-int-144). CPU + Python only, no card touched.
Commit: bac9bce0e1 (steps 2+3; steps 1 and 4 change no files - findings below, list only).

## Step 1 - who writes the log in each way to run, and whether anything limits it today

The run's log is the config's `"log"` key - the installer writes it beside the config
(`"log": str(cfg_path.with_suffix(".log"))`, saguaro.py:17849; docs/SETUP.md:336 "the engine
writes its own log to the file named by `\"log\"` in the config, `saguaro-<model>.log` beside
it by default"). One process - the server - writes it, three ways:

- **The server's own `[saguaro]` lines**: serve/server.py's main tees stdout into the file
  (`_srv_log = os.environ.get("SAGUARO_SERVER_LOG")` else `cfg.get("log")`, server.py:13475-13480;
  `tee_server_log` server.py:12775-12794 opened the handle; the queue + writer thread is
  `ServerLogTee` server.py:12660-12738).
- **The engine's stderr**: appended to the same file by the engine driver - QFN: serve/qfn_engine.py:1527
  `open(log, "a")`, wrapped in `logctx.StampedLog` (qfn_engine.py:1529), the engine's stderr read by a
  pump thread (`logctx.copy_lines`, qfn_engine.py:1573, serve/logctx.py:136-144); the line-engine
  (server.py:2007 `Engine.__init__`, `stderr=self.log` at :2019) and the model host (model_host.py:343,
  `open(self.log_path, "ab")`, `stderr=log` at :352) handed the file's descriptor to the child; the
  vision encoder too (qfn_engine.py:4346 `stderr=log`). One-shot appends: the two start refusals
  (server.py:13335, 13349) and the vision log (server.py:12844, 13565).
- **By run mode**: foreground `./saguaro.sh` (saguaro.sh:66 `exec .venv/bin/python saguaro.py "$@"`,
  which spawns `serve/server.py --config ...` at saguaro.py:9377), Windows `START-SAGUARO.bat:33`,
  a Mac (same saguaro.sh, Darwin branch), the service / supervised install (systemd: the unit's own
  StandardOutput goes to the journal, docs/SETUP.md:335-337; the config's log is written as above -
  the systemd-run shape in tools/card_tests/lowmem_minram.sh:23), and llama-swap's command (the same
  server process, docs/HY4-FLASH.md:231, docs/INKLING2.md:742; `SAGUARO_SERVER_LOG=0` keeps the tee's
  lines terminal-only, server.py:13475). All modes end at the same three appenders above.

**Nothing limits it today**: no rotation, truncation or size check anywhere in serve/ or saguaro.py
(searched: rotate/truncate/max size/logrotate - none on the log). The 1.2 GB production log beside
its config is that: three weeks of appends, no cap. No existing limit failed here, so step 2 adds one.

## Step 2 - the limit, in the one place that owns the file

`serve/logctx.py` gains `RotatingLog` / `open_log` / `set_log_limit` / `log_limit` / `needs_pipe` /
`copy_bytes` (logctx.py:147-303):

- **The setting**: the config's `"log_max_mb"` (MiB), read once in the server's main before the first
  handle opens (`logctx.set_log_limit(cfg.get("log_max_mb"))`, server.py:13471-13473). Default 100;
  `0` = no limit; an unreadable value keeps the default. It is the switch (RULES 12-28's env
  registration does not apply: no new `SAGUARO_*` read was added - `tools/check_env_ban.py` rc 0).
  docs/SETTINGS.md:2725 carries the row.
- **The move**: at the cap the file moves to `<name>.log.1` - one older file kept, the move replacing
  what it finds (`os.replace`, atomic) - and a new file of the same name starts (RotatingLog._open /
  ._rotate). The move happens between whole writes under one lock, so no line is lost or torn; the
  log may overshoot the cap by at most one write.
- **The open descriptor**: the writers hold the RotatingLog object, never the file's descriptor. The
  engine's own output goes on into the new file because its stderr no longer inherits a descriptor:
  where a cap is on, the child's stderr is a pipe and a pump thread (logctx.copy_lines for the text
  drivers, the new copy_bytes for the model host's binary stream) writes it into the shared handle,
  which reopens the new file at the next write. QFN was already piped (its StampedLog mode); the
  line engine (server.py:2013-2027), the vision encoder (qfn_engine.py:4341-4353) and the model host
  (model_host.py:346-360) now pipe too when the cap is on, and pass the descriptor as before when
  `"log_max_mb": 0`. A write after close() reopens the file, so the server's tee outlives the engine
  stops that close the handle (qfn_engine.py:1634, 4146).
- **One handle per path**: `open_log` shares one RotatingLog per absolute path for the process -
  the tee, the engine driver, the vision encoder, the line engine and the model host all append
  through it, so the size is counted once and the move never happens under another writer's feet.
- **Existing big logs**: a log past the cap moves once at the next start - at the first `open_log` of
  the path, which is the server's tee at startup (RotatingLog._open: getsize > cap -> os.replace to
  `.log.1`) - and is never deleted.

## Step 3 - the readers go on across the move

- The Monitor's incremental log readers already restart when the file shrinks under them -
  `engine_stats.EngineLog.poll` (engine_stats.py:190-192) and `ExpertRamGaveback.poll`
  (server.py:1920-1921) reset their position and re-read the new file; each line is still counted
  once. Covered by a test (test_log_rotation.ReadersGoOnAcrossTheMoveTest).
- The fixed-offset readers now clamp to the file's current size and read the new file from its start
  when it moved: qfn_engine.py's start_failure_hint (:460), start_log_text (:477), start_log_tail
  (:491), start_log_marks (:590), transient_start_failure (:612), narrate_start (:700),
  read_engine_stage_log (:826) and echo_requests (:641, the SAGUARO_REQUEST_LINES follower reopens
  the moved file); server.py's narrate_start (:1852), engine_log_tail (:1890, the crash page's
  tail), _context_cost (:2160) and LoadState._advance_progress (:11979, /health's load progress);
  model_host.py's _ended_early (:417). The tail readers that clamp with `max(0, tell - N)`
  (death_note's, last_log_line's, the report's 2 MB window, server.py:5873-5880) needed no change.
- The tools that take the log's path as an argument (tools/saguaro/check_monitor.py, tools/soak_report.py,
  tools/measure/agent_gaps.py) read the file by name and are unaffected; after a move they read the
  new file (the older one is at `<name>.log.1`).

## Step 4 - the three most frequent lines of a busy Qwen host (list only; none changed)

1. **"saguaro verify: captured the %d-token window (upload %s, sync %s)"** -
   engines/qfn/src/core/verify.cpp:3389 (and its batch twin "captured the batch window over slots
   %s", verify.cpp:4783). One line per captured graph window: every new window shape on a busy host
   captures one. The server already consumes the count (`graph_captures`, engine_stats.py:281-283),
   so the raw line could be said once per start, or moved to the verify-trace level: its upload/sync
   verdict matters only when it is not "no error", and the failure text rides in the same line.
2. **"saguaro prefill: KV staged this read: %.0f ms on stream, %.2f GiB copied host->VRAM in %lld
   layer pass..."** - engines/qfn/src/prefill/prefill.cpp:6853. One line per prompt read: the most
   frequent per request on a busy chat host. Could be a debug level, or folded into the request's
   summary line, which already carries the staged figures (generate.cpp:12254 ", KV staged from RAM:
   ...").
3. **"turn save (main): %zu tokens, %llu MiB written, ... in the background; the capture took the
   serve thread %.0f ms"** - engines/qfn/src/core/session_dir.cpp:785-792 (the plan's "turn save:
   conv: ...": the job's label is the place, "main" / "slot N", session_dir.hpp:59; the conversation
   rides the `turn_saved` note at session_dir.cpp:795, which the server re-says as "[saguaro]
   sessions: saved ... conversation after its turn ...", serve/qfn_engine.py:913-914). One line per
   turn save. Could be said once per conversation, or at debug level: /metrics already keeps each
   place's last save (qfn_engine.py:2065-2069 `turn_saves`).

## Files changed

- serve/logctx.py - RotatingLog, open_log (one handle per path), set_log_limit/log_limit ("log_max_mb"),
  needs_pipe, copy_bytes; the module docstring's cap bullet.
- serve/server.py - the config's "log_max_mb" read at the start; tee_server_log, Engine.__init__,
  the two vision vlog opens and the four log readers above.
- serve/qfn_engine.py - the driver's log through open_log (piped when capped), the seven readers above,
  Vision._start_reader's stderr pump.
- serve/model_host.py - the host's stderr through the capped handle (binary pump) when the cap is on.
- docs/SETTINGS.md - the `"log_max_mb"` config-key row.
- serve/test_log_rotation.py - new: 12 CPU tests (the move, one older file kept and replaced, whole
  lines including one longer than the cap, 0 = no limit, the existing-big-log start move, the shared
  handle and reopen-after-close, set_log_limit's parsing, needs_pipe, str+bytes alike, and the three
  reader shapes across a move). Every file the tests make is removed by addCleanup even on failure.
  No sys.platform dependence (os.replace + tempfile work on Linux, macOS and Windows alike).

## Tests run (CPU only, one at a time)

- `serve.test_log_rotation` - 12 tests, OK (new module).
- `serve.test_qfn_logctx` - 11 tests, OK (logctx's stamps/streams/event log unchanged).
- `serve.test_disk_stall_writes` - 11 tests, OK (ServerLogTee's queue/drain against the new handle).
- `tools/test_settings_doc.py` - 5 tests, OK (the SETTINGS.md row).
- `tools/check_env_ban.py` - rc 0 (3205 reads, all in the allowlist; no new env read was added).
- `python -m py_compile` on all five edited Python files - OK.

## HIP / CUDA / GPU

No engine, GPU or C++ code was touched (Python and docs only): **no HIP check and no CUDA build are
owed** for this branch. No GPU test is owed beyond the manager's soak. What a card run must show
(added to the manager's list): on a busy host the log stays at or near 100 MB plus one line,
`<name>.log.1` appears when it moves and holds whole lines (no torn first/last line), the engine is
never restarted by a move (no second "engine started" line, requests stream through), the Monitor's
figures and /health's load progress keep moving across a move, and `"log_max_mb": 0` leaves the log
unlimited as today.

## Open questions

- A partial print segment (StampedStdout splits a print's pieces) landing exactly at the cap puts a
  lone newline at the top of the new file - cosmetic, at one boundary per 100 MB; every line-oriented
  writer (the pumps, StampedLog, the refusals) keeps lines whole by construction.
- With the cap on, the line engine / model host / vision encoder's stderr goes through a Python pump
  thread: a stalled disk now backs the pipe up to 64 KiB before the engine feels it, where the direct
  descriptor blocked the engine's write at once. Same stall, slightly buffered - noted, not measured.
- The one-shot refusal lines (server.py:13335, 13349) still append plainly: they run before the limit
  is read and write one line each; a 1.2 GB log gets one more line before the start move happens.
- RULES 12-28's "OFF until measured" vs the plan's default-100 MB: the plan sets the default, so the
  cap is on by default; `"log_max_mb": 0` is the off switch per host.