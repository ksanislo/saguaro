# REVIEW-RESULT - P126a CLI monitor (`git diff f2e39c87..aed5ed7e`)

**MERGE-WITH-NITS**

Range: 15 commits, 7 files, +2801 (saguaro.sh +14; serve/testdata/metrics-sample.json, tools/monitor.py,
tools/test_monitor.py new; README/CHANGELOG/FIX-REPORT docs). The prior review's six FIX-FIRST findings are all
genuinely fixed and pinned (verified below); what remains is five low-severity nits and two informational notes.
`python -m unittest tools.test_monitor` -> **34 tests, OK** (the plan's only module; run twice, also with
`/opt/llm/saguaro/.venv/bin/python`).

## Verified (the brief's checks)

- **Never-wake.** `cycle()` fetches exactly two URLs - `<root>running` and `/metrics` (tools/monitor.py:536-562,
  517-521); no `/health` anywhere. Gate semantics match the web line-by-line (serve/web/server.js:186-200, 229):
  404/401/403 and an answer that is not `{"running": [...]}` -> no gate, poll as today; a blip (exception, or a
  status other than 200/401/403/404) keeps the last gate; "off" AND "loading" gate; the gate waits 5 s
  (tools/monitor.py:542-551). Probed by hand: stale-off + a later 404 -> gate drops and the metrics poll
  resumes (the web's documented "no gate: poll as today"); /running 500 -> gate kept. `endpoints()` agrees with
  what `cycle()` asks, pinned by asserting the asked-URL list EQUALS `endpoints()` (tools/test_monitor.py:325).
  `swap_probe` mirrors `swapAt` (serve/web/server.js:173-174): no false hit on `/myupstream/x`, `%20` decoded.
- **Producers agree with the sample.** Every field the renderers read exists in the real `Service.metrics()`
  (serve/server.py:5067-5162): `live.chats` rows per `_chats_list` (serve/server.py:4852-4886) incl. the
  queued-row `elapsed_s` and the `state` values it can hold; `live.conversations` never says `queued`
  (serve/server.py:3315-3330, RequestStat.view serve/server.py:4975-4985 - 9fc6a54c's claim holds);
  `requests[0]` is newest-first (serve/server.py:5158 `hist[::-1]`) and carries `output_tokens`/`duration_s`/
  `decode_tok_s` (serve/server.py:6782-6799); `totals.peak_decode/_prefill` (serve/server.py:3400-3401);
  `tiers.now.vram_used/vram_slots` (STAT); `savings` = `usd/start_usd/priced` (serve/savings.py:604-610);
  history series `tok_s/prefill_tok_s/gpu_util/...` are exactly telemetry's list (serve/telemetry.py:1098-1099).
  Fix 2's claim checked at the source: `gpu_map.view()` emits `total`+`free` and NO `used`
  (serve/gpu_map.py:143-145), and the web's math is `total - free` (serve/web/monitor.js:652) - monitor.py:351-353
  now does the same. Fix 3 checked: the per-card `gpus` list appears only with 2+ cards and the flat `gpu_*`
  keys are always written (serve/telemetry.py:1030-1046) - monitor.py:381-385 reads the flat shape.
- **Feature OFF byte-identical.** The only pre-existing code file touched is saguaro.sh, purely additive: the
  branch is one `if [ "${1:-}" = monitor ]` inserted after the existing `cd` (saguaro.sh:9-18), `sh -n` clean,
  every other invocation falls through to byte-identical lines. No serve/, no engine, no web changes.
- **Locks/threads/stdout.** tools/monitor.py is single-threaded, no locks, one process (exec'd); no new
  interaction with the server's `status_lock` (server files untouched); the live redraw has a single writer to
  its own stdout - no interleaving surface. Fix 4 verified in the code: lines joined with `\n`, the LAST line
  `ESC[K` + `ESC[J` and no trailing newline (tools/monitor.py:603-606) - a full-height frame cannot scroll, and
  the clear-to-end-of-screen erases a shrinking frame's leftovers.
- **Generated file.** `serve/qfn_engine.py` is not in the diff (nothing to re-extract); engines/qfn and
  tools/saguaro untouched.
- **Tests really exercise it.** The gate is asserted on the URLs actually asked (mocked `get_json`,
  tools/test_monitor.py:282-327), the renderers on real strings against the sample, `--once` exit codes on four
  failure shapes; `main()` is driven through the Once tests. No sockets.
- **No paths outside the repo, no secrets.** Only relative paths + `__file__`/tempfile in tests; the fixture's
  former home path is gone (`storage.path: /models/glm-5.3-flash`); the key is read from `--key FILE` and goes
  only into the one Authorization header (tools/monitor.py:457-474), never printed. Commits: 15 small focused
  steps, no Co-Authored-By/Claude-Session/Assisted-by lines.

## Nits (low) - none blocks the merge

1. **`--once` through a pipe is height-cut.** `main` always passes the terminal height into `cycle` ->
   `render_screen`'s `lines[:height]` (tools/monitor.py:600, 427-428). Through a pipe there is no tty, so
   `shutil.get_terminal_size((100, 32))` falls back to 32 (tools/monitor.py:598): a frame taller than 32 lines
   (many GPUs/conversations; the sample is 27) is silently cut for scripts. Cut only when `live`.
2. **`render_unloaded`/`render_error` ignore `height`** (tools/monitor.py:432-449): they always return
   header+card (~6 lines). On a terminal shorter than that - or with `--once` piped into a 5-line `$LINES` -
   the full-height frame scrolls once, the very failure mode fix 4 removed elsewhere. Clamp like
   `render_screen`.
3. **`--once`/pipe output ends with a stray blank line.** The `finally` writes `"\n"` unconditionally
   (tools/monitor.py:616-619); for a live terminal that is right (after the cursor restore), for a pipe it adds
   an empty line after the frame.
4. **`http_get` lets `http.client.HTTPException` through** (tools/monitor.py:475-485 catches HTTPError,
   OSError, ValueError): a proxy that answers with non-HTTP (`BadStatusLine`, `RemoteDisconnected` is OSError -
   fine - but e.g. a plain `BadStatusLine`) kills the monitor with a traceback instead of the "the server did
   not answer" card. Add `http.client.HTTPException` to the tuple.
5. **Cards overflow under width 4.** At width 3 the body row is 4 cells (`"|" + " " + clip(w-4) + " " + "|"`),
   one wider than the frame and the terminal - wraps (measured; tools/monitor.py:210). Pinned only at
   40/20/10 (tools/test_monitor.py:138). Pathological but a `min(width, ...)` clamp or an early "terminal too
   narrow" line would finish what 246f94cbe started.

## Informational

6. **The live-redraw fix itself has no test.** Fix 4's frame sequence (`ESC[H` ... `ESC[K`+`ESC[J`, no trailing
   `\n`) is verified only by the coder's manual scratch check (scratch/check_screen.py); every test path
   (Once, Renderers) is non-live. A pin would drive `main()` with a fake tty (`isatty` mocked) and assert the
   written bytes - the fix is exactly the kind that regresses silently.
7. **Fixture residue the producers never send** (the same class 9fc6a54c cleaned): `requests[0]` carries
   `model`/`model_label`/`state`, keys the finished-request row never writes (serve/server.py:6782-6799), and
   the `gpu_map` row carries `pci`, which `view()` never emits (serve/gpu_map.py:143-152). Nothing in the
   monitor reads them, so behaviour is unaffected; dropping them would make the sample fully producer-true.

## Deviations noticed (documented, accepted)

- `FIX-REPORT.md` is committed although it is named in the repo's own exclude list - stated and justified in
  that file (fix-report commit aed5ed7e); REPORT-*.md stays worktree-only per repo policy.
- The docstring line refs drift a little (e.g. "serve/telemetry.py:1030-1046" for a 1026-1046 region,
  tools/monitor.py:383) - cosmetic.
