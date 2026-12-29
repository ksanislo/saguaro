# REPORT-page-tests-144 - the chat says why a turn stopped at the tool limit (#71), test_multi runs on Windows (#73)

Plan: PLAN-page-tests-144.md (base saguaro/q1-int-144, release 1.4.4). Two commits: 091f814d27 (step 1, #71) and
08c677fe96 (step 2, #73). CPU-only throughout; no GPU of any kind touched, no pushes, nothing posted.

## 1. #71 - the web chat says why a turn stopped at the tool-round cap (commit 091f814d27)

The cap was already enforced correctly (the reporter's own finding); this was presentation. The cap, the `limit`
event and `finish_reason` are unchanged.

What changed:

- `serve/server.py` `run_with_mcp` (~9004): when the round cap is what stops the calls, the skipped results now
  carry `"Tool-round limit reached (N). This call did not run."` instead of `"not run"`. A call skipped or stopped
  for another reason - the output limit cut it off, a cancel, the request's own tools - keeps `"not run"`, so the
  cap is never blamed for those (pinned by the tests below).
- `serve/web/chats.js`: new exported `answerFooter(m, streaming)` beside `answerMeta` - the cap's message
  (`"Tool-round limit reached (N). Send a new message to continue."`) when the stream's `limit` event set `m.limit`
  (chats.js already kept the amount), else `"Stopped"` for a manual stop, else `""`; `""` while streaming.
- `serve/web/chat-view.js`: the answer's visible footer (`.answer__meta`) now paints `answerFooter(m, streaming)`
  (was: `"Stopped"` only), and `m.limit` joined the repaint signature so the footer lands when the event arrives.
  The tool card's "Not run" badge is unchanged; its preview now shows the cap's sentence, since the card previews
  the result text. The reason also stays in the About-this-answer popover (`answerMeta`'s line, untouched).
- `CHANGELOG.md`: one line per item under 1.4.4, naming the reporter as the file does for others (#71 and #73,
  thanks to Maro-Valenday).

Tests (the plan's: serve/test_mcp.py + the page's own test, which is serve/test_dashboard.py's PageLogic):

- `serve/test_mcp.py`: `test_max_rounds` and `test_round_limit_at_length` pin the new skipped text;
  `test_cut_call_at_length_does_not_run` and `test_whole_then_cut_call_runs_neither` pin `"not run"` kept at the
  output limit; `test_stop_during_a_tool` pins no cap text reaching a cancelled turn. The cap's own assertions
  (the `limit` event, the counts, `finish_reason: "stop"`) are untouched.
- `serve/test_dashboard.py` PageLogic: `test_the_footer_names_the_tool_round_cap` - the footer for a capped, an
  ordinary, a running and a manually stopped answer (the reporter's staging covered the same four).

Run (one module at a time, `/opt/llm/saguaro/.venv/bin/python`):

- `serve.test_mcp` -v: 37 tests, OK (scratch/test_mcp.log).
- `serve.test_dashboard.PageLogic` -v: 50 tests, OK, including the new one (scratch/test_dashboard_pagelogic.log).

## 2. #73 - the fake engines start through the interpreter, so the tests run on native Windows (commit 08c677fe96)

`StrataEngine` starts its engine as `[exe, "--serve", *args]`; Windows' CreateProcess will not run a `.py` as the
program (WinError 193). The engine driver's product code (`serve/server.py`, `serve/qfn_engine.py`) does not change:
each test site now patches the driver's `subprocess.Popen` for the construction window and prepends `sys.executable`
(`[python, script, --serve, ...]` - the same argv a shebang start gives on POSIX), the pattern
`serve/test_cut_tail.py:84` and friends already use in this repo. The patch is active on POSIX too, so every run
below exercised the new launch path.

Files changed (the list the plan asks for - every test that started a `.py` this way, fixed):

- `serve/test_multi.py` - the issue's own: a `start()` helper, five sites (`Engine`, `Interleaved`,
  `AWedgedRequest`, `ASlowStopPrompt` setUps and the second engine inside `test_it_says_it_waits...`).
- `serve/test_logprobs.py` - `SeveralConversations.setUp` (fake_multi_engine.py).
- `serve/test_parity_output.py` - `start()` helper, both setUps (fake_multi_engine.py, fake_solo_parity_engine.py).
- `serve/test_priority.py` - `start()` helper taking the engine class: `QuietReadsPreempt.race`,
  `TheReadKeepDriver.start`, `TheResumeLine`'s solo, multi and batch sites (the batch one through
  `_qfn_engine_class()`, the QFN driver).
- `serve/test_ik2_streaming.py` - `start()` helper, both setUps (fake_ik2_stream_engine.py).
- `serve/test_new_engines_ui.py` - `start_engine()` helper, the four shebang scripts (hy4, ling, ds4, mm3).
- `serve/test_server.py` - `VramLinesFollowTheCards.setUp` (shebang script).
- `serve/test_engine_exit_save.py` - `Close.run_close` (shebang fake_engine.py).
- `serve/test_load_crash.py` - `start()` helper, the two `StrataEngineCrash` tests (dying_engine.py, killed.py).

Listed, left as they are:

- Already start through `sys.executable` (no change needed): `test_cut_tail.py`, `test_batch_admit_fallback.py`,
  `test_batch_logit_bias.py`, `test_delete_qe_refusals.py`, `test_engine_stopped.py`, `test_engine_client.py`,
  `test_load_crash.py`'s `RealCrash`.
- Already Windows-aware: `test_stop.py` wraps the engine in a `.bat` on Windows (the "small launcher" shape).
- Explicitly skipped on Windows already (i73 accepts a skip as an alternative): `test_restart_recovery.py`'s four
  classes (`skipUnless posix`, "the fake engine is a script with a #! line") and `test_server.py`'s
  `FailedRestartKeepsContext` (`skipIf nt`, a `/bin/sh` script), `StaleDoneAfterErr`, `StatsAfterConsumerStops`
  (`skipUnless posix`).

Runs (one module at a time; the three large files ran only the classes the change touched):

- `serve.test_multi` -v: 15 tests, OK (scratch/test_multi.log).
- `serve.test_logprobs`: 19, OK. `serve.test_parity_output`: 5, OK. `serve.test_ik2_streaming`: 3, OK.
- `serve.test_engine_exit_save`: 5, OK. `serve.test_load_crash`: 18, OK.
- `serve.test_priority.QuietReadsPreempt + TheReadKeepDriver + TheResumeLine`: 16, OK.
- `serve.test_new_engines_ui.Hy4KvBytesToken + LingPauseWords + Ds4PauseWords + Mm3PauseWords`: 8, OK.
- `serve.test_server.VramLinesFollowTheCards`: 2, OK.
- `py_compile` clean on all nine files plus the step-1 files; the PageLogic run above covers the JS.

The `ResourceWarning: unclosed file` lines in the logs are pre-existing suite-wide (100 of them in the step-1
test_mcp run, before any step-2 edit).

## HIP / CUDA / GPU

No C++ in either step - Python and JS only - so there are no changed files with a HIP part (no HIP check needed,
none run) and no CUDA targets touched (nothing to build). No GPU test exists for either change; the manager has no
GPU runs left from this job. The tests above are the whole verification, and they are CPU-only by design (mock
engines and fake MCP servers).

## Rules and constraints

No GPU command run; stayed inside the worktree (relative paths only; the one allowed absolute path was the venv
python); temp/logs under scratch/; test modules run one at a time; no sub-agents; commits per step with named
paths (no `git add -A`); no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed. No new `SAGUARO_*`
reads (config/env_reads_allow.txt untouched). ref/RULES.md:14 (REPORT files leave at merge) vs the task's order to
commit the REPORT: the task's order wins, committed with `git add -f` as the branch does for its review files.

## Open questions

- The footer's precedence when an answer is both capped and manually stopped cannot happen today (the `limit` event
  ends the turn normally, a stop sends no `limit`); `answerFooter` checks the cap first anyway - if a future change
  makes the two overlap, the manager may want the stop to win.
- `test_restart_recovery.py`'s posix-skipped classes could adopt the same `sys.executable` start and lose their
  skip, but that widens this job past its two items; left for a later pass.