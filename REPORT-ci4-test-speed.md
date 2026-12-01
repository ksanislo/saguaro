# REPORT - CI4 (1.2.5): make the python test job's "Server tests" step faster without losing coverage

Scope: the `serve/` test modules (1363 tests) that the `tests.yml` python job's "Server tests" step runs with
`python -X faulthandler ... unittest discover -s serve -p "test_*.py" -t . -v`. Everything below ran on this host,
CPU-only - no GPU binary, no engine, nothing that touches the cards.

## Step 1 - timing every module and the 30 slowest tests

Method: one `python -m unittest` process per module (a timing wrapper around the TextTestResult, `scratch/time_module.py`),
run sequentially, foreground. No pytest in the venv, so the wrapper is plain unittest; no dependency added.

A first pass run under `nohup`/`&` is excluded from the numbers below: an ignored SIGHUP/SIGINT (what nohup and a
non-interactive shell's background jobs hand down) is INHERITED by the servers the tests spawn, and `stop_signals`
deliberately keeps inherited-ignored signals ignored (serve/server.py:10473 "A signal that is ignored (nohup) stays
ignored"), so the SIGHUP/SIGINT stop tests (`test_stop.ServerStops.test_sighup`, `test_stop.MayaStops.test_sighup_to_maya_alone`,
the two "stand ... send SIGINT" tests in `test_starting`/`test_load_crash`) waited out their 60 s/15 s timeouts.
In the foreground they are green; the three affected modules were re-timed that way and the table carries the
foreground figures. Lesson for the CI box: the suite must run as a foreground process (CI's `run:` step already does).

### Per-module (before)

| module | wall s | tests | err | fail | skip |
|---|---|---|---|---|---|
| serve/test_read_rate_true.py | 351.9 | 18 | 0 | 0 | 0 |
| serve/test_priority.py | 135.6 | 95 | 0 | 0 | 0 |
| serve/test_server.py | 84.1 | 214 | 0 | 0 | 0 |
| serve/test_dashboard.py | 58.2 | 101 | 0 | 0 | 0 |
| serve/test_starting.py | 32.8 | 24 | 0 | 0 | 0 |
| serve/test_stop.py | 24.2 | 20 | 0 | 0 | 1 |
| serve/test_model_api.py | 22.0 | 28 | 0 | 0 | 0 |
| serve/test_ds4_restore_points.py | 21.1 | 9 | 0 | 0 | 0 |
| serve/test_response_jobs.py | 19.6 | 21 | 0 | 0 | 1 |
| serve/test_switch.py | 19.5 | 13 | 0 | 0 | 0 |
| serve/test_responses.py | 14.8 | 25 | 0 | 0 | 2 |
| serve/test_mcp.py | 14.0 | 24 | 0 | 0 | 0 |
| serve/test_loop_guard.py | 12.5 | 67 | 0 | 0 | 0 |
| serve/test_models.py | 12.2 | 64 | 0 | 0 | 0 |
| serve/test_responses_tools.py | 10.3 | 15 | 0 | 0 | 0 |
| serve/test_telemetry.py | 10.0 | 23 | 0 | 0 | 0 |
| serve/test_multi.py | 9.9 | 15 | 0 | 0 | 0 |
| serve/test_fair.py | 9.4 | 14 | 0 | 0 | 0 |
| serve/test_tools.py | 8.5 | 29 | 0 | 0 | 0 |
| serve/test_hy4_frontend.py | 7.3 | 34 | 0 | 0 | 3 |
| serve/test_inkling2_frontend.py | 7.2 | 45 | 0 | 0 | 1 |
| serve/test_logprobs.py | 7.0 | 19 | 0 | 0 | 0 |
| serve/test_lost_read.py | 6.0 | 3 | 0 | 0 | 0 |
| serve/test_responses_schema.py | 5.7 | 10 | 0 | 0 | 1 |
| serve/test_conversations.py | 5.6 | 14 | 0 | 0 | 0 |
| serve/test_inkling2_nothink.py | 5.6 | 17 | 0 | 0 | 0 |
| serve/test_vision_elastic.py | 5.3 | 25 | 0 | 0 | 0 |
| serve/test_new_engines_ui.py | 4.1 | 39 | 0 | 0 | 0 |
| serve/test_minimax_frontend.py | 3.5 | 13 | 0 | 0 | 1 |
| serve/test_turbo.py | 3.3 | 24 | 0 | 0 | 0 |
| serve/test_savings.py | 3.2 | 36 | 0 | 0 | 0 |
| serve/test_read_rate.py | 3.1 | 34 | 0 | 0 | 0 |
| serve/test_turbo_live.py | 2.6 | 16 | 0 | 0 | 0 |
| serve/test_vision_cache.py | 2.1 | 1 | 0 | 0 | 0 |
| serve/test_load_progress.py | 2.0 | 12 | 0 | 0 | 0 |
| serve/test_ds41_conformance.py | 1.7 | 36 | 0 | 0 | 0 |
| serve/test_slot_solo.py | 1.6 | 4 | 0 | 0 | 0 |
| serve/test_context_panel.py | 1.2 | 15 | 0 | 0 | 0 |
| serve/test_deepseek_tool_block.py | 1.1 | 6 | 0 | 0 | 0 |
| serve/test_right_now.py | 0.9 | 7 | 0 | 0 | 0 |
| serve/test_read_heartbeat.py | 0.7 | 19 | 0 | 0 | 0 |
| serve/test_update.py | 0.6 | 17 | 0 | 0 | 0 |
| serve/test_park_budget.py | 0.5 | 9 | 0 | 0 | 0 |
| serve/test_parity_output.py | 0.4 | 5 | 0 | 0 | 0 |
| serve/test_picture_dirs.py | 0.3 | 4 | 0 | 0 | 0 |
| serve/test_hy4_vision.py | 0.3 | 5 | 0 | 0 | 1 |
| serve/test_ds4_vision.py | 0.2 | 5 | 0 | 0 | 2 |
| serve/test_tool_videos.py | 0.1 | 9 | 0 | 0 | 0 |
| serve/test_tool_images.py | 0.1 | 4 | 0 | 0 | 0 |
| serve/test_think_budget.py | 0.1 | 8 | 0 | 0 | 0 |
| serve/test_response_store.py | 0.0 | 8 | 0 | 0 | 0 |
| serve/test_vram_refusal.py | 0.0 | 4 | 0 | 0 | 0 |
| serve/test_mm3_vision.py | 0.0 | 7 | 0 | 0 | 0 |
| serve/test_load_by_name.py | 0.0 | 9 | 0 | 0 | 0 |
| serve/test_detok.py | 0.0 | 3 | 0 | 0 | 3 |

Sum of module walls: 964.1 s over 56 modules (1363 tests; each process pays its own import, so the sum sits a little
above the single-process total below).

### 30 slowest tests (before)

| s | test |
|---|---|
| 70.1 | test_the_restart_exclusion_survives_the_next_admission_hook (test_read_rate_true) |
| 70.1 | test_a_restart_rebaselines_the_rate_numerator_with_the_span (test_read_rate_true) |
| 60.2 | test_the_card_read_readout_is_cumulative_never_the_interval_spike (test_read_rate_true) |
| 50.1 | test_the_read_readout_averages_the_engine_s_own_figure (test_read_rate_true) |
| 30.1 | test_the_split_counter_never_exceeds_the_engine_s_figure (test_read_rate_true) |
| 30.1 | test_chunk_end_steps_give_a_steady_true_rate (test_read_rate_true) |
| 19.2 | test_earlier_turn_starts (test_ds4_restore_points) |
| 15.0 | test_every_turn_of_the_row_takes_the_level_not_just_its_newest (test_priority) |
| 13.6 | test_an_unqueued_long_read_gets_no_empty_events (test_priority) |
| 11.3 | test_the_page_answers_while_the_slow_engine_loads (test_starting) |
| 11.3 | test_a_resumed_answer_waits_out_the_closed_gate (test_dashboard) |
| 10.1 | test_a_restart_below_the_live_beat_still_reopens (test_read_rate_true) |
| 10.1 | test_a_step_after_the_close_does_not_double_the_span (test_read_rate_true) |
| 10.1 | test_a_step_lagging_a_booked_share_correct_down_instead (test_read_rate_true) |
| 10.1 | test_a_restart_before_any_whole_unit_closed_still_reopens (test_read_rate_true) |
| 9.1 | test_the_switch_keeps_the_model_listing_and_the_chat_api_answering (test_switch) |
| 8.2 | test_unset_budget_is_the_rest_of_the_context (test_server) |
| 6.7 | test_sigterm_with_the_parent_pipe_open (test_stop) |
| 5.7 | test_an_unqueued_slow_answer_keeps_the_plain_framing (test_priority) |
| 5.2 | test_keep_alives_while_queued (test_server) |
| 5.1 | test_a_slow_init_and_a_slow_read_are_waited_for (test_telemetry) |
| 5.0 | test_the_ceiling_caps_a_body_high_through_the_handler (test_server) |
| 4.8 | test_a_quiet_low_read_runs_on_when_a_stopped_read_would_be_lost (test_priority) |
| 4.7 | test_cursor_retention_and_event_byte_limits (test_response_jobs) |
| 4.3 | test_a_quiet_low_solo_read_steps_aside_for_a_waiting_normal (test_priority) |
| 3.9 | test_a_health_retry_landing_in_a_hidden_tab_is_made_up_when_seen (test_dashboard) |
| 3.9 | test_a_mcp_retry_landing_in_a_hidden_tab_is_made_up_when_seen (test_dashboard) |
| 3.9 | test_a_quiet_low_read_steps_aside_for_a_request_on_a_free_place (test_priority) |
| 3.6 | test_a_switch_this_page_asked_shows_the_bar_at_once_and_reloads_when_the_model_is_up (test_switch) |
| 3.5 | test_the_screen_waits_one_second_and_becomes_the_page_on_the_first_200 (test_starting) |

### Full-suite "before" totals on this host (the CI command verbatim, foreground, 2 runs)

| run | result | wall |
|---|---|---|
| pre-A | 1363 tests, 1 failure (`test_stop.ScreenStops.test_maya_killed`, see step 2), 16 skipped | 1082.8 s |
| pre-B | 1363 tests, OK, 16 skipped | 1094.2 s |

(1360 tests ~14 min on the 2026-11-30 CI runner; this box says ~18 min for 1363. Background load on the box: the live
model server and another agent's test runs share it - both totals saw it.
`pre-A`'s single failure was `test_stop.ScreenStops.test_maya_killed`: it counts the server's child processes once,
right after the port starts listening, and on a loaded box the fake engine can still be fork-exec'ing. It did not
reproduce in the two after runs or the per-module runs; its assertion was left untouched (widening the race window
is the manager's call, not a speed fix).)

## Step 2 - causes found, and what was changed

Nothing was deleted or merged: before and after runs both execute **1363 tests** with the same 16 skips.

### serve/test_read_rate_true.py (351.9 s -> 1.6 s) - the fake pump waited out its own real-time heartbeat

`_admission_wait` polls a slot's line queue with `get(timeout=0.5)` and yields a keep-alive only once 10 real
seconds passed without a line. The tests feed the recorded engine lines by hand: for every non-yielding line (a `BRP`
step) the generator fell into that empty-queue poll and stepped returned ~10 s later - the tests' beats are clock
ticks, so nothing advanced in real time and each `BRP` cost the full 10 s (the two 70 s tests had seven of them).
Fix is test-side only (`serve/test_read_rate_true.py`): the harness's slot queues became `NowQueue` (an empty timed
`get` answers `Empty` at once), and `step()` runs the pump under a `BeatClock` whose `monotonic()` walks a heartbeat
per call - scoped to the `next()` call, so no other code, and the Service's booked times least of all, ever sees it.
The pump's parsing, routing, hook calls and its beat-`yield None` stay the code under test, and all 18 tests still
assert what they asserted (18 OK).

### serve/server.py - the suite's two shared hot spots (byte-for-byte behavior)

- `ByteTokenizer.encode` (server.py:3302): with `parse_special` off it returns `text.encode()` whole, and with it on
  it scans the specials with one compiled alternation instead of six `startswith` per character - the ds4
  restore-points test alone ran ~91.5 M of those over its re-rendered 100 K+-token histories. `plain`-protected text
  keeps the old one-character walk. A differential run (40 k random strings x random plain ranges x two SPECIALS
  classes) encodes identically to the old scan.
- `serve()` / `serve_loading()`: `serve_forever(poll_interval=0.05)` (server.py:9777, :10243). `shutdown()` waits out
  the loop's poll, so the stock 0.5 s was a **fixed 0.5 s paid by every per-test `httpd.shutdown()` teardown** - some
  250 of them across the suite (`NetworkSettings`, the `Served` classes, `ResponseCase`...). Server 0.15 s -> close
  0.501 s became close 0.050 s.

### serve/test_priority.py (135.6 s -> 108.0 s)

- `ReadEngine` gained an `answer_delay` (None = the read's pace, as before) so
  `test_an_unqueued_long_read_gets_no_empty_events` can keep its ~0.45 s three-chunk read (the >0.3 s
  `SAGUARO_WAIT_EVENT_S` shape it tests) without also pacing the *answer* at 0.15 s/token - that answer pacing was
  the test's 13.6 s, not the thing it checks.
- `test_an_unqueued_slow_answer_keeps_the_plain_framing`: engine pace 0.006 -> 0.002 s/token - still ~0.8 s, 2.7x
  over the 0.3 s `SAGUARO_WAIT_SPACE_S` gate whose absence of padding it pins.
- `test_every_turn_of_the_row_takes_the_level_not_just_its_newest`: mock engine 60 -> 120 tok/s; the blocker still
  holds the engine a clear beat past both row turns entering the queue (the 1 ms poll that asserts it is unchanged).

### serve/test_telemetry.py (10.0 s -> 5.5 s)

`test_a_hanging_call_is_left_out` TIMEOUT 3.0 -> 1.0 s, and `test_a_slow_init_and_a_slow_read_are_waited_for`'s fake
reader delays and its `TIMEOUT`/`INIT_TIMEOUT` halved *together* (3 s init vs 6 s limit, 1 s reads vs 1.5 s
limit -> 1.5 vs 3, 0.5 vs 0.75): the same margins, half the wall time.

### serve/test_switch.py (19.5 s -> 9.8 s)

The switch's mock slow engine: `W20_SLOW` 8 -> 2 s (the existing env hook the wrapper reads). `test_starting`'s 10 s
load stayed: there the test asserts the page answers *within* that load (`assertLess(elapsed, 9)`).

### Measured, then left deliberately

- `test_dashboard` PageLogic (47.4 s): Node process startups + the page's own 5 s/2 s reconnect waits. Scaling the
  node timers collides with tests whose assertions *are* the interval (the gate test prints between the first stream
  try and its 2 s retry; "waits one second and becomes the page" measures the 1 s poll).
- `test_stop` (22.8 s): the stop contract is real subprocesses; its sleeps are margins, not the bulk.
- `test_server.MaxTokens` long answers (~0.6 ms/token): the streaming `Detokenizer` re-decode for a tokenizer without
  `token_bytes`. Adding `token_bytes` to `ByteTokenizer` *was* tried and reverted: `_closed_as_rendered`
  (server.py:6239) deliberately relies on its absence (its `except AttributeError` gate), a test then failed with
  reasoning text leaking into content, and `serve/test_server.py:1076` exists to test that very path.
- `QuietReadsPreempt`'s 3 s fake-reader silence (the rc2 shape the test pins; ~2.5 s of it per race).

## Step 3 - considered, not taken

Parallelizing independent modules behind `&` is exactly what broke step 1's first pass on this box: a backgrounded
Python inherits ignored SIGHUP/SIGINT, the servers under test inherit *that*, and `stop_signals`
(server.py:10473) honors inherited-ignored signals - so the SIGHUP/SIGINT stop tests stand forever off a background
lane. On top of that the suite is not per-module independent: `test_starting`, `test_switch` and `test_load_crash`
all read and write the repo's own `LAST_GOOD`/`SWITCH` note files, which a parallel lane would interleave. With the
step down to ~10 min on this (loaded) box against a 25 min ceiling, the plan's "only if the results stay identical"
condition cannot be honestly met for the gain, so CI's step stays a single foreground `unittest discover`.

## After - totals on this host (same command, foreground, 2 runs)

| run | result | wall | vs pre |
|---|---|---|---|
| post-A | 1363 tests, OK, 16 skipped | 588.3 s | -45.7% |
| post-B | 1363 tests, OK, 16 skipped | 580.2 s | -47.0% |

Per-module sum (foreground, per-module processes): **964.1 s -> 425.5 s**. Slowest modules now: test_priority 108.0,
test_server 63.3, test_dashboard 47.4, test_starting 25.1, test_stop 22.8, test_model_api 11.6; slowest single tests
now: dashboard's closed-gate page test 11.3 s, starting's slow-engine page test 11.2 s (both are their contracts),
priority's every_turn 7.7 s, server's unset-budget 7.5 s. All 56 module processes exited 0; the full suite green
twice (no failures, no new skips, no removed test).

## Files changed

- `serve/server.py` - ByteTokenizer.encode fast path + alternation scan (step 2a/2c); serve()/serve_loading() poll
  interval 0.5 -> 0.05 (step 2b).
- `serve/test_read_rate_true.py` - NowQueue + BeatClock harness (step 2b).
- `serve/test_priority.py` - ReadEngine.answer_delay, QuickRead, slow-answer pace, every_turn tok_s (step 2b).
- `serve/test_telemetry.py` - fake-reader waits and timeouts halved together (step 2b).
- `serve/test_switch.py` - W20_SLOW 8 -> 2 (step 2b).
- `REPORT-ci4-test-speed.md` - this file.

## Not run here - left to the manager (GPU)

Nothing in this report needs a card and nothing GPU-side was run: no CUDA/HIP test binary, no engine, no GPU probe.
Left to the manager per CONTRIBUTING/tests.yml: the engine's CUDA build and its GPU ctests on the V100s, the
`qfn-hip-compile` job (manual `workflow_dispatch`, gfx1201 in the ROCm image), the AMD parity ctests
(`tools/qfn/build_hip.sh`), and the per-card runs (`scratch/card-test-lost-read.sh` and friends, the live-install
page line from W2). The python job this plan sped up is CPU-only by design, and stays so.

## Open questions

1. `ScreenStops.test_maya_killed` counts children once right after the port listens (a fork-exec race on a loaded
   box; seen once in five full runs here, none after). A poll-until-stable loop would fix it but changes what the
   assertion pins - manager's call.
2. `KeyPriorityHTTP.test_the_ceiling_caps_a_body_high_through_the_handler` spends a flat ~5 s inside one request
   through the handler (the idle-grace default?) - worth a look if the step ever needs more headroom.
3. Whether CI's runner sees the same ~10 min as this box (14 min -> should land near ~10 min at the same relative
   speed; the 25 min timeout can drop, but that is the manager's threshold to move).
