# REPORT - CI4 (1.2.5): make the python test job's "Server tests" step faster without losing coverage

Scope: the `serve/` test modules (1363 tests) that the `tests.yml` python job's "Server tests" step runs with
`python -X faulthandler ... unittest discover -s serve -p "test_*.py" -t . -v`. Everything below ran on this host,
CPU-only - no GPU binary, no engine, nothing that touches the cards. (Work in progress: the after/fixes sections
are added as the steps land.)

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
model server and another agent's test runs share it - both totals saw it.)
