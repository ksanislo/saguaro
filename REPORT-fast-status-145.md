# REPORT-fast-status-145

Measured cause (plan step 1, stack dump in scratch/fs145/stacks.txt): the GIL held by long pure-Python work -
with a 1 MB prompt tokenized in parallel, /health's worst poll hit 237.8 ms while no status handler sat on a
lock, a disk read or a child process (the tokenize thread was inside ByteTokenizer.encode, serve/server.py:4192).
Secondary: /health read the build stamp from disk per poll (engine_build_stamp), the loading page's /health read
the engine log and the notes per poll. Not the listen backlog, not NVML (the telemetry pump is already a
background sampler).

Fix (step 2, switch SAGUARO_FAST_STATUS, off until measured, one line at load when on):
- serve/status_snapshot.py: StatusSnapshot - a background thread ("status-snapshot") recomputes the five status
  bodies every 0.2 s (the heavy /metrics every 1 s) and swaps the finished dict in atomically; a failed refresh
  keeps the last one and logs once.
- serve/server.py: Service.health_payload/status_payload/slots_payload/models_payload - the routes' own bodies,
  moved out of do_GET verbatim, so snapshot and live route cannot drift; the routes read the snapshot when there
  is one and answer live otherwise (switch off = today's behaviour, byte-identical); /metrics?requests=all stays
  live; the engine build stamp is read once (Service.engine_stamp); LoadState grew a background health refresher
  (start_health_refresher/health_snapshot, stopped by take_over) for the loading page's /health.
- serve() and take_over() start the refresher via start_status_snapshot (once per Service).

Test (step 3, serve/test_fast_status.py, 7 tests, CPU-only): the plan's scenarios - 16 chats writing, a 300K-prompt
read, a stuck engine, a load that runs on for 20 s on the loading page, a 1 MB tokenize in parallel - 200 calls of
every route in each, slowest under 200 ms (400 on a busy machine; numbers print). 7/7 OK. Worst call per scenario
(this run, machine busy: load 40-49 on 40 cores, limit 400 ms): writing+tokenize 306.7, 300K read 75.6, stuck
42.9, loading page 7.5. On an idle machine before/after the fix with the tokenize load: 237.8 -> 115.5 ms worst.
Also pinned: snapshot bodies equal the live payload methods, a state change shows within a refresh, switch off
answers live. Regression: serve.test_server 255 OK, test_starting 24 OK, test_load_progress+test_load_crash+
test_switch 43 OK, test_legacy_env_warn 18 OK; check_env_ban, gen_env_switch_table --check, gen_settings_doc
--check rc 0 (allowlist + docs/SETTINGS.md row added).

Files: serve/server.py, serve/status_snapshot.py (new), serve/test_fast_status.py (new), config/env_reads_allow.txt,
docs/SETTINGS.md, CHANGELOG.md (1 line).

GPU tests owed: none - no GPU code touched (Python only, no HIP/CUDA part in any changed file); the change needs
no card. The manager may re-run serve.test_fast_status on the card box as a sanity check (it is CPU-only).

Open questions: the switch stays off until the manager measures on the real cards (RULES: off until measured; the
measurement here is CPU-only); the snapshot is up to 0.2 s stale (metrics 1 s) - the contract allows "last known
values"; GET /capacity belongs to serve-capacity-145 and is untouched.