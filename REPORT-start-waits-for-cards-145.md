# REPORT-start-waits-for-cards-145 - a start waits for cards still being emptied

A start whose plan fit the cards' TOTAL but not what was free now planned into cards the program before it was still emptying: the host
binary refused ("the cards do not hold the model ... it has 3.11 GiB") and the start stood on {"status": "failed"} for good (mangonel
12-30, 1.4.4).  It waits now.  No GPU of any kind was used - no engine run, no card binary, no nvidia-smi; every test below is CPU-only.

## What changed (3 commits + this report) - the plan's four items

- `1cd1aa2c5a` step 1: the ONE card check out of the Service into module parts (`cards_free_mib`, `plan_card_index`, `card_room_short`,
  `card_holder_words`, `ask_plan_cards`); Service's methods delegate, `CardInUse` now names the holder; `CARD_WAIT_S` (120) and
  `CARD_WAIT_STEP_S` (2) added with their env_reads_allow + SETTINGS.md rows.  No second check was written.
- `52538de7e3` step 2: `wait_cards_room` - that one check with a wait around it, called in main()'s load before any engine spawns (items
  1, 4): waits for the memory every `CARD_WAIT_STEP_S` up to `CARD_WAIT_S`, says once who holds how much, goes on when it frees; a
  switch's new process runs it before planning, so the engine before must have left the cards.  `start_plan_query` builds the question.
- `fbdd217471` step 3: the request's wait bounded too (`Service._ensure_engine`, item 2): a card still held past `CARD_WAIT_S` is
  remembered F2 (holder named) and ends as the clean 503 "trying again in about START_RETRY_S s"; the start path's timeout is
  `CardInUse` (holder named) -> "failed".  Item 3 (too big for empty cards) is not waited for: `card_room_short` skips must > capacity.

## Tests (CPU-only)

- `serve/test_start_waits_for_cards.py` (new, 13): the plan's three shapes - little free twice then enough (goes on, holder named once);
  never frees (`CardInUse`/`EngineDied`, holder named); too big for the cards (no wait).  Plus no plan/reading = today's start, the
  question per kind, the `CUDA_VISIBLE_DEVICES` mapping, the F2 bound and `CARD_WAIT_S = 0` lifting it.
- Regressions: `serve.test_unloaded_wait` 28 ok (1 skip, the real engine); `serve.test_card_hold` + `serve.test_restart_recovery` 19 ok;
  `serve.test_legacy_env_warn` + `tools.test_settings_doc` 23 ok.  Gates: `check_env_ban.py` rc 0 (3166 reads); `gen_env_switch_table --check` rc 0.

## Card runs owed to the manager (none can run here)

A real switch with the old engine still emptying (the mangonel fault): the new start should wait, name the holder, load once it frees.
And a reload-after-idle against a held card: the 120 s bound, and the F2 retry after START_RETRY_S.

## Open questions

- `copies` configs (several engines per card group): the wait asks the single-host question; a `copies` start's plan query is best-effort
  (the engine refusing it -> no wait, today's start).
- AMD cards report `procs: None` (the telemetry lists no processes): the wait still works (free memory is read) but cannot name the holder.
- `child_env` prints a legacy-env-name note once per call; a start that waits then spawns calls it twice, so such a config may print it twice.