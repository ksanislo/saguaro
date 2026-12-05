# U2 fix report - REVIEW-RESULT.md (verdict FIX-FIRST) findings, fixed

Scope: the fix round on this branch (`saguaro/q1-u2-setup-parity-mangonel`, from the review's HEAD `13daa146d`)
ordered by REVIEW-RESULT.md against PLAN-u2-setup-parity-mangonel.md and REPORT-u2-setup-parity-mangonel.md.
One commit per finding - MEDIUM 1, LOW 2, NIT 3, NIT 4 - plus this report. No GPU work, nothing outside the
worktree read, written or listed, `serve/qfn_engine.py` and its source/generator untouched (no engine code changed,
so the extractor owes nothing; `serve/server.py` is the main server's own source, not the generated file). Tests
ran one module at a time under `TMPDIR=scratch/tmp` with `/opt/llm/saguaro/.venv/bin/python`. Every finding in the
review is fixed; none left as "why not".

## Findings -> what changed

### MEDIUM 1 - the env-drop sweep missed `set_up_qwen4_compiled_metal` - FIXED (commit `01b1293d4`)

- `saguaro.py`: the writer's env merge converted from the plain dict unpack (`**keep, **parse_env(a.env)`, the one
  `parse_env` consumer left) to `merge_env({"SAGUARO_METAL_STREAM": ...}, {...arena...}, keep,
  parse_env(a.env))` - the review's bounded fix, the same layers in the same order, so the written config is
  byte-identical when no empty value is given and `ENV_DROP` never reaches `json.dumps` (the crash: any `--env
  KEY=` on Mac's primary Qwen4 path, a regression against base which wrote `KEY=""` there).
- The `ok()` line the review says to check: `env['SAGUARO_METAL_ARENA_GB']` -> `env.get('SAGUARO_METAL_ARENA_GB')`,
  exactly as the sibling metal writer's line does (`saguaro.py:10991`'s `set_up_qfn_metal`). A dropped arena key now
  logs `None` in that line instead of raising (with `merge_env` the key is gone, so the old subscript would have
  become a `KeyError`; the unfixed unpack formatted the sentinel).
- Verified the sweep is now complete: every `parse_env` call site in `saguaro.py` resolves through `merge_env`
  (grepped all 15; the GLM `write_config`'s bare `env = parse_env(a.env)` at :4651 folds through `merge_env` at
  :4694-4695).
- Test: `tools/test_setup_qwen4.py`'s `test_compiled_path_env_drop` (the `EnvDrop`-style drop test the review asks
  for, in the named module): the streaming path (UD-Q4_K_XL at 131072, so the arena layer and the `ok()` line run)
  with the arena key the setup's own layer carries, a `keep` (config-before) key and a key that exists nowhere all
  dropped, the neighbours kept, no sentinel in the written env; and the same write with no `--env` keeps the
  config-before env merged as before. `compiled_cfg` grew a `cli_env` parameter for the setup's own `--env` (its
  `env` parameter is the process environment; no existing caller passes either, checked).
- `REPORT-u2`'s completeness sentence (:92-94) corrected in the same commit, as the review directs: "the three
  metal writers" -> "the four metal-family writers", the fourth (`set_up_qwen4_compiled_metal`) named, the miss and
  its test noted.

### LOW 2 - the start's wiring exercised by no test; the report overclaims - FIXED (commit `9d3a9f3b1`)

- The review's two options were "a test that drives the server's savings block (or extracts it into a helper)".
  Extracted: `serve/server.py`'s `main()` block (`ledger_path` -> `migrate` -> `Ledger(..., entry_key(...), ...)`)
  is now `serve/savings.py`'s `open_ledger(config, model, quant, names, supervised, cfg_value)` - the same calls in
  the same order (`migrate` before the `Ledger` and before `saved_live`, so the moved cache and switch are what the
  start reads; `live_enabled(cfg_value, saved)`; `SAGUARO_SAVINGS_PATH` "off" -> `path` None -> `migrate` nothing,
  an in-memory `Ledger`, as before). `main()` calls it with the same arguments. Driving `main()` itself in a test
  would mean booting the whole server start (args, engine selection, threads); the helper makes the one shipped
  block a unit, which is what the review asks to pin.
- Test: `serve/test_savings.py`'s `OneLedgerPerInstall.test_the_starts_wiring_migrates_then_reads` drives
  `open_ledger` itself: a `configs/` ledger folds in before the `Ledger` reads (totals, earliest `since`, the page's
  name fields), the entry is `entry_key(model, quant)` in the install's `var/state/token-savings.json`, and the
  moved `openrouter-prices.json` cache plus the saved `live_prices` switch are what the start gets (a fresh cache:
  no fetch thread, no network - pinned by `led.book.thread is None`).
- `REPORT-u2:142` corrected: `serve.test_server` builds `Ledger`s directly and does not cover the wiring;
  `open_ledger`'s test does. (`serve.test_server` re-run after the refactor: 222 OK - the call site's behaviour is
  unchanged, only its shape.)

### NIT 3 - `migrate` leaves the old live-prices cache behind on a collision - FIXED (commit `8cf40bf5b`)

- Cheap, and the plan's "live-prices files ... move the same way" then holds on both paths: when the new location
  already has its own `openrouter-prices.json`, the old cache is kept as `*.migrated` in place (a small `_archive`
  helper, which NIT 4 reuses) instead of being left beside the migrated ledger; the new file's own cache is
  untouched. `migrate`'s docstring says so.
- Test: `OneLedgerPerInstall.test_a_colliding_live_cache_is_kept_as_migrated` (old cache kept as `.migrated`, new
  cache byte-identical, the ledger itself migrates as always).

### NIT 4 - a reappearing ledger silently replaces the earlier `.migrated` - FIXED (commit `87936e899`)

- Cheap once NIT 3's `_archive` exists: the ledger rename goes through the same helper, so an archive already there
  survives - a `token-savings.json` reappearing at a migrated path (restored from a backup, re-created by an older
  server) is kept under a numbered suffix (`.migrated.1`, `.migrated.2`, ...) instead of overwriting the earlier
  archive copy. The plan's "keep the old file as .migrated" implies an archive that survives; the review's own
  note (counts safe, archive copy lost) is why this was worth the six lines rather than a note-only answer.
- Test: `OneLedgerPerInstall.test_an_existing_archive_survives` (the earlier archive byte-identical, the numbered
  copy holds the reappearing file's original content, and the fold still happened).

## Tests (the plan's modules, one at a time, TMPDIR=scratch/tmp, no GPU)

| module | result | when |
|---|---|---|
| `tools.test_setup_qwen4` | **87 OK** (86 + `test_compiled_path_env_drop`) | after MEDIUM 1 |
| `serve.test_savings` | **50 OK** after LOW 2, **51** after NIT 3, **52** after NIT 4 (three new tests) | after each |
| `serve.test_server` | **222 OK** | after the LOW 2 commit (server.py's refactor) |

No other module is owed by this diff: MEDIUM 1 touches only `set_up_qwen4_compiled_metal` (its writer's module,
`tools.test_setup_qwen4`), LOW 2 the server's savings block (`serve.test_savings` + `serve.test_server`), the nits
only `migrate()` - and no test module outside `serve/test_savings.py` calls `migrate`/`open_ledger` (grepped
`serve/test_server.py`, `serve/test_priority.py`, `tools/`), so `serve.test_server`'s 222 stand across the two nit
commits. `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and `tools/saguaro/extract_qfn_engine.py` are absent
from the diff - nothing re-extracted.

## GPU / manager

- **No GPU work was done and none is owed by this diff**: MEDIUM 1 is the setup's Mac config writer (CPU logic,
  tested with the engine build mocked), LOW 2 and the nits are server-start CPU logic. No CUDA/HIP test binaries,
  no engine runs, no `nvidia-smi` load; nothing outside the worktree read, written or listed; scratch files only
  under `scratch/`.
- **GPU tests left to the manager** - the list stands unchanged from the report's section 5 / the review's: one
  start + short prompt + stop per generated config on the T4 box, and the ledger migration's real-data rehearsal
  (the `[saguaro] savings: ... folded into ...` line, the `*.migrated` renames, the Saved total surviving the
  move). This round adds no card run and removes none.

## Commits

- `01b1293d4` - MEDIUM 1: the compiled Mac Qwen4 writer converted to `merge_env` + the `ok()` line's `env.get` +
  `test_compiled_path_env_drop` + the report's completeness sentence.
- `9d3a9f3b1` - LOW 2: `savings.open_ledger` (the start's wiring extracted verbatim), `main()` calls it,
  `test_the_starts_wiring_migrates_then_reads`, `REPORT-u2:142` corrected.
- `8cf40bf5b` - NIT 3: the colliding live-prices cache kept as `*.migrated` (`_archive`), its test.
- `87936e899` - NIT 4: the ledger rename through `_archive` (an existing archive survives), its test.
- this report - replaces the D6 round's `FIX-REPORT.md` at the same path (the house convention: each round's report
  commits here; the D6 report remains in history at `bc41a5caa`). Each commit stages only its named files; no
  Co-Authored-By / Assisted-by / Claude-Session / Generated-with trailers.