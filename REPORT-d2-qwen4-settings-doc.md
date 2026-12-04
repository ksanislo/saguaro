# REPORT - D2: docs/SETTINGS.md, every Qwen4 runtime switch and flag

Plan: PLAN-d2-qwen4-settings-doc.md. Branch `saguaro/q1-d2-qwen4-settings-doc`, base 9e4f917dd (dev).
All steps done, each committed. CPU only - no GPU was touched, nothing was built or run on a card.

## What changed

### Step 1 - the inventory (investigation; no tracked file changed)

Grepped every `getenv` site and every argv flag the two Qwen4 engines parse:

* `engines/qfn/src/qwen35/q36_engine.cu` (the runtime-path driver `strata-q36`, what `saguaro-qfn` runs for a
  `"arch": "qwen4exp"` config): **45 distinct `SAGUARO_Q36_*` tokens** - 44 read at runtime (the quoted
  `"SAGUARO_Q36_*"` literals: getenv sites, directly or through the split fit's `env_f` helper at
  q36_engine.cu:1558-1561) plus `SAGUARO_Q36_CPU_POOL`, which is a compile-time `#if defined` build variant, not a
  setting; **8 further non-Q36 `SAGUARO_*` names** the driver reads
  (`SAGUARO_QWEN4_PATH`, `SAGUARO_QWEN4_GDN_GATE`, `SAGUARO_BATCH_MTP`, `SAGUARO_CACHE_MESSAGE_BOUNDARY`,
  `SAGUARO_PARK_MIB`, `SAGUARO_PARK_FREE_MIB`, and the two it sets itself - `SAGUARO_MMQ_KQ`, `SAGUARO_Q8_PACKED`);
  and the whole argv table at q36_engine.cu:7671-7739 (`--split-gpus`, `--kv-resident`, `--mtp`, `--draft-vocab`,
  `--session-dir*`, `--conversation-cache-*`, ...).
* `src/metal/qwen4/q4_metal.cpp` (`saguaro-qwen4-metal`, the Mac): 3 env names (`SAGUARO_Q4M_GPU_EXPERT_LAYERS`,
  `SAGUARO_Q4M_KV_GROW`, `SAGUARO_Q4M_MTP_TIMES`) and the argv table at q4_metal.cpp:1775-1805
  (`--reserve-gib`, `--beside-gib`, `--no-kv-grow`, `--gpu-expert-layers`, `--kv`, `--chunk`, `--threads`, ...).

Each name got its default, a one-line description and a "should a user touch it" verdict (most are debug/A-B, and
the section says so). The inventory itself is at `scratch/qwen4_settings_inventory.md` (scratch/ is gitignored by
the repo's design, so step 1 has no commit of its own; its result is carried by step 2's commit).

### Step 2 - docs/SETTINGS.md (commit f8663327f)

A new section **"Qwen4-35B-A3B (runtime engine)"**, placed after the Qwen3.8-Flash-Next (saguaro-qfn) section and
its CYBER-FROST subsection, before Ling-3.2-air, in the file's existing style (intro paragraph, `| Variable |
Default | What it does |` tables, the "rows that change the tokens say so" convention):

* intro: the runtime path (the q36 driver, no pack), pointers to MODELS.md and METAL.md, where the settings go;
* **command-line options** table (the config's `"args"`): the user-facing flags with their defaults from the parse
  loop (`--max-context` 32768, `--chunk` auto, `--mtp`, `--spec`, `--draft-vocab`, `--split-gpus`, `--kv-resident`,
  the `--session-dir` / `--conversation-cache-*` family with the SaveOpts defaults, ...), then a paragraph naming
  the testing/bench-only flags (`--tokens`, `--bench-*`, `--no-graph`, ...);
* **environment variables** table: the user-facing knobs (`SAGUARO_Q36_KV`, `SAGUARO_Q36_KV_RESIDENT`,
  `SAGUARO_Q36_KV_HOLD`, `SAGUARO_Q36_CHUNK`, `SAGUARO_Q36_DRAFT_VOCAB`, `SAGUARO_Q36_MTP_BATCH_MAX`,
  `SAGUARO_Q36_NO_MTP_CPU`, `SAGUARO_Q36_READ_WINDOWS`, `SAGUARO_Q36_TURN_POINT`, `SAGUARO_QWEN4_PATH`,
  `SAGUARO_QWEN4_GDN_GATE`, `SAGUARO_Q8_PACKED`, `SAGUARO_MMQ_KQ`, `SAGUARO_PARK_MIB` / `SAGUARO_PARK_FREE_MIB`);
* **"For measuring / debugging only"** table: the remaining 35 `SAGUARO_Q36_*` names, one line each, with the
  source-verified default (e.g. `SAGUARO_Q36_SPLIT_ENGINE_MIB` 1050, `SAGUARO_Q36_SPLIT_CPU_GBS` 12.0,
  `SAGUARO_Q36_KV_VMM` on CUDA / off HIP);
* **the Mac's engine** paragraphs: `saguaro-qwen4-metal`'s options with their defaults, and a table of its 3
  `SAGUARO_Q4M_*` names.

All 47 names the step-3 scan finds (the 44 runtime-read `SAGUARO_Q36_*` - 9 in the user-facing table, 35 in the
debug table - plus the 3 `SAGUARO_Q4M_*`) verified present under their exact names; one name
(`SAGUARO_Q36_NO_MMQ`, distinct from `SAGUARO_Q36_MTP_NO_MMQ`) was caught missing by a pre-check and its row added
before the commit.

### Step 3 - tools/test_settings_doc.py (commit c3a254f26)

A third check, `test_qwen4_engine_reads_are_documented`: it scans `engines/qfn/src/qwen35/q36_engine.cu` for every
`"SAGUARO_Q36_*"` string literal and `src/metal/qwen4/q4_metal.cpp` for every `"SAGUARO_Q4M_*"` literal (the
literal scan covers the getenv sites and the `env_f("SAGUARO_Q36_SPLIT_ENGINE_MIB", ...)` arguments alike - the
literals in these two files are exactly the runtime-read names; `SAGUARO_Q36_CPU_POOL` appears only unquoted in
`#if defined`, so the compile variant is not required in the docs), and requires each to appear in
docs/SETTINGS.md **under its exact name** - word-boundary match, so a `SAGUARO_Q36_KV_GROUP` row does not cover
`SAGUARO_Q36_KV` (the file's existing `covered()` is a substring match, which would). Guards: the scan must find
`SAGUARO_Q36_KV` and more than 40 names, so a moved or renamed source fails instead of passing silently. The module
docstring now says "Three checks".

## Files changed

* `docs/SETTINGS.md` (+126 lines: the new section)
* `tools/test_settings_doc.py` (+41/-2: the scan, the new test, the docstring)
* `scratch/qwen4_settings_inventory.md` (step 1's inventory; gitignored, not committed)

## Tests run

* `/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py` - **6 tests, all OK** (the 5 pre-existing ones -
  server/installer reads, TEST_ONLY exemptions, the ENGINE_CHECKED list documented and stable, the two dead
  switches - plus the new `test_qwen4_engine_reads_are_documented`). Ran once, at the end, as the plan names this
  module only.
* The new test's bite was demonstrated before the docs commit: the same scan over the source flagged
  `SAGUARO_Q36_NO_MMQ` as missing from the draft section, and the row was added (a name the section had only
  covered through `SAGUARO_Q36_MTP_NO_MMQ` would have passed a substring match).

No GPU test is needed for this plan (docs + a file-reading test; the plan says "No GPUs"), so the manager's GPU
acceptance list for D2 is empty.

## Open questions

* `SAGUARO_QWEN4_PATH` is documented from MODELS.md's description; the q36 driver itself only quotes it in an
  error message (q36_engine.cu:1730) - the read is elsewhere in the tree (the geometry choice), so the new test's
  literal scan does not cover it. It has a row in the docs either way.
* `SAGUARO_Q36_CPU_POOL` is a build-time variant, deliberately left out of the docs and out of the test's reach;
  if it ever becomes an environment read, the test will demand a row.
* The section's default figures (35 % of a card for `SAGUARO_Q36_KV_HOLD`, 12 GB/s for `SAGUARO_Q36_SPLIT_CPU_GBS`,
  ...) are the source's constants today; a change to them should update the row, which nothing checks.