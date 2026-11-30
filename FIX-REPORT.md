# FIX-REPORT — G6 GLM elastic-defaults, the dev-merge round (REVIEW-RESULT.md + MERGE-RESULT.md, 2026-11-29)

The FIX-FIRST here is the manager's: today's dev (`saguaro/qfn-first`, u84a = upstream Maya v1.1.79..v1.1.84)
conflicts with this branch, and MERGE-RESULT.md names the round. Then the review's cheap nits. The card-batch-8
round's report (the side-arena fix and its card gate) is `ab7b1ce7c:FIX-REPORT.md`; nothing here rewrites it.

Commits: `901bf9529` (the merge), `75792f677` (Nit 6), `1c87bb109` (the report's stale sentences).

## FIX-FIRST — `git merge saguaro/qfn-first`, keep both sides: DONE (`901bf9529`)

`git merge saguaro/qfn-first` into this branch (a merge, not a rebase, as MERGE-RESULT says): 259 files from dev,
two conflicts, exactly the ones the manager predicted. Both sides are kept in all three hunks.

- **`src/core/glm_prefill.cu`, 1 hunk — the `chunks of N tokens` setup line.** Dev's P125w work deleted
  `PrefillState::arena_bytes` and prints that field's job from the function-local `arena_bytes`
  (`glm_prefill.cu:1365`); this branch turned the same `fprintf` into the read-pricing line (the
  `read caches priced to %d positions: one layer stages %.0f MB, a sub-batch scores %.0f MB of up to %d of
  %d pools` tail, with `log_ts`/`log_stage` priced at `kPrefillPricePositions`). Resolution: dev's staging
  argument (`arena_bytes`, since the struct field is gone) under this branch's format string and its tail.
  Dev's inline `mixer_sub(..., S->max_pools, ...)` is this branch's hoisted `log_ts`, whose price argument is
  `S->price_pools` — that substitution *is* the chunk-size-independent-of-`--max-context` fix, so it survives
  and the printed sub-batch is no longer ceiling-sized. Dev's other prefill work landed around it untouched
  (`prefill_layout_bytes:103`, `PrefillPoolFit`/`measured_per`/`keep_slots`, `prefill_fit_pool:1549`,
  `prefill_keep_slots:1016`, which `glm_fast_path.cu:1714` reads).
- **`tests/glm_memory_test.cpp`, 2 hunks — both check sets.** Hunk 1 held this branch's `check_pool_rows()` +
  `check_elastic_words()` (batch 8's arena arithmetic, the flipped word reading) against dev's
  `check_lend_keep_floor()` + `check_prompt_lend_keep()` (P125w), split across two functions' closing brace;
  both pairs are kept and each function got its own `}`. Hunk 2 is `main()`: all four checks are called, after
  `check_score_rows()`. `glm_memory.hpp` took both sides' helpers by itself (this branch's
  `glm_pool_rows_start/grow`, `glm_env_default_on/glm_env_explicit_on` beside dev's `lend_keep_floor`,
  `prompt_lend_keep`, `kPromptAmortChunk`), so the merged file needs no shim.
- **Nothing else hand-written.** Every other file took git's auto-merge, and the conflict-free dev hunks in the
  files this branch edits (`glm_model.cu`, `glm_fast_path.cu`, `glm_memory.hpp`, `glm_window.cu`, `saguaro.py`,
  `serve/models.py`) are dev's lanes/ling/HIP work, which this branch never touched.
- **The generated file stayed generated.** `serve/qfn_engine.py` came in through the merge beside
  `engines/qfn/serve/server.py` (dev's own pair); re-running `tools/saguaro/extract_qfn_engine.py` at the merge
  reproduces the committed file byte for byte (`diff -q` against `scratch/qfn_engine.py.head`): 153 definitions,
  no drift, nothing hand-edited, nothing faked.

## Gates this round (all after the merge and after Nit 6)

- **CUDA sm_75 in a new dir `scratch/build-g6-glm3`** (`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DFETCHCONTENT_SOURCE_DIR_MAYA_LLAMACPP=$PWD/scratch/llama.cpp-pinned`, ggml `3cf03257f`, nvcc CUDA 13.1;
  `scratch/cmake-configure-g6-glm3.log`): **140/140, `saguaro-glm` links**
  (`scratch/build-g6-glm3.log`). 56 warnings, every one pre-existing — the same 3 in `glm_fast_path.cu`
  (`w_rq` #549-D, an unreferenced `g`) and the same `weights.cpp`/`exl3.cu`/`glm_fast.cu` lines the pre-merge
  build in `scratch/build-g6-glm2.log` carried. No new warning in any file the merge or this round touched.
- **The plan's modules, one at a time**: `glm_memory_test` (now six check groups: the RAM plan, `score_rows`,
  `pool_rows`, `elastic_words`, `lend_keep_floor`, `prompt_lend_keep`) passes; `granule_arena_test` 50 checks;
  `env_switch_test` all cases; `glm_split_devices_test`; `split_groups_test` ok;
  `python -m unittest serve.test_server` **197 OK** (dev grew it from 186); `serve.test_priority` **86 OK**
  (from 80). No server started, no GPU touched.
- **HIP syntax check: NOT run, and here is the honest reason.** `tools/hip_syntax_check.py` needs a ROCm clang
  and this worktree holds none; the only copy on this machine is `../toolchains/rocm-7.1-syntax`, outside the
  worktree, and this round was confined to the worktree, so nothing outside it was read or executed.
  `tools/check_hip_compat.py` was run and passes (`hip_compat: every CUDA name and header the HIP build
  compiles has a mapping, and no inline PTX`, `scratch/hip-compat-merge.log`). What the merge changed on the
  HIP path is small and host-side: the setup line above (its `#if defined(MAYA_USE_HIP)` `mixer_sub` branch
  untouched) and a CPU test file HIP never compiles; dev's own tree passed its HIP gates before landing.
  Whoever runs the mortar rerun should re-run `hip_syntax_check.py` over the eight touched translation units
  once a ROCm copy is reachable — the check the batch-8 round ran 8/8 clean is the baseline it must match.

## REVIEW-RESULT.md's findings, one by one

- **FIX-FIRST (manager) — merge with today's dev: FIXED** (`901bf9529`, above).
- **Medium 1 (carried, narrowed) — the read pricing has no host test: UNCHANGED.** Not cheap, and the same
  call as last round: the three formulas the review names (`price_pools`/stage cap at `glm_prefill.cu:1519-1521`
  and `prefill_carve:1689-1694`, the split estimate at `glm_model.cu:1815-1822`) read a loaded model —
  `kv_->row_bytes`, `kv_stage_bytes_`, `max_ctx_`, the geometry — and are not free functions today. Making
  them testable means extracting a `glm_memory.hpp` helper with the geometry passed in and re-pointing three
  call sites, which is a pricing refactor inside the fix's own blast radius, on a round whose task was a
  merge. The word reading and the pool arithmetic are tested; the caps are card-gate territory, exactly as the
  review says (a regression shows as a 1.46x card).
- **Low 2 — the OFF/static path is no longer the pre-1.2.5 load: DOCUMENTED (`1c87bb109`).** No code change,
  because the deviation is card-instructed (CARD-RESULT-batch8 sizes the pool rows from what the conversation
  uses): REPORT-g6 §1.1 now states that "nothing else moved" is `b7c1cd03b`'s scope and names batch 8's side
  arena on elastic, explicit `=0`, HIP and `--kv-streaming` loads alike, and §2's "load the identical
  layout"/"HIP is untouched" sentences now say what moves (row placement and the load lines, not kernels or
  answers) and that the byte-identical path is the reference one (`SAGUARO_GLM_SLOW`).
- **Low 3 (carried) — the split search prices elastic where a no-VMM CUDA load falls back to static:
  UNCHANGED.** Theoretical, as all three rounds have said (VMM exists on sm_75-and-newer drivers), and the
  fallback starts at the price grid's pool rows, so the gap is the narrow version.
- **Low 4 (carried) — the dashboard mirror gives Maya-Metal configs the 1M chips: UNCHANGED.** Deciding it
  needs maya-metal's reach measured (REPORT open question 2); `serve/models.py:68`'s
  `CONTEXT_TESTED_DEFAULT = 262144` (the GLM slider's tested mark) stays the honest story meanwhile.
  Deliberate, not missed.
- **Low 5 — one env family, two word readings: UNCHANGED, on purpose.** `SAGUARO_GLM_ELASTIC_POOL` is not the
  switch this plan flipped; giving it the house words would silently turn `=on`/`=yes`/`=true` from OFF into ON
  for a variable the card tests use, and every caller in this tree uses `=0` (which both readings agree on) or
  leaves it unset. `docs/SETTINGS.md:136` documents the family on one row, so the difference is a documentation
  hazard first: Nit 7's report sentence now names the three readings instead of claiming one. A code sweep that
  makes the family read alike belongs with the house-wide env cleanup, not inside a 1.2.5 default flip.
- **Nit 6 — a guard that stood below what it guarded: FIXED (`75792f677`).** In the version-2 slot loop
  (`glm_fast_path.cu:10210`) `if (m == nullptr) return differs();` now sits above `lat_pp`/`lat`, so a
  slot naming a layer no part owns answers `differs()` like the kda and snap loops above it already did,
  instead of dereferencing `m->lat_q8_`/`m->dsa_lat_` first. The sibling slot-load loop (over `halves`, whose
  members are non-null by construction) needed nothing. Built in the 140/140 above.
- **Nit 7 — the report's QFN/house comparison: FIXED (`1c87bb109`).** REPORT-g6 §1.1 now says the off words are
  `glm_env_default_on`'s (`src/core/glm_memory.hpp:303`, tested word by word at
  `tests/glm_memory_test.cpp:143-164`), that `SAGUARO_GLM_ELASTIC_POOL` is still atoi's `!= 0`
  (`glm_model.cu:1850,3908`, so `=on` there means OFF), and that QFN's `SAGUARO_KV_VRAM_ELASTIC` only refuses a
  leading zero (`v[0] != '0'`, `engines/qfn/src/program/generate.cpp:227`), so `=no`/`=false` stay ON on QFN and
  OFF here.
- **Card-gate note**: unchanged from batch 8 — ratio ≤ 1.30 **and** the same `chunks of N tokens` at 32768 and
  1048576, the long read past 32768 positions showing `glm pool: ... grow N -> M pools a layer` once per
  doubling, and the `glm pool: ... start at` line expected on HIP too. One addition after this merge: dev's
  P125w keep deepening now reads this branch's price-sized chunk (`prompt_lend_keep(...)` on
  `prefill_chunk()`, `glm_fast_path.cu:1727`), so the 32768 phase must not grow a new "the keep affords only"
  deepening line — the chunk at that ceiling is unchanged by this branch, and a new one would say the merge
  moved the pricing rather than surviving it.
