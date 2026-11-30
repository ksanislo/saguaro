MERGE-WITH-NITS

# REVIEW-RESULT — G6 GLM elastic-defaults, the dev-merge round (review of `git diff 74e9466f17e54ecd38c89ccfd010ec13aae41a05..HEAD`: PLAN/REPORT/FIX-REPORT/MERGE-RESULT/CARD-RESULT-batch8, g6-glm-elastic-default)

Reviewed the range at HEAD `4b84af6c3`: the merge `901bf9529`, Nit 6 `75792f677`, the report's stale
sentences `1c87bb109`, `4b84af6c3`, and everything they carry in the range (the flip `b7c1cd03b`, the
setup/dashboard `62a8b862b`, docs, card batch 8's side arena and the read pricing). No code edited; only
this file written. Worktree stayed clean (the extractor re-run reproduced its file byte for byte).

## The flip itself checks out

- **One reading, two gates, no third read.** `SAGUARO_GLM_ELASTIC` is read at exactly two places, both
  through the tested helpers: the load gate (`src/core/glm_model.cu:3881-3888`: CUDA
  `glmfast::glm_env_default_on`, HIP `glm_env_explicit_on`) and the split estimate
  (`src/core/glm_model.cu:1840-1845`, the same words, HIP `false`), and every other consumer derives from
  `elastic()` = `!el_.empty()` (`include/maya/core/glm_model.hpp:956`, `src/program/generate.cpp:3649,3672`).
  The words (`src/core/glm_memory.hpp:300-304` over `env_switch_value`,
  `include/maya/platform/env_switch.hpp:11-23`) mean: unset ON (CUDA), `0…`/`""`/`off`/`no`/`false` (any
  case) OFF, everything else - `on`/`yes`/`true` included - ON; every word is asserted at
  `tests/glm_memory_test.cpp:143-163`. HIP stays explicit-request-only (`el_create` says `not on HIP`
  only when named, `src/core/glm_multi.cu:451-455`), `--kv-streaming` still wins
  (`src/core/glm_model.cu:3889-3890`), and an explicit `0` on CUDA reproduces the old opt-in-off load.
- **The 1M menu** (`saguaro.py:137-138`): the grown `CONTEXTS` with `GLM_METAL_CONTEXTS` kept and picked at
  the one GLM call site (`saguaro.py:6054`, `metal` in scope `:6042`); `recommended_context`'s 128K is in
  both lists (`saguaro.py:2042`); every other engine passes its own list (`saguaro.py:7087,7708,8651,8803,9278,9827`).
  The HIP writer's `SAGUARO_GLM_ELASTIC=0` sits inside the `backend == "hip"` block and a user `--env`
  still wins (`saguaro.py:4158-4165,4194` `env = {**hip_env, **env}`). Dashboard mirror follows
  (`serve/models.py:48`); `serve/test_models.py:331` compares the constant by name.
- **The side arena (batch 8, in range).** The load carves `kPoolCachePositions` pools per part and never the
  ceiling (`src/core/glm_model.cu:3812-3815,3918-3941`); every path that can name a pool row reserves
  first and reads its base after any growth - `fast_layers`/`fast_mtp`
  (`src/core/glm_fast_path.cu:7617-7622,7984-7989`), `fast_dsa_window` (`src/core/glm_window.cu:427-431`),
  the MTP cache and draft rows (`src/core/glm_mtp.cu:369`, `src/core/glm_mtp_rows.cu:851,917,1023` - the
  draft queue reserves for cache + chain together, so the `mtpw_bind` base cannot go stale), the batched
  rows (`src/core/glm_rows.cu:260-266` + `pool_rows_base` `:278-283`), the prompt read
  (`src/core/glm_prefill.cu:4491-4502`, failure clears every part's View exactly like the elastic
  `seq_grow`/`kv_pin` refusals beside it), and both slot loads (`src/core/glm_fast_path.cu:10219,10425`).
  I checked the rows *pipeline* too: `rows_dsa` reads `rw[i].pool` and the offsets host-side within the
  step, and the next step's prefetching `rows_bind` (`src/core/glm_rows.cu:1011`) is what grows - so a
  step's launches bake pointers that stay valid (the growth's copy queues on the same stream; `cudaFree`
  device-syncs like `score_rows`, `src/core/glm_model.cu:2541-2566`). Captured DSA graphs are cleared on
  any re-stride (`src/core/glm_model.cu:2561-2564`); no other graph caches pool pointers. `reset()` zeroes
  the bound side arena with the state (`src/core/glm_model.cu:853-855`), the destructor frees per-sequence
  arenas and the member's (`src/core/glm_model.cu:634-636,709`), `seq_bind` swaps arena + cap and
  recomputes the report bytes (`src/core/glm_multi.cu:729-730,753-757`), and the multi-seq layout proof
  compares the side-arena offsets before building extras (`src/core/glm_multi.cu:823`).
- **The read pricing** (`kPrefillPricePositions`, `src/core/glm_memory.hpp:275`): the chunk, the lend
  (`src/core/glm_prefill.cu:1186,1627-1655`) and the split search all price 32768 positions, a read grows
  the layout to its own end (`:1685-1691`), and a read the pool cannot stage becomes "no prompt path for
  this read" - false with no error, the token path takes it (`:4543-4562,4579-4581`), the line naming the
  bytes and the part that ran out. The setup line and the per-chunk stat line say the price out loud
  (`:1519-1530,4346`).
- **The merge seams.** `glm_prefill.cu:1364-1365` keeps both sides (dev's `arena_bytes` local under this
  branch's priced line), dev's P125w deepening now reads the price-sized chunk
  (`src/core/glm_fast_path.cu:1714,1727`), and `tests/glm_memory_test.cpp:206-211` calls all four check
  groups. No conflict markers anywhere in tracked files.
- **House checks.** No new locks, threads or stdout writes anywhere in the diff; every new line is a
  single `fprintf(stderr)`; `pinned_now()` is the reader the stat lines already used
  (`src/core/glm_fast_state.hpp:1060`). No secrets; no new absolute paths in code (the reports mention the
  card's log dir and `../toolchains` as prose only).

## Gates run (plan-named, one at a time, all at HEAD)

- Incremental `ninja -C scratch/build-g6-glm3`: **exit 0** (the build-id stamp; every test binary and
  `saguaro-glm` postdates every source at HEAD; the round's full build was 140/140).
- `glm_memory_test` - GLM memory policy checks passed; `granule_arena_test` - 50 checks;
  `env_switch_test` - all cases; `glm_split_devices_test` - OK; `split_groups_test` - ok;
  `python -m unittest serve.test_server` - **Ran 197, OK**; `serve.test_priority` - **Ran 86, OK**.
  No server, no GPU. (`serve.test_models` not named; its GLM asserts read the constants by name.)
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/` show no diff across the range, and
  re-running `tools/saguaro/extract_qfn_engine.py` at HEAD reproduces the committed file byte for byte
  (153 definitions; `git status` clean after). (FIX-REPORT's "came in through the merge" overstates -
  neither side moved - the pair is consistent at HEAD either way.)
- **HIP**: `tools/check_hip_compat.py` passes at HEAD (`scratch/review/hip-compat-review.log`). The
  gfx1201 syntax pass cannot re-run inside this worktree (its ROCm lives outside it, off-limits), so it
  stays an open gate exactly as FIX-REPORT records; the HIP `#if` branches read correct
  (`src/core/glm_model.cu:1840-1841,3884-3885`, side arena on HIP loads `:3920`, `src/core/glm_multi.cu:451-455`).

## Findings

**Medium 1 (new) - the elastic base budget without the elastic pool no longer counts the pool rows it
still backs.** `whole` (`src/core/glm_model.cu:3907`) is the static layout minus the elastic fixed part -
and the static layout now holds **no pool rows at all** (`src/core/glm_model.cu:3868-3871`), while the
elastic reservation still lays the pool rows out and backs them as written
(`src/core/glm_multi.cu:439-441`, `seq_grow` `:573-594`). With `--kv-streaming off` and
`SAGUARO_GLM_ELASTIC_POOL=0` the budget is exactly this `whole` (`src/core/glm_model.cu:3909`), the
lending that would cover the gap is by design refused (`pool_give`: "no elastic expert pool",
`src/core/glm_multi.cu:236-238`), and the split search still prices the pool rows for this case
(`src/core/glm_model.cu:1847,1853`) - so pricing and runtime disagree and a conversation past
~`ctx × lat/(lat+pool)` positions (about 90% of a 1M context on a Maya-L: ~1.4 GB of pool rows against
~12 GB of latents) now dies at `glm elastic: ... context budget ... is used up` where the pre-1.2.5
budget covered both. The default is safe (pool on: `min(whole, 250 MB)` plus `pool_give`,
`src/core/glm_multi.cu:278`) and no config the setup writes reaches it (the shipped configs stream, where
elastic is off), so nothing in the diff or REPORT §5 exercises it - the nightly on a
streaming-off/POOL=0 hand config is the first thing that would. One-line fix: price `idx_key × max_pools ×
4 × dsa_layers` back into `whole`, or drop it from the search's `grow`. SETTINGS.md's "without `_POOL` ...
one whole context's" row has aged with it.

**Medium 2 (carried) - the read-pricing math still has no host test.** The helpers and words are really
tested (`tests/glm_memory_test.cpp:114-163`, run above), but the caps themselves - `price_pools`/stage
(`src/core/glm_prefill.cu:1186,1634-1637`), `prefill_carve`'s read-end sizing (`:1685-1694`), the split
estimate (`src/core/glm_model.cu:1817-1822`) - read loaded state and stay card-gate territory. FIX-REPORT's
reasoning (a pricing refactor inside the fix's blast radius, on a merge round) still stands; a regression
here first shows as a slow card, not a red test.

**Low 1 (carried, documented) - with the feature OFF the load is no longer the pre-1.2.5 load.** The side
arena moved the pool rows on every fast load - explicit `SAGUARO_GLM_ELASTIC=0`, HIP and `--kv-streaming`
alike: the state carve changes, each part adds the `glm pool: ... start at` line, and past 32768 positions
rows grow on use (`src/core/glm_model.cu:3918-3941,2541-2566`). The PLAN's "byte-identical when OFF" no
longer reads literally at HEAD; answers do not move (a row is written before any kernel reads it; the
byte-identical path is the reference one, `SAGUARO_GLM_SLOW`), the deviation is card-instructed
(CARD-RESULT-batch8) and REPORT §1.1/§2 now say so. Accepted as the documented exception.

**Low 2 (carried) - the split search prices elastic on the environment alone**
(`src/core/glm_model.cu:1843`); a CUDA load without VMM falls back to the static state
(`src/core/glm_multi.cu:458-461` → `src/core/glm_model.cu:3914-3917`), so that placement starts with less
expert room than priced. Theoretical on sm_75-and-newer drivers, as all rounds have said; the fallback
gap is the narrow one (it starts at the price grid's pool rows).

**Low 3 (carried) - the dashboard gives Maya-Metal GLM configs the 1M chips.** The mirror hands every
`glm` config the grown list regardless of `backend: "metal"` (`serve/models.py:970-971`, and the listing's
global `"contexts"` at `:1009`), apply accepts 1048576 (`serve/models.py:546`), while the setup caps the
Mac menu at 131072 (`saguaro.py:138,6054`) and the slider's tested mark stays 262144
(`serve/models.py:68`). Deferred on REPORT open question 2's measurement - deliberate, not missed.

**Low 4 (carried, on purpose) - one env family, three word readings.** `SAGUARO_GLM_ELASTIC` takes the
house words (`src/core/glm_memory.hpp:300-304`), its sibling `SAGUARO_GLM_ELASTIC_POOL` stays atoi
(`=on` there means OFF, `src/core/glm_model.cu:3908,1850`), QFN's `SAGUARO_KV_VRAM_ELASTIC` only refuses
a leading zero - and `docs/SETTINGS.md:136` documents the family on one row. FIX-REPORT defers the sweep
to the house-wide env cleanup; Nit 7's report sentence now names all three readings.

**Nit 1 (new) - a guard inconsistency inside the batch-8 reserve.** The file-based `slot_load` reserves
with a bare `(n + g.idx_kpool - 1) / g.idx_kpool` (`src/core/glm_fast_path.cu:10219`, matching the
pre-existing `pool_n` line above it) where the vector path guards with `std::max(1, ...)`
(`src/core/glm_fast_path.cu:10425`, as every other call site does). `idx_kpool` is never 0 in practice;
make the two alike whenever the file is next touched.

## Previous round's findings

Nit 6 fixed and verified (the null-owner check now sits above the first deref,
`src/core/glm_fast_path.cu:10208-10211`); Nit 7 fixed in the report's words (the three readings, REPORT
§1.1); FIX-FIRST (the dev merge) resolved with both sides kept where predicted; Medium 1/Low 2-5 of the
last round re-confirmed above as Medium 2 and Low 1-4. The card rerun gate stands (ratio ≤ 1.30 **and**
the same `chunks of N tokens` at 32768 and 1048576, one `glm pool: ... start at` line per part at every
fast load including HIP, growth lines only at the doublings) - and after this review, a POOL=0 streaming-off
conversation all the way to the context belongs in that card list.
