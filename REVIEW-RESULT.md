**FIX-FIRST** (manager) - merge conflicts with today's dev, see MERGE-RESULT.md; otherwise MERGE (review below).

# REVIEW-RESULT — G6 GLM elastic-defaults + card batch 8 round (review of a065bb515..HEAD: PLAN/REPORT/FIX-REPORT/CARD-RESULT-g6-glm-elastic-default)

MERGE-WITH-NITS

Reviewed `git diff a065bb515ecb74d5805c83ba7de04fb69644c18e..HEAD` (flip `b7c1cd03b`, setup/dashboard `62a8b862b`,
docs `eccd10de6`, report `aa6e0b76e`, prior reviews `0447c530b`/`a710b74ae`, prefill fix `7106bd8cc`, card batch 8
`4862eea97`, comment `bca7c296c`). No code edited. All seven plan-named test modules run one at a time and pass, and
the plan's HIP syntax gate re-runs 8 of 8 clean at HEAD (below). No server, no GPU.

## What the diff does, and why the risky parts check out

- **The flip** (`src/core/glm_model.cu:3771-3778` load gate, `:1749-1756` split estimate): CUDA unset now means ON,
  the house off-words off (`glmfast::glm_env_default_on` / `glm_env_explicit_on`, `src/core/glm_memory.hpp:266-272`);
  both gates call the same helpers, so the search prices what the load lays out. Both `#if defined(MAYA_USE_HIP)`
  branches keep HIP at explicit-request-only, and the HIP `el_create` stub still says
  `glm elastic: not on HIP - static state` (`src/core/glm_multi.cu:454`) only when named. `elastic()` derives from
  `el_` (`include/maya/core/glm_model.hpp:954`), so every consumer follows the first `el_create`; no third read of
  the variable exists. `--kv-streaming` still wins (`glm_model.cu:3779-3780`), and an explicit `0` on CUDA turns the
  flip itself off exactly as before (`el_want` false: no elastic line, static carve).
- **The batch-8 fix** (`4862eea97`): the pooled indexer keys left the state arena for a per-sequence side arena that
  starts at `kPoolCachePositions`' pools and doubles toward the ceiling (helpers `glm_memory.hpp:253-261`, load
  `glm_model.cu:3705-3706,3739-3743,3758-3762,3809-3833`, per-sequence arenas `glm_multi.cu:855-869`, the arena
  swaps on bind `glm_multi.cu:729-730,753-757` incl. the `pool_xbytes_` recompute at `:755-757`). Every path that
  can name a pool row reserves first and reads its base after the growth - `fast_layers` / `fast_mtp`
  (`glm_fast_path.cu:7569-7572,7935-7938`), `fast_dsa_window` (`glm_window.cu:427-431`), the MTP cache/draft rows
  (`glm_mtp.cu:369`, `glm_mtp_rows.cu:851,1023`), the batched rows (`glm_rows.cu:263-266` + `pool_rows_base` at
  `:278-282`), the prompt read (`glm_prefill.cu:4489-4495`), and both slot loads (`glm_fast_path.cu:10167,10373`).
  All former `state_ + dsa_pool_` consumers take `pool_base()` / `rw[i].pool` / `V.pool` instead - a grep for
  `dsa_pool` finds only the reference path (`glm_model.cu:2609,2623`, pool rows still inline there since
  `pool_side = fast_mode_` is false, `glm_model.cu:3705`) plus offset dumps; the reference-path layout
  (`glm_model.cu:758-786`) is untouched. `dsa_layers()` includes the NextN layer first
  (`glm_fast_path.cu:9125-9131`), so its rows ride the arena too.
- **Growth cannot move the ground under a kernel**: callers reserve at a step's start between launches; the copy
  queues on the caller's stream behind the writes in flight and `cudaFree` device-syncs before freeing, the same
  contract `score_rows` lives under (`glm_model.cu:2425-2440` vs `pool_grow_arena:2452-2477`), and captured graphs
  are cleared on a re-stride (`:2472-2475`). Kernels read only rows `< pool_done` and write the completing row
  before it is read, so the growth's un-zeroed tail is never consumed; slots save `ceil(n/kpool)` rows exactly as
  before (`glm_fast_path.cu:9413`), and `reset()` now zeroes the side arena with the state (`:855`). Capacity
  never runs short: every reserve computes pools ≥ what the same step can name, the ceiling bound is the part's
  `max_ctx_`, which no sequence exceeds (it changes only at load `glm_model.cu:724` and in `seq_bind`), and the
  `seq_alloc_arenas` layout check (`glm_multi.cu:821-826`) now also proves seq 0's side-arena offsets match
  `seq_layout` before any extra sequence is built. Multi-sequence rows touch only their sequence's arena
  (`pool_reserve_seq:2492-2503`), and a failed prefill reserve clears every part's View before returning
  (`glm_prefill.cu:4489-4493`).
- **Read pricing** (`kPrefillPricePositions`, `glm_memory.hpp:230-242`): the chunk's stage and score grid price at
  32768 positions (`glm_prefill.cu:1168-1169,1622-1649`), a read grows the layout to its own end
  (`prefill_carve:1667-1699`), and a read the pool cannot stage takes the token path with the named line instead of
  failing the conversation (`:4529-4552,4571-4575`, false-with-empty-err per the callers' convention as the prior
  review verified). `missed` now names the part that ran out (last round's Nit 6), and the lend cap uses the
  stream's real row bytes incl. the INT8 record (`:1645-1649`, Nit 7).
- **OFF/unchanged**: HIP loads and explicit-`0` CUDA loads take the old elastic path (finding Low 2 covers the one
  place batch 8 deliberately moved the static layout). All new logging is single `fprintf(stderr)` calls; no new
  stdout writes, no new locks or threads; `pinned_now()` is bookkeeping the stat lines already call.
- **Setup/configs**: `CONTEXTS` to 1M with `GLM_METAL_CONTEXTS` kept and picked at the single GLM call site
  (`saguaro.py:135-136,6051-6053`, `metal` defined `:6039`; DeepSeek/MiniMax/QFN/Inkling call sites pass their own
  lists); `recommended_context`'s 128K still lands in the grown list (`saguaro.py:2040`); the HIP writer's
  `SAGUARO_GLM_ELASTIC=0` sits inside the `backend == "hip"` block and a user `--env` still wins
  (`saguaro.py:4159-4162,4194`); no other `CONTEXTS` reader changed meaning. The dashboard mirror follows
  (`serve/models.py:48-49`); `serve/test_models.py:330-331` compares against the constant by name.
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/` untouched - no extractor run needed or faked. No
  absolute paths, no secrets in the diff; logs/tests written under `scratch/review/` only.
- **Previous round's findings**: Low 2 genuinely fixed - the word reading moved to `glm_memory.hpp:266-272` and
  `tests/glm_memory_test.cpp:143-163` checks every word (`=on/Yes/true` ON, `0/""/off/no` OFF, unset ON for CUDA,
  quiet for HIP); the pool-cache arithmetic is checked at `:114-137`; Low 5's stale comment fixed (`bca7c296c`);
  Nits 6/7 fixed as above; Low 3/Low 4 left with stated reasons - both re-confirmed below.

## Tests run (plan-named, one at a time)

Incremental build in `scratch/build-g6-glm2` (sm_75, the only stale object `src/core/glm_multi.cu` rebuilt, zero
warnings, `saguaro-glm` links). `glm_memory_test` (policy + `check_pool_rows` + `check_elastic_words`, binary
postdates every source edit), `granule_arena_test` (46), `env_switch_test`, `glm_split_devices_test`,
`split_groups_test`: all pass. `python -m unittest serve.test_server`: 186 OK. `serve.test_priority`: 80 OK.
`tools/hip_syntax_check.py --rocm ../toolchains/rocm-7.1-syntax --ggml ../toolchains/llama.cpp-3cf03257` over the
eight touched translation units: **8 of 8 HIP compiles clean for gfx1201** (`scratch/review/hip.log`). Not run, per
the plan's gates: GPU tests, no server; `serve.test_models` (not named) - its GLM asserts read `M.CONTEXTS` by name
and `context_range` is untouched, so the `serve/models.py:48` extension is value-only for them.

## Findings

**Medium 1 (carried, narrowed) - the read-pricing math still has no host test.** The flip's words and the pool
growth arithmetic are now really exercised (`tests/glm_memory_test.cpp:114-163`, run above), but the batch-5/8
pricing itself - `price_pools`/stage cap (`glm_prefill.cu:1168-1169,1622-1649`), `prefill_carve`'s read-end sizing
(`:1667-1699`), and the `glm_search_bounds` estimate (`glm_model.cu:1732-1766`) - remains untested on a CPU: the
pool helpers moved to `glm_memory.hpp` precisely so a test could reach them, the same was not done for these
formulas, and the FIX-REPORT only claims the split-search part ("needs a packed tree") while the caps are plain
arithmetic. The card gates cover the behaviour; a regression here re-shows first as a 1.46x card, not a test.

**Low 2 - the static path (elastic OFF) is no longer the pre-1.2.5 load, by card instruction.** Batch 8 moved the
pool rows out of the state arena for *every* fast load - explicit `SAGUARO_GLM_ELASTIC=0`, HIP, and `--kv-streaming`
CUDA: the carve changes (`glm_model.cu:3739-3743,3758-3762`), a new stderr line appears at each part's load
(`:3824-3829`), and at ctx > 32768 the load now holds `kPoolCachePositions` pools and grows on use. That satisfies
CARD-RESULT-batch8 ("size it from what the conversation USES" - the mortar card is a HIP run) and cannot change
answers (rows are written before any kernel reads them), but the PLAN's "the same server features ... unchanged
when the feature is OFF (byte-identical paths)" no longer reads literally true at HEAD, and REPORT-g6 §1.1
("nothing else moved") / §2 ("HIP is untouched") predate the fix - only FIX-REPORT documents the deviation. The
reference path (`SAGUARO_GLM_SLOW`) is the byte-identical one.

**Low 3 (carried) - split search prices elastic where a no-VMM CUDA load falls back to static.**
`glm_model.cu:1754` decides from the environment alone; `el_create` fails without VMM (`glm_multi.cu:456-461`) and
the load builds the static state, so a placement can start with less expert room than priced. Theoretical on
sm_75-and-newer drivers (they have VMM), as FIX-REPORT says; the gap is smaller this round (the static fallback
starts at the price grid's pool rows, `:3809-3813`).

**Low 4 (carried) - the dashboard mirror gives Maya-Metal GLM configs the 1M chips.** `serve/models.py:967-968`
hands every `glm` config the grown `CONTEXTS` regardless of `backend: "metal"`, and apply accepts up to 1048576
(`serve/models.py:543`), while the setup deliberately caps the Mac menu at 131072 (`saguaro.py:136,6051-6053`) and
the GLM slider's tested mark stays 262144 (`serve/models.py:63-64`). Deliberately deferred on REPORT open question
2's measurement; the honest story meanwhile is that a Mac config's Models page offers chips its engine has never
run at.

**Low 5 - one env family, two word readings.** `SAGUARO_GLM_ELASTIC` now takes the house words
(`glm_memory.hpp:266-272`), but its siblings keep atoi: `SAGUARO_GLM_ELASTIC_POOL=on` turns the pool **off**
(`glm_model.cu:3796-3797`, the search `:1759-1761`, `glm_fast_path.cu:1859-1860`) while
`SAGUARO_GLM_ELASTIC=on` turns elastic **on** - and `docs/SETTINGS.md:136` documents both on the same row.

**Nit 6 - a guard that stands below what it guards.** `glm_fast_path.cu:10159-10167`: `m->lat_q8_` and
`m->dsa_lat_` are dereferenced two statements before the added `if (m == nullptr) return differs();`, so a
version-2 slot naming a layer no part owns (the kda/snap loops above do check) still crashes where it crashed
before the diff; move the check above the first deref.

**Nit 7 - the report's QFN/house comparison is still stale.** REPORT §1.1 calls the reading "the same ... as
`SAGUARO_GLM_ELASTIC_POOL` has always had, and the house pattern `SAGUARO_KV_VRAM_ELASTIC` uses on QFN
(`engines/qfn/src/program/generate.cpp:221-226`)"; at HEAD neither is the same reading - ELASTIC_POOL is atoi
(`=on` off), QFN is `v[0] != '0'` (`=no`/`=false` stay ON, `:225-227`) - while GLM says no to both. Code is right,
the sentence should be.

## Card-gate note

FIX-REPORT's rerun gate is the right one (ratio ≤ 1.30 **and** the same `chunks of N tokens` at both ceilings, plus
the long-read growth lines at 1M), and the diff's new lines feed it (`read cache:` per chunk
`glm_prefill.cu:4335-4354`, `glm pool: ... grow ...` `glm_model.cu:2486,2500`, the priced-caches setup line
`glm_prefill.cu:1503-1512`). One addition for the rerun: on a HIP card expect the `glm pool: ... start at` line now
too (batch 8 moved the static load finding Low 2 covers) - its absence at the load, or one growth line per token,
would show the fix regressed.
