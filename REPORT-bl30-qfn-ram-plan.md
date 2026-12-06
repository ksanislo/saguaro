# REPORT-bl30-qfn-ram-plan.md - the QFN host-RAM planner (QEngine survey idea 2, part 1 of 2)

Plan: `PLAN-bl30-qfn-ram-plan.md` (bl30). Run: unattended, 2026-12-06, branch
`saguaro/q1-bl30-qfn-ram-plan` on mangonel. Survey: `SURVEY.md` (the k5 QEngine survey, read back out of this
repository's own history at 68d33f147 - the plan's source path is outside the worktree and the run rules refuse
it; idea 2, QEngine `host_budget.h:1-30` / `docs/hardware.md:283-300`). MIT on both sides; no QEngine code
copied - the planner is re-stated here from the survey's description and this tree's own consumers, so no
notice travels.

## 1. Every host-RAM consumer of a QFN load (the plan's step 1, first half)

With file:line, its sizing rule and its setting, in the plan's priority order:

1. **The expert RAM tier** (the cache complement) - the biggest consumer, first in the order.
   - Engine: `FileExpertSource::pin_cache_complement`, engines/qfn/src/core/expert_source.cpp:3842-4555. The
     budget branch (:3901-3983) reads MemAvailable (`available_memory_bytes` :498-504 over
     `detail::host_available_memory` :385-492 - /proc/meminfo's MemAvailable :397-407, min'd with the tightest
     cgroup ancestor limit) and clamps the asked budget to `available - headroom - 256 MiB`
     (`clamp_resident_budget` :106-112, called at :3912); a second reading refines it for the safety check
     (:3987-4015) and the stage lend regions (:4044-4061). MemFree (the really-free pages, #1250) is read at
     :506-529 for the pin pacing, not for the budget. When the kept lendable slots cannot cover the region the
     engine only WARNS (:4522-4540).
   - Sizing rule today: the setup writes `--resident-budget-gib` = RAM - 20 GiB, never above the model's expert
     bytes (tools/qfn_fit.py:29 `RAM_SPARE_GB`, `resident_budget_gib()` :182-188, used at :526); P124x caps it
     again at load (`resident_policy.hpp`'s `budget_cap` = total - 2x the committed K/V pool - the host margin
     max(8 GiB, total/8); generate.cpp:6801-6838). The engine clamps to MemAvailable - headroom (4 GiB by
     default with the flag, generate.cpp:3417/3430; 8 GiB otherwise, :680).
   - Settings: `--resident-budget-gib`, `SAGUARO_RESIDENT_HEADROOM_GIB` (generate.cpp:3419-3424, 3431-3434),
     `SAGUARO_RESIDENT_BUDGET_CAP=0` (generate.cpp:6799-6800), the partial-pin knobs (generate.cpp:9683-9699);
     the runtime give-back under pressure is `SAGUARO_EXPERT_TIER_*` (generate.cpp:11217-11248,
     ram_giveback_policy.hpp - bl31's territory).
2. **The PLE row cache** - second in the order.
   - `RowCache` (8-way set-associative, bounded by construction), engines/qfn/src/ngram/ple_reader.cpp:31-72,
     sized at `open` from `cache_rows` (ple_reader.cpp:337-356, `cache.init` :356).
   - Sizing rule: `--ple-row-cache` rows x `ROW_BYTES` (90 B, ple_reader.hpp:27); the default is 1,048,576 rows
     ~ 90 MiB (generate.cpp:619, :977, parsed :3110, opened at generate.cpp:4756-4778 with `pio.cache_rows`
     :4762; the row count is in rows, the table's own row size wins at open).
   - Settings: `--ple-row-cache`, `--ple-io ram` (the whole table in RAM), `SAGUARO_PLE_PROBE`.
3. **The conversation cache** (the parked conversations) - third in the order.
   - Options generate.cpp:872-894, parsed :3279-3305, sized and limited at the serve start :11211-11270.
   - Sizing rule: `--conversation-cache-mib auto` (what the setup writes, qfn_fit.py:120-122) - one pool shared
     with the live K/V: `qsa_kv_bytes_per_cell x n_qsa_layers x max_context x batch` (generate.cpp:11249-11254),
     sized from the RAM free NOW that the model is loaded (#3493, :11211-11213); an explicit N MiB is kept as
     asked; `SAGUARO_PARK_MIB` wins over the flag (:11230-11233). The release policy under pressure:
     park_policy.hpp (free floor 16 GiB or an eighth of the host, `default_free_floor` :158, generate.cpp:11234-11239;
     the severe floor `--conversation-cache-min-free-mib` 2560 MiB, generate.cpp:884, :11240; PSI / swap / idle
     limits :11241-11244).
   - Settings: `--conversation-cache-mib`, `--conversation-cache-slots`, `--conversation-cache-min-free-mib`,
     `--conversation-cache-min-tokens`, `SAGUARO_PARK_MIB`, `SAGUARO_PARK_FREE_MIB`, `SAGUARO_PARK_PSI`,
     `SAGUARO_PARK_SWAP_MIB`, `SAGUARO_PARK_IDLE_S`.
4. **The pinned extras** (the pin reserve and the staging / hand-off buffers) - last in the order (cut first).
   - `pin_budget.hpp:1-227`: the soft + hard reserves held while the expert arena pins (Windows CUDA: 640 + 160
     MiB by default, :92-100, :130; Linux: none - the driver pins past RLIMIT_MEMLOCK, :98), taken before the
     arena (generate.cpp:7036) and given back after (:155-173); `host_alloc_guarded` retries the buffers whose
     failure ended a load once the reserve is handed back (:196-213). The buffers themselves - the verify
     window's staging, the session's pool staging, the KV copy's tables (:5-6) and the prompt staging (sized
     from the prefill chunk at first use, generate.cpp:10856, :17441) - size themselves at runtime.
   - Settings: `SAGUARO_PIN_RESERVE_MIB` (pin_budget.hpp:17-18, :92-100), `SAGUARO_ARENA_PIN_GIB` (the arena's
     own pin cap, :223), `SAGUARO_TEST_PIN_BUDGET_MIB` (test knob, :20-22).
5. **The session store** - listed by the plan's intro; no budget of its own: the session files are on disk
   (`--session-dir`, the folder cap `--session-dir-gib`, session_dir.hpp:50-59), its RAM rides the conversation
   cache's pool and the write queue (session_log.hpp). Nothing to plan for it at load.
6. Beside the four, two figures the plan's order does not budget but the load reading sees:
   - **The K/V host copies** (the streamed K/V pool + the turn-save captures): `resident_policy.hpp:24-43` -
     runtime = 2x the committed pool (backed bytes + the elastic growth step), already counted by the P124x cap
     on the tier (generate.cpp:6811-6813) and by the park pool's sharing (the conversation cache's pool IS the
     live K/V's pool, generate.cpp:11250-11252).
   - **The file tier's page cache** (OS-managed, not the engine's): the mmap'd experts, released with
     `posix_fadvise`/`madvise` DONTNEED (expert_source.cpp:4436-4447); MemAvailable counts its reclaimable
     pages (expert_source.cpp:94, :397), which is why the plan reads MemAvailable and not MemFree.

## 2. What changed (the plan's steps 1-3)

**Step 0** (`303ec0da3`): `SURVEY.md` - the k5 QEngine survey read back out of this repository's own history
(commit 68d33f147; the plan's source path is outside the worktree and the run rules refuse it), byte for byte,
as qe1/qe4/qe5's steps did.

**Step 1** (`c30ae0075`) - the plan's pure policy:
- `engines/qfn/include/strata/core/host_ram_plan.hpp` (new): `plan_host_ram(MemTotal, MemAvailable, Wants)` in
  `strata::core::hostram` - the fixed priority order (the expert RAM tier first, never reduced below what the
  setup asked unless it cannot fit; then the PLE row cache; then the conversation cache; then the pinned
  extras), the 4 GiB reserve (`kReserveBytes`: the wants' sum may reach MemAvailable less it), the cut from the
  BOTTOM of the order up when over-committed, each consumer's budget + reason, the cuts in order, and the one
  start line (`Plan::said`: total, available, room, each consumer's budget, what was cut and why). Pure,
  header-only, saturating on a sentinel want; an unknown MemAvailable cuts nothing and says so. QEngine's order
  is re-stated from the survey's description - no QEngine code copied, so no MIT notice travels.
- `engines/qfn/tests/core/host_ram_plan_test.cpp` (new) + the `host_ram_plan_test` ctest target in
  `engines/qfn/CMakeLists.txt` (beside `resident_policy_test`, the other header-only host policy): 31 checks -
  a large machine (everything as asked, the line's figures), a small one (the pinned extras and the conversation
  cache give way, the tier and the PLE cache stand, the cuts listed bottom-first), an over-committed one whose
  bottom is exhausted (the tier is cut too - "it cannot fit below what the order left it"), a host at the
  reserve (no room, everything cut to nothing), the boundary (the sum exactly at the room fits - the rule is
  "exceeds"), the unknown reading, the unknown total, and the saturated sentinel.
- No setting added, so no SETTINGS.md row (the plan preferred none).

**Step 2** (`384e66a20`) - the wiring, one call at the load:
- `engines/qfn/src/core/expert_source.cpp`: in `FileExpertSource::pin_cache_complement`'s budget branch - the
  site that reads MemAvailable and clamps `--resident-budget-gib` (the #403 clamp) - the plan is made once per
  load and said in ONE start line (`FileExpertSource: host RAM plan: ...`). The tier's want is the budget asked;
  when the plan is over-committed and cuts the tier, `budget_bytes` takes the plan's share before the #403
  clamp refines it (its 256 MiB margin stays the final word on the tier's size, as today); when the plan fits,
  the budget stands untouched - identical to today. The `kResidentWhatFits` retry (#467's second try) skips the
  plan: the whole-copy attempt already said it.
- `engines/qfn/include/strata/core/expert_source.hpp`: `pin_cache_complement` takes the other consumers' wants
  as a new trailing argument (`const hostram::Wants* others = nullptr` - nullptr: unknown, as before), plus the
  header include.
- `engines/qfn/src/program/generate.cpp`: the call fills the wants from the options - the PLE row cache as it
  was opened (`--ple-row-cache` rows x `PLE_ROW_BYTES`), the conversation cache when it is explicit (the auto
  pool sizes itself from the RAM free at serve start - the park block - so the load-time plan counts it as
  nothing), and the pin reserve (the same figures `pin_budget.hpp` holds: Windows CUDA 640 + its quarter, at
  least 64 MiB; Linux holds none, and the staging / hand-off buffers size themselves at first use).
- Placement only: no token-level path touched; with the sum fitting (every layout the setup lays out) the
  budget is byte-for-byte today's.

**Step 3** (`173d0e867`) - the setup's estimate on the same order:
- `tools/qfn_fit.py`: the shared rules table - one comment beside the new constants `RAM_PLAN_RESERVE_GB` (4)
  and `PLE_ROW_CACHE_GIB` (the engine's default `--ple-row-cache`: 1,048,576 rows x 90 B ~ 0.09 GiB), naming
  `host_ram_plan.hpp` as the engine's twin - and `host_ram_plan(ram_gb, quant, pinned_gib)`: the same priority
  order, the same reserve, the same cut from the bottom, one plain line. `plan()`'s `--resident-budget-gib`
  goes through it, so setup and engine agree: on every layout the setup lays out the plan is the tier as
  `resident_budget_gib()` has always laid it (the other consumers' wants fit the room beside it - the existing
  pins unchanged, verified below), and on a machine over-committed the estimate says the cut instead of a
  number the engine would refuse.
- `tools/test_qfn_fit.py`: four tests (it fits on the measured 96 GB PC; the bottom giving way on a 12 GB PC
  with the pinned extras while the tier keeps its 8 GiB floor; the tier cut last on a 10 GB PC; the unread RAM
  keeping every want). `tools/test_setup_qfn.py`'s `test_ram_tier` (the plan's named module for the fit
  change): `plan()`'s budget IS the plan's tier.

Build note: the plan's "--geo qwen4" needs no switch - one `saguaro-qfn` carries Flash-Next and Qwen4 (the
shape is read from the GGUF; `tools/test_build_py.py` pins that there is no `--geo`), so the CUDA sm_75 build
below covers it.

## 3. Tests run and their results

All CPU-only, one at a time, on mangonel; no GPU run, no engine run, no nvidia-smi.

- `host_ram_plan_test` (the plan's named unit test): standalone
  `g++ -std=c++20 -O2 -Wall -Wextra -Werror` - **31 checks passed**; through the build tree
  `ctest -R host_ram_plan_test` - **1/1 Passed** (test #42).
- `tools/test_setup_qfn.py` (the plan's named module for the fit change):
  `python -m unittest tools.test_setup_qfn` - **192 tests OK (1 pre-existing skip)**.
- `tools/test_qfn_fit.py` (the changed file's own module - run as the regression check on the pins it carries,
  disclosed although the plan named only the two above): **58 tests OK** - the existing tier pins (71 / 8 / 103
  / 44 / 76 / 11, the page-cache tier, the 16 GB review finding 3) all unchanged by the routing.
- Build of the touched targets only (`strata`, `strata_engine`, `host_ram_plan_test`), CUDA sm_75 at
  `nice -n 19`: engines/qfn configured standalone (nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DSAGUARO_ISA_FLOOR=avx`, tests on, ggml from the pinned 3cf03257f shallow-fetched into `scratch/llama.cpp`
  as qe1's recipe did), then **186/186 steps, zero errors**; `saguaro-qfn` linked 106 MB ELF,
  `libstrata_engine.a` built, the binary carries the new start line (`strings`: "host RAM plan"). The warnings
  are all pre-existing (#611-D on `expert_source.hpp`'s prefetch virtuals, `generate.cpp:17029`'s unused `w` -
  the base's own, #177-D in the kernels); none from a changed line.
- `tools/check_hip_compat.py` and `tools/check_pre75.py`: **rc 0** (the house cross-platform checks; 176
  sources).

GPU / card tests left to the manager (none run here, per the run rules):
1. The plan's card step: one load with `systemd-run -p MemoryMax=` on a small cap, to see the cut line - the
   start line's "cut ... from the bottom of the order" and the tier's share under a capped host.
2. A normal load (T4 box or the 9070 XT box): the start line present with the tier = the config's
   `--resident-budget-gib` and nothing cut, and the answers unchanged (placement only).
3. The full ctest pass and the full build on the harness (only the three touched targets were built here; the
   vendored `strata_mmq` test-link failures are pre-existing on this base, as qe5 recorded).
4. A Windows run, if the manager has one: the plan's line should carry "the pinned extras 0.78 GiB" (the pin
   reserve's default) where Linux carries none.

## 4. Open questions

1. **The cuts below the tier are logged, not enforced, at the load site.** The plan's order cuts the pinned
   extras, the conversation cache and the PLE row cache before the tier, and the line says so; but at the
   budget site the engine owns only the tier. The PLE cache is opened before the tier is pinned
   (generate.cpp:4775 vs :9701) and has no resize hook; the conversation cache's auto pool is sized AFTER the
   load from the RAM free then - which already is what the plan leaves it, so the auto case enforces itself;
   an explicit `--conversation-cache-mib` and the PLE rows keep their full size with the cut logged. Hard
   enforcement would need hooks at those sites - bl31's runtime-pressure machinery (part 2) is the natural
   home, and the plan's own split (part 1 = the load-time plan) stops here.
2. **The reserve vs the headroom.** The plan's room is MemAvailable - 4 GiB; the engine's `--resident-budget-gib`
   headroom defaults to 4 GiB with the flag but 8 GiB otherwise (generate.cpp:680). With an 8 GiB headroom the
   #403 clamp stays the binding figure on the tier (the planner's grant is looser and the clamp refines it, as
   today); with a lowered `SAGUARO_RESIDENT_HEADROOM_GIB` the planner's cut can bind first. The line reports
   the planner's figures either way. Whether the reserve should ride the headroom instead of a fixed 4 GiB is
   Ken's call (the plan fixed 4 GiB; the unit test pins the boundary at it).
3. **The PLE want assumes 90 B rows** (`PLE_ROW_BYTES`, the IQ4_NL row the geometry derives); an FP8 table's
   rows are 160 B, so the want under-counts that table's cache by ~0.07 GiB. Immaterial against the tier; noted
   for completeness.
4. **The setup reads the total, the engine the free.** `host_ram_plan`'s setup-side figures use `ram_gb` (the
   total); the engine re-plans from MemAvailable at load, which is the binding one on a busy machine - by
   design (the plan's step 2 behaviour change is at load). A PC whose RAM grew/shrank between setup and load
   gets the engine's line, not the setup's.
5. **The card step's cap figure** is unpriced: with the live configs (UD-Q4_K_XL, `--resident-budget-gib` 71 on
   the 91.7 GiB box) the wants sum to ~71.2 GiB against a ~87 GiB room - the cut line only appears under a
   `MemoryMax=` cap near the wants' sum; the manager may want to cap at, say, 75 GiB to see it fire.