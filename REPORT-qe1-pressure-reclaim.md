# REPORT-qe1-pressure-reclaim — pressure-adaptive idle VRAM reclaim for QFN's expert cache (qe1, the k5 survey's idea 1)

Plan: `PLAN-qe1-pressure-reclaim.md`. Run: unattended, 2026-12-05, branch `saguaro/q1-qe1-pressure-reclaim`,
host mangonel (the 4x T4 box). **No GPU touched**: the cards serve other work - the build below is compile-only,
the tests are CPU-only, and the card-side rows are left to the manager under "GPU tests".

## What changed

The policy, not the machinery. QFN already parks an idle `--batch` conversation and gives its slot VRAM back to
the expert cache - but on a FIXED timer: `SAGUARO_ELASTIC_IDLE_S` (default 120 s, the T4 setups run 300;
`engines/qfn/src/program/generate.cpp`'s `eidle_tick`). qe1 adds QEngine's pressure rule on top (the survey's
idea 1: `flash_capi.cpp:1375-1405`, `kv_evict.h:85` in the survey's citations - SURVEY.md:81-107): **while another
conversation is decoding and the expert cache is short of slots (holding under 90% of them), an idle conversation
gives way after a short wait (`SAGUARO_ELASTIC_IDLE_FAST_S`, default 2 s, `=0` off) instead of the timer; the
moving conversation never gives way.** Exact (placement only): the park itself, the drain, the `BIDLE` line and
the take-back after it are the timer path's unchanged code - only which stretch makes a slot due changes, and the
log lines name the rule that fired.

The survey's own two cautions were honoured: the "above every still-generating one leaves after 0.5 s" rule and
the LRU-first eviction under archive pressure were NOT ported (the survey advises keeping the eviction off
initially - in QFN's park path a dropped archive copy means a recompute on return). No QEngine code was copied -
the policy is re-stated from the survey's description - so no MIT notice travels.

### Files (commits, one per step)

- **f49d72f37 (step 1)** - `SURVEY.md`: the k5 QEngine survey, copied in as the plan asks. Deviation, forced:
  the plan's source path (`/data/llm/logs/opencode-dev/plans/q1/k5-qengine-survey/REPORT-k5-qengine-survey.md`)
  is outside this worktree and the run rules refuse it, so the file was read back out of this repository's own
  git history instead - commit `68d33f147` is the survey's own commit (`git show
  68d33f147:REPORT-k5-qengine-survey.md`), byte for byte, 496 lines.
- **f88b6ca44 (step 2)** - the decision as pure functions:
  - `engines/qfn/include/strata/program/idle_reclaim.hpp` - `cache_short(held, full, pct = 90)` (the cache is
    short when it holds under `pct` percent of its slots; no slots / past-full / negative holds are not short)
    and `idle_reclaim(idle_s, moving, decoding_elsewhere, short_cache, fast_s, timer_s)` -> `None` / `Fast` /
    `Timer`: the moving slot never reclaims; at the fixed timer it reclaims (with or without pressure); below the
    timer, under pressure (a decoder beside + the cache short) with the fast wait on (`fast_s > 0`), it reclaims
    at `fast_s`. The vlen_pause.hpp pattern: pure, no GPU, no clock, no environment read.
  - `engines/qfn/src/program/idle_reclaim_test.cpp` + its registration in `engines/qfn/CMakeLists.txt` beside
    `slot_idle_test` (the `SAGUARO_BUILD_TESTS OR SAGUARO_BUILD_CONVERSATION_TESTS` block).
- **1c1af634d (step 3)** - the wiring + the doc row:
  - `engines/qfn/src/program/generate.cpp`:
    - `elastic_idle_fast_seconds()` (:280) beside `elastic_idle_seconds()`: `SAGUARO_ELASTIC_IDLE_FAST_S`,
      default 2.0, `<= 0` -> 0.0 (off, the timer alone); the `SAGUARO_ELASTIC_IDLE` comment block (:260-266)
      names the rule.
    - the serve loop's elastic-idle setup (:20054-20075): `eidle_fast_s` read once; the start line grows
      "; while another conversation decodes and the expert cache holds under 90% of its slots, after Ng
      (SAGUARO_ELASTIC_IDLE_FAST_S)" when the fast wait is on.
    - `eidle_tick` (:20389-20414): the pressure input - `decoding_elsewhere = batch_on()` (any slot active; a
      candidate slot is `kept`, hence never the moving one) and `short_cache` when ANY card's `Give` region holds
      under 90% - `held = v.lo + (xc.slots() - v.top)` of `xc.slots()`, the engine's own give-report arithmetic
      (:14871's "X of Y slots hold experts"). The per-slot stretch (`SlotIdleSeen`, unchanged) feeds
      `strata::program::idle_reclaim`; the verdict decides `due` (Timer) vs `fast_flag` (Fast). The read/admission
      guards (`conc_serving || in_prompt_read || share_live || cy_held_n > 0 || adm_active`), the drain
      (`pipe_drain`), the park (`persist_slot` + the slot fit/zero + the device syncs) and the take-back after
      are the timer path's unchanged code.
    - the park line (:20460-20466) names the rule: "(SAGUARO_ELASTIC_IDLE_FAST_S: another conversation decodes
      and the expert cache is short of slots)" vs "(SAGUARO_ELASTIC_IDLE_S)".
  - `docs/SETTINGS.md`: the `SAGUARO_ELASTIC_IDLE_FAST_S` row beside `SAGUARO_ELASTIC_IDLE_S` (:2235).
- **Step 4 (the build)** changed no tracked file - the build tree and the pinned llama.cpp fetch live under
  `scratch/` (gitignored) - so it carries no commit of its own; this report records it.
- `serve/qfn_engine.py` untouched: `engines/qfn/serve/server.py` was not changed, so nothing is owed to
  `tools/saguaro/extract_qfn_engine.py`.

Total: 6 files, +653/-12 over the base (`git diff afddfbab1 HEAD --stat`).

## Tests run and their results (CPU only)

- **`idle_reclaim_test` - the plan's unit test of the decision (the only test module the plan names):**
  - standalone: `g++ -std=c++20 -Wall -Wextra -Werror` clean, run OK - "idle_reclaim_test: all passed";
  - in the sm_75 build tree via ctest: `Test #163: idle_reclaim_test ... Passed 0.02 sec`, 1/1, 100%.
  - What it pins: the 90% bar (899/1000 short, 900/1000 not, 0/1000 short, 1000/1000 and 1200/1000 not, no
    cache not short, negative hold not short, the bar moves with its argument); the moving slot never reclaims
    (pressure, a decoder beside, a 1000 s stretch: all None); the live shapes (timer 300 / fast 2): Fast at
    2.0 s and past under pressure + a decoder beside, none at 1.9 s, never without pressure (cache whole) or
    without a decoder beside, the Timer at 300 s with or without pressure (299.9 s under pressure is still
    Fast), the fast wait off at 0 and below (the Timer alone at 301), the 120 s default shape.
- **CUDA sm_75 build at `nice -n 19` on mangonel (the plan's build; no GPU run):** engines/qfn standalone,
  Ninja, Release, `-DCMAKE_CUDA_ARCHITECTURES=75`, nvcc 13.1 (`/usr/local/cuda/bin/nvcc`), host g++ 14.2,
  `-DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx -DSAGUARO_BUILD_TESTS=ON
  -DSAGUARO_BUILD_CONVERSATION_TESTS=ON` (the live T4 recipe's options; `SAGUARO_MMQ_TAB` left off - the kq
  libraries are separate targets, untouched by this change), ggml from the pinned llama.cpp commit
  `3cf03257f219afbe7334045ff7c6a06ac68c627d` (`third_party/ggml/VERSION.txt`) shallow-fetched into
  `scratch/llama.cpp` (the worktree has no `third_party/llama.cpp`).
  - Full build: **186/186 steps, zero errors** (270 warning lines, all pre-existing: #128-D unreachable-loop
    template artifacts in `native_mmvq.cu`, #20058-D `#pragma unroll` in `iq_kernels.cu`, and generate.cpp's
    unused `w` at :16898 - the base commit carries the same line at :16887; none in the changed code).
    `generate.cpp` compiled clean; `saguaro-qfn` linked: 106,196,000-byte ELF PIE (`file` verified).
  - Build-dir note (disclosed): the run's two interruptions left earlier build attempts alive but STOPPED, and
    one of them raced a resumed twin on the same build directory (the killed twin had rewritten a few
    mmq-instance objects before dying). The final state was repaired by a clean incremental rebuild (15 steps:
    the raced objects, `libstrata_mmq.a`, `libstrata_kernels.a`, `native_mmvq.cu.o`, `saguaro-qfn` relinked,
    rc 0) and verified with a second incremental run printing **"ninja: no work to do"**; the raced objects
    were checked to be valid ELF relocatables (3.2 / 3.1 MB) and the archive and executable were relinked after
    them. The build log is `scratch/build-qe1.log`, the repair run's `scratch/recheck-qe1.log`.
- **House gates (CPU-only tools, run as the repo's custom does for engine changes - not test modules):**
  - `tools/test_settings_doc.py`: 5 tests OK (the new SETTINGS.md row; the name follows `SAGUARO_ELASTIC_IDLE_S`,
    which is not in the tool's ENGINE_CHECKED list, so no tool change was owed);
  - `tools/check_hip_compat.py`: rc 0 (every CUDA name/header the HIP build compiles has a mapping, no inline
    PTX, no void* arithmetic);
  - `tools/check_pre75.py`: rc 0 (176 CUDA sources of the Pascal-tier engines; every sm_70+ intrinsic in a guard
    the sm_61 pass does not compile - the change adds none);
  - `g++ -fsyntax-only -std=c++20` on generate.cpp (with `-DSTRATA_VERSION` and the CUDA includes): clean.
- **Not run, per the run rules** (only the plan's named test modules were run, one at a time): the other QFN
  test modules registered beside the change - `slot_idle_test` (the stretch tracker `eidle_tick` still uses,
  unchanged), `park_policy_test`, `giveback_policy_test` - and every GPU parity/bench target. They are listed
  for the manager below.

## GPU tests left to the manager (none run here)

1. **T4 n2 decode A/B with one chat idling mid-run** (the survey's idea-1 row): `SAGUARO_ELASTIC_IDLE_S=300`
   with `SAGUARO_ELASTIC_IDLE_FAST_S=0` (the old fixed timer) vs the new policy (`FAST_S=2`), expert-cache hit
   counters on; expect fewer RAM-tier expert reads during the decode when the idle slot gives way its VRAM back
   (the survey's plausible +1-3% on n2 decode; solo decode unchanged).
2. **4x T4 live-profile soak** with the policy on: watch the KMEM gauge, the start line's fast-wait note, and
   the park line's reason (`SAGUARO_ELASTIC_IDLE_FAST_S: ...` vs `SAGUARO_ELASTIC_IDLE_S`); confirm a park only
   ever names an idle slot and the drain stays bounded (the timer path's behaviour, now more often).
3. The CPU parity tests beside the changed area - `slot_idle_test`, `park_policy_test`, `giveback_policy_test`
   (all registered in engines/qfn's CMake; CPU-only) - can run anywhere, cards or not.
4. Any full QFN ctest pass on the cards from the sm_75 build tree (`scratch/build-qe1` has them registered;
   `CUDA_VISIBLE_DEVICES=` for the CPU-only ones, as the CMake sets per test).

## Open questions

1. **The 90% bar's denominator.** `held` is measured against the cache's LIVE slots (`xc.slots()`), the
   engine's own give-report figure. With `--vram-elastic`'s shrink active, `slots() < full_slots()`; whether the
   bar should be against `full_slots()` (what `open` allocated) is a policy call for Ken. The give region's
   arithmetic (`[lo, top)`) is unaffected either way.
2. **QEngine's two companion rules were not ported** (the plan did not ask): the "above every still-generating
   one leaves after 0.5 s" rule (`FLASH_EC_RECLAIM_ABOVE_S`) and the LRU-first eviction under archive pressure
   (`kv_evict.h:85`). The survey advises the eviction stay off initially - in QFN's park path a dropped archive
   copy means a recompute on return, different failure semantics from QEngine's.
3. **The fast park interrupts the decoding conversation** for the drain + park (`pipe_drain` waits the in-flight
   windows; the park's device syncs) - the same interruption the timer's park makes when it expires mid-decode,
   now possibly minutes earlier. The manager's A/B prices it; `SAGUARO_ELASTIC_IDLE_FAST_S=0` is the off switch.
4. **CHANGELOG carries no entry** (the plan did not ask for one); the release notes should name
   `SAGUARO_ELASTIC_IDLE_FAST_S` when this lands.
5. **"Another conversation is decoding" is `batch_on()`** (any slot active). A solo session's decode does not
   count (there is no second conversation to starve the cache of, and `eidle_tick` parks batch slots only); the
   read/admission guards (`conc_serving`, `in_prompt_read`, `share_live`, `cy_held_n`, `adm_active`) block the
   park exactly as before - the fast path only shortens the stretch, it widens no guard.
6. **The interrupted runs' build tree**: `scratch/build-qe1` is verified consistent ("ninja: no work to do"),
   but it is a scratch tree - a fresh configure + build on a quiet host is the clean reproduction (the recipe
   above; the pinned ggml fetch needs the network or a `SAGUARO_GGML_DIR`).