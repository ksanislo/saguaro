**FIX-FIRST** (manager, card batch 18): the HIP build fails - see CARD-RESULT-batch18.md.

# REVIEW-RESULT - G12 (hy4 elastic K/V on HIP + mem_vs_ctx double count), diff fba6d7e02..79970cd38

**MERGE-WITH-NITS**

Reviewed `git diff fba6d7e028debffcd2ca6526b7bd35bf6b7e43fb..HEAD` (9 files: `src/hy4/hy4_model.cu`,
`src/hy4/hy4_elastic.hpp`, `CMakeLists.txt`, `tools/mem_vs_ctx.py`, `tools/test_mem_vs_ctx.py`, `saguaro.py`,
`docs/HY4-FLASH.md`, `docs/DIVERGENCE.md`, the report) against `PLAN-g12-hy4-hip-elastic.md` and
`REPORT-g12-hy4-hip-elastic.md`. No correctness bug found; the findings below are log-accuracy and latent-race
nits, none blocking. No code was edited.

## Findings by severity

1. **LOW - the probe NOTE can print on the eager fallback it contradicts.** `src/hy4/hy4_model.cu:4640-4642` prints
   `NOTE the host-pointer attribute is refused here, but a registered page answers with its own address: the rows'
   pin grows with use` whenever `kv_host_proved` is set - even if `GranuleArena::open` then fails and
   `kv_host_rows` falls back to the whole-context `cudaHostAlloc` (`:4180-4194`), in which case the same log shows
   the EAGER INFO line (`kv_host_gb=9.16 ... every position in pinned memory`, `:4636-4638`) plus its own
   `NOTE elastic pinned rows off` (`:4183-4184`). The report's open question 2 reads "no NOTE line at all = the
   eager path by refusal"; this edge prints the NOTE *with* an eager start, and would mis-read card-test item 3
   ("appears exactly once ... where the arena opened by the probe"). One-word fix: gate on `lazy` (arena present,
   `:4627-4629`) as well as `kv_host_proved`.

2. **LOW - `hip_vmm_here()` caches through a transient `0`.** `src/hy4/hy4_model.cu:2049-2061`: the writer stores
   `hip_vmm = 0` before the probe loop and the final value after, over a plain `mutable int`. A second concurrent
   reader could observe the intermediate `0` and return false for the load forever (plan charges the whole context
   while `kv_reserve_rows` still reserves elastically - under-safe direction, a moved placement, not corruption),
   and the unsynchronized read/write is a formal data race. Today every caller is the load thread (planning through
   `kv_charge_cells` `:2066-2068`, `caches()` `:4602+`; the `placer` thread at `:5599` touches neither), so this is
   latent, and it matches the existing `kv_host_lazy` style (`:4126-4145`) - but a `std::atomic<int>` or compute-
   into-a-local-then-publish would cost nothing.

3. **NIT - `kv_host_give_back()` leaves the last GPU of `G` current.** `src/hy4/hy4_model.cu:4231-4234` sets each
   device to drain it and never restores the previous current device - new on CUDA-with-arena (base touched no
   device here; on the eager/`arena==null` path the `any` check at `:4227-4230` returns early, so the OFF paths
   stay untouched, as claimed). Benign in this engine: every call site is followed by work that sets the device per
   operation (the `restart()` closures `:11444`, `:11684`, the warm-up `:11831` all lead into `forward`, and the
   pre-existing `state_load` at `:12319-12324` already leaves a device set and continues), but a caller that ever
   assumed the inherited current device would now be wrong. Worth a restoring `cudaGetDevice`/`cudaSetDevice` pair
   like `every_device_registers_at_own_address` already does at `:4150-4157`.

4. **NIT - probe guard differs from GLM's.** `src/hy4/hy4_model.cu:326` uses `#if !defined(__linux__)`;
   GLM's identical probe (`src/core/glm_model.cu:924-926`) uses `#if defined(_WIN32)`. Hy4 builds for neither
   macOS nor BSD ("Windows and Mac: not built", `docs/HY4-FLASH.md`), so the two agree in practice; it only means
   a hypothetical non-Linux, non-Windows port answers false without the round trip GLM would still attempt.

5. **NIT - HIP `vmm_granule` trusts RECOMMENDED without ik2's guard.** `src/hy4/hy4_model.cu:406-420` uses the
   RECOMMENDED granule as both the support test and the rounding; ik2 first checks the MINIMUM and accepts
   RECOMMENDED only when `rec >= min && pow2` (`src/ik2/ik2_vmm.hpp:358-380`). A driver reporting a recommended
   smaller than the minimum would pass `hip_vmm_here`, reserve successfully, then fail every grow's
   `hipMemCreate`/`hipMemMap` - per-request `elastic KV rows ... cannot back` errors (`:4547-4554`) instead of the
   honest eager start. Same shape as the CUDA branch (which also asks RECOMMENDED), so consistency argues it can
   stand; the card rerun will show it if gfx1201 ever disagrees.

6. **INFO - the alignment-0 reservation is the proven half of ik2's two-step.** hy4 reserves at alignment 0 always
   (`src/hy4/hy4_model.cu:4479`, `:4516`); ik2 tries the recommended alignment first and drops to 0 only after a
   first-commit `hipMemSetAccess` refusal on a fresh range (`src/ik2/ik2_vmm.hpp:434-448`). The deviation is the
   documented card row (recommended-aligned reservations land only their offset-0 step), and QFN's always-0 shape -
   report section 2b says so; the fallbacks (whole allocation + once-line) are complete either way.

7. **INFO - the grow's plain `cudaMemset` is the safe, not the fast, choice.** `src/hy4/hy4_model.cu:4457-4463`:
   on HIP a plain memset is a device-wide wait (`src/ik2/ik2_main.cu:10833`), and ik2 uses a stream memset on the
   engine stream. hy4 cannot copy that choice cheaply: all its engine streams are `cudaStreamNonBlocking`
   (`src/hy4/hy4_model.cu:2440`, `:3490-3492`), so a NULL-stream async memset would not be ordered before them -
   the blocking memset is what actually guarantees the span is zero before any kernel names it, and it costs one
   wait per grow (O(log) per conversation). Correct as written; the comment could say why not `MemsetAsync`.
   The zeroing itself is real value: `caches()` skips the pooled `cudaMemset` exactly for the elastic path
   (`:4617-4618`, `:4650-4651`, "born zeroed" was an undocumented driver courtesy the eager rows never had).

8. **INFO - one intentional CUDA-visible change.** `host_elastic()` `src/hy4/hy4_model.cu:4126-4145` now probes on
   any backend where the driver *refuses* `CanUseHostPointerForRegisteredMem`, where G3 pinned the whole context
   there. That is P125w's gate (`include/maya/core/granule_arena.hpp:56`), exactly what GLM/QFN do; where the
   promise is given the answers are identical, and `HY4_KV_HOST_ELASTIC=0` skips both attribute and probe
   (`:4130-4138`). The report states this precisely ("unchanged where the driver gives it").

9. **INFO - mixed-rig charge/allocation disagreement** (`hip_vmm_here()` all-or-nothing over `G` while
   `kv_reserve_rows` falls back per GPU) is correctly recorded as the report's open question 3 and predates this
   branch on CUDA.

## The brief's checklist, verified

- **OFF paths byte-identical where claimed.** `git diff` removes 11 lines in `hy4_model.cu`, all inside
  `vram_lazy()` / `host_elastic()` / one stub comment - the CUDA `#if !defined(MAYA_USE_HIP)` VMM members
  (`:4249-4407`) are untouched, and the base's `#ifdef MAYA_USE_HIP return false` only moved into
  `hip_vmm_here()`'s macro-off path (`:2049-2061`, `:4590-4600`). `HY4_KV_VRAM_ELASTIC=0` short-circuits before
  `hip_vmm_here` (`:2038-2039`, `:4472`, `:4506`); `HY4_KV_HOST_ELASTIC=0` never probes; eager give-back returns
  before the drain. CUDA `vram_lazy`/`host_elastic` answers for ON and OFF match the base line for line.
- **P125z2 (never unregister a range a queued access may name).** `kv_host_give_back` now drains every GPU
  (`:4231-4234`) before `release`, only when a granule exists; teardown order holds (streams synced `:1389-1393` ->
  `kv_vmm_free` `:1394` -> arena `release`/`close` `:1445-1449`); registration stays ahead of use (grow first in
  `attn_core` `:6293-6294`; `state_load` syncs `:12319-12324` then backs `:12328-12332` before any copy `:12344`).
- **Locks / threads / stdout.** No nested acquire: `KvVmm::mu` (`:4543`) guards `kv_vmm_back` alone - no other lock
  inside it; rows and pools grow sequentially (`:6293-6294`); arena/pinner locks are taken on disjoint paths; no new
  thread. The two new engine lines ride `info.push_back` (load-time, same as the existing `kv_said`/`kv_host_lazy`
  style); the only new direct writer is `fprintf(stderr, ... unmap refused ...)` at teardown refusal
  (`:4579-4584`), matching ik2's proven line.
- **HIP branch is the sibling shape, call for call.** `hipMemCreate`-per-grow mapped whole at its own offset,
  handle released at the map (`:4431-4467` vs `src/ik2/ik2_vmm.hpp:509-517`), one access grant per fresh span,
  unmap exactly one allocation per `hipMemUnmap` at teardown (`:4573-4586` vs `ik2_vmm.hpp:455-474`), spans recorded
  only on success (`:4465`), memset takes the reservation's own GPU (the `5f8751ee4` fix - and `state_load` calls
  the grow while the last loop's device is current, `:12319-12331`, so it is load-bearing there). DFly2 shares the
  trunk's `kvv` only when that layer is on the head's GPU (`:9393-9401`, `:9416-9418`), so a grow's device is the
  caller's device everywhere else. `hipDeviceptr_t` used as the integer type throughout.
- **Generated file rule.** `serve/qfn_engine.py` is not in the diff - nothing bypassed `tools/saguaro/extract_qfn_engine.py`.
- **Tests exercise the change.** `tools/test_mem_vs_ctx.py:337-363` pins all three counting claims (batch-16
  double copy reads 2501, DS4's two card lines with echoes still sum 6144, echo-only counts once); the echo regex
  matches the real format (`serve/logctx.py:5`, `serve/server.py:10466-10486`, `logctx.stamp(ms=True)`). The HIP
  branch itself is untestable in this fence (no ROCm) - mitigated as the report says (configure-gated snippet
  `CMakeLists.txt:849-889` in ik2's exact shape `:1096-1133`, the call-for-call read, `check_hip_compat`).
  `hy4_elastic_test` pins the arithmetic the HIP branch reuses unchanged; `saguaro.py`'s flag-off behavior is the
  reading `tools/test_setup_amd.py:93-95` pins (that module is outside the plan's set - read, not run).
- **No secrets, no paths outside the repo** in any changed line (the only `/opt/rocm` mention is the report's prose).

## Re-ran in this review (one at a time)

Working tree clean at `79970cd38`; `ninja -C scratch/build-g12-hy4 maya-hy4 hy4_elastic_test` -> "no work to do"
(the committed HEAD is what was built). `./scratch/build-g12-hy4/hy4_elastic_test` -> **ok**.
`python -m unittest tools.test_mem_vs_ctx` -> **Ran 44, OK**. `python -m unittest tools.test_setup_hy4` ->
**Ran 35, OK**. `tools/check_hip_compat.py` -> **clean**. `tools/hip_syntax_check.py` -> not runnable here
(no `/opt/rocm`, same state the G11 review recorded) - the HIP branch's first real compile remains the card build,
as the report states.

## Bottom line

The two #ifdefs the plan blamed are really fixed the way the plan asked (proof-gated host arena, ROCm's own VMM in
the sibling engines' card-proven shape, the refusal named once in the log and the docs, the double count deduped
with the two-card sum preserved, the recommendation down to one flag). The card rerun's checklist (report section 6)
is the right next evidence; findings 1 and 3 are worth a touch in a follow-up before that rerun reads the logs.
