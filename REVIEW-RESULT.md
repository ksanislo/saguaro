# REVIEW-RESULT - G7 mm3 elastic, re-review of the fix round (diff 0d2ab4af..74aef2775 vs PLAN-g7-mm3-elastic.md / REPORT-g7-mm3-elastic.md)

**MERGE-WITH-NITS**

The prior round's FIX-FIRST finding (trim unregistered an interior pointer) and its minors are fixed
as prescribed and verified in the code: grows record their bases (`kvh_runs`,
src/mm3/mm3_model.cu:503-506, pushed at 916), the trim cuts only at a registration base
(`kvh_trim_bound`, src/mm3/mm3_kv_host_growth.hpp:46-56, used at src/mm3/mm3_model.cu:932) and
unregisters every run at its own base top-down (939-948), `kvh_unregister` madvises only after a
successful unregister (880-887), teardown gives every run back at its base before munmap
(1210-1226), the grow's rollback hands back exactly what it registered (896-912), and the unit test
asserts the interval property - every trim boundary a base, `backed` never under the first step -
on the review's own histories and a grow/trim-forever simulation
(tests/mm3_kv_host_growth_test.cpp:75-95). The CMakeLists diff is pure addition (6/0). Off-path
finding 5 (ctx_room vs the host steps) stays the report's open question 1, as agreed. What remains
is minor:

## Minor

1. **`kvh_trim` drops a run from the bookkeeping even when its unregister failed**
   (src/mm3/mm3_model.cu:943-951): `kvh_unregister` now *returns* whether it unpinned, but the trim
   loop discards the result and unconditionally does `runs.resize(j); kvh_backed = cut`. Pages are
   not madvised on failure (882) - good - but a failed run is now unreachable: teardown walks the
   same truncated `kvh_runs` (1211-1222), so the registration leaks across an in-process model swap,
   and the slot's next grow registers `[cut, ...)` over the still-live run and dies every later
   request with `HostMemoryAlreadyRegistered` - the exact family a29b4b0ea closed, reachable only
   through `cudaHostUnregister` failing at a valid base after the full device sync (934-937), which
   should not happen; QFN swallows the same failure (engines/qfn/src/core/layer.cpp:820-828) and is
   no better. Cheap hardening: on a false from `kvh_unregister`, stop the give-back there (keep that
   run and everything under it) and log one line, instead of trusting the call.

2. **"a grow that runs out of RAM fails that request" (REPORT-g7-mm3-elastic.md:59-60, card test 7)
   is per-request only on the prompt/fit path - during a decode step it fails the whole batch.**
   The refusal is raised inside `ctx_ensure` from `Model::forward`/`forward_rows`/`pipe_tick`
   (src/mm3/mm3_model.cu:4858, 4973, 5006), whose error path in the decode loop `failed()`s every
   row of that step (src/mm3/mm3_main.cpp:1239-1241). The remove-one-row shape exists only in
   `room()`'s pre-check (1223-1231) and the pipeline/prompt `ctx_fit` calls (1296, 1411), and those
   gate on `ctx_room`, which measures the index keys only (src/mm3/mm3_model.cu:589-594) - open
   question 1. The engine does run on and states recover (clear + ERR), and index-key refusals from
   the same `ctx_ensure` have had this batch shape all along, so this is report precision + the kept
   open question, not a new defect; card test 7 should expect "the requests in that step" under
   `--parallel`, one ERR line each, not "that request only".

3. **Elastic host K/V turns off the RAM clamp for a config whose *index tier* host cache is still
   whole-pinned.** With the elastic host on, `plan_memory` skips the RAM context clamp entirely
   (src/mm3/mm3_model.cu:1811-1823) - but `SAGUARO_MM3_IC_STREAM` keeps a second, non-elastic host
   allocation of the whole context (`ic_host`, 2286-2295) and its bytes are inside the very `per`
   the skipped clamp used (1815). `kvh_host_wanted` gates on env/Linux/page-alignment/the probe only
   (511-517) - it does not apply the index keys' own "no `SAGUARO_MM3_IC_STREAM`" rule. Where the
   index tier alone exceeds the RAM, the load now ends in `err = "index cache tier: ... not
   allocated"` where the base clamped `--max-context` with a NOTE; the elastic INFO's "GB at the
   full context" also counts positions whose tier never grows lazily. Niche (IC_STREAM is the
   tiered-index config, already incompatible with the elastic keys, 1948) - but one condition in
   `kvh_host_wanted` (or clamping against the tier's own `per` when IC_STREAM is set) closes it.

## Info

4. If the NORESERVE mmap fails after the plan committed to elastic (no clamp ran), the whole-pin
   fallback can fail the load (src/mm3/mm3_model.cu:2230-2240) where the base would have clamped.
   VA exhaustion only; the NOTE at least names it (docs/SETTINGS.md:1973 says so - fix 3 verified).
5. `kvh_probe_ok` ignores `cudaSetDevice(d.id)` before probing (src/mm3/mm3_model.cu:549-551): a set
   -device failure would probe the previous card twice and pass the address proof unproven for that
   card. Unreachable in practice (D's construction hard-checks the same call, CK at 1917).
6. 4096 is hardcoded as the page (src/mm3/mm3_model.cu:516, 529-530, 566-573, 2220): on Linux
   kernels built with 64K pages the probe would pass while step boundaries misalign `cudaHostRegister`
   at every grow. QFN carries the identical assumption (kv_host_prefix_bytes' 4096 page_align at
   engines/qfn/src/core/layer.cpp:837), so parity, not a regression.

## Checked and sound

- **Feature OFF byte-identical**: `SAGUARO_MM3_ELASTIC=0` skips the block wholesale (1940-1960) -
  `el_pos` stays 0, no NOTE, exactly the base behaviour; `SAGUARO_MM3_KV_HOST_ELASTIC=0` returns from
  `kvh_host_wanted` on the env test before any CUDA call (512), lands on the untouched clamp chain
  (1823-1835), the `cudaHostAlloc` whole-pin (2235-2240), the old INFO string (the ternary's else at
  2786-2788 is byte-for-byte the old tail), no slabs, and `cudaFreeHost` teardown (1226). With both
  off, `ctx_ensure`/`ctx_trim` gain only two no-op calls (599, 641). Non-Linux: the mmap block is
  `#if defined(__linux__)` (2214-2234, 1223-1225) and `kvh_host_wanted` refuses off-Linux (513-514);
  `sys/mman.h` was already Linux-guarded (31-32).
- **The probe cannot cache a false refusal**: `kvh_host_wanted` is called only from `plan_memory`
  (1818) and the allocation (2215), both inside `load` after `D` is filled (1910-1934) - the only
  sites - so `kvh_probe_ok`'s `D.empty()` latch (545-546) never sees an empty `D`. It probes every
  card, latches once, restores the current device, drains the error; QFN's proof, same shape.
- **Registration arithmetic**: `KvSlab`'s array offsets/sizes match `k::kv_carve` exactly for every
  format - codes then scales per array, K then V, bf16 the two-array shape with `kc16`/`vc16` as the
  code arrays (src/mm3/mm3_model.cu:2246-2266 vs src/mm3/mm3_kernels.cuh:49-65); bases are 4K-aligned
  (`max_ctx % 4096` gate, steps floored to 4096 positions at 566-573, every carve offset a multiple
  of `rows = max_ctx*n_kv` rows); grows register only fresh suffix pages `[have, target)` - no live
  registration is re-made, no pointer moves, no kernel touched; a grow's all-or-nothing failure
  rolls back at the bases it registered (908-911) and reports the QFN-shaped ERR (875).
- **Trim discipline**: only `ctx_fit` trims and only with `pipe_busy()==0` (4991-4994), syncs every
  card first (934-937) like the pre-existing `ctx_trim` (648-649); the cut is the first run start at
  or past the step-rounded keep, runs go top-down each at its own base, the first run (base 0) can
  never be given back; `kvh_runs`/`kvh_backed` stay a consistent partition after any
  grow/trim/re-grow sequence (the simulation test proves the invariant).
- **Threads and locks**: no new mutex anywhere, so no nested acquire; the per-conversation containers
  (`kvh_backed`, `kvh_runs`) are touched only at their own index, `kv_slabs` is read-only after the
  load, concurrent grows of two conversations register disjoint ranges (runtime-API safe), and a
  grow during an in-flight pipeline adds mappings nothing can read yet (the forwards ensure rows
  before every step: 4858, 4973, 5006, state_load 4677). `state_save` (4635) reads host rows without
  an ensure of its own but inside the invariant: trim keeps >= step_up(kept) >= kept >= the saved
  length, so `rows_io`'s fwrite only sees pinned pages. The new runtime line is a single
  `fprintf(stderr, ...)` (918-919) matching ctx_take/ctx_give (727, 858) - stdout protocol lines
  untouched.
- **Default coupling named**: the gather's default flip with the elastic keys is stated in the load
  INFO exactly where the slots open (2273, 2790-2795), in DIVERGENCE item 2 (docs/DIVERGENCE.md:261-265)
  and in the report; `SAGUARO_MM3_KV_GATHER_CHECK` exists for card test 11 (3939). `--tp` keeps its
  whole pin: with `tpe` live `Impl::load` never runs (4582-4600) and every ctx entry no-ops (4990-4996).
- **Docs match the code**: the SETTINGS rows' silent-vs-NOTE split (docs/SETTINGS.md:1972-1974) is
  exactly what 1948-1951 and 2230-2232 do; `mm3::env` resolves the documented
  `SAGUARO_MM3_*` names (src/mm3/mm3_env.hpp:10-14). The growth rule mirrors QFN's
  (engines/qfn/include/strata/core/kv_host_growth.hpp:25-57) with the run-boundary addition the
  variable-size runs need. All five new CUDA names are in the HIP map
  (include/maya/hip_compat/cuda_runtime.h:96-100); the clang HIP sweep is unrunnable here (no
  /opt/rocm) - the same stand-in the coder used.
- **Generated file rule**: neither `serve/server.py` nor `serve/qfn_engine.py` (nor anything under
  serve/, engines/, tools/) is in the diff - the extractor had nothing to run. No secrets, no writes
  outside the repo (the only absolute paths are the venv/ROCm names quoted in docs); commit trailers
  clean over all 11 commits.

## What I ran (each module alone, no servers, no GPU touched)

- Incremental rebuild of the plan's targets in `scratch/build-fx1` (the report's sm_75 dir, already
  at HEAD): `maya-mm3` + the four runnable CPU tests + `mm3_lane_test` rebuilt exit 0, zero warnings.
- `mm3_kv_host_growth_test` ok (the trim-boundary asserts included); `mm3_slots_test` ok;
  `mm3_sampler_test` OK; `mm3_lane_plan_test` passed; `mm3_lane_test` SIGILL (exit 132) -
  pre-existing environment: its three inputs are byte-identical to 0d2ab4af (empty diff) and this
  host has no AVX2/FMA while CMakeLists.txt:932 compiles it `-mavx2 -mfma -mf16c`, as the report says.
- `serve.test_server`: Ran 197 tests, OK (95.6 s); `serve.test_priority`: Ran 80 tests, OK (112.2 s)
  (`/opt/llm/saguaro/.venv/bin/python -m unittest`). GPU-labelled mm3 tests stay for a card, per the
  plan's no-GPU rule; the report's card-test list (incl. the extended trim test 5) is the right net -
  tests here exercise the arithmetic, not the CUDA wiring, which is all a card can check.
