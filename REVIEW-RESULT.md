# REVIEW-RESULT - G7 mm3 elastic (diff 0d2ab4af..b76e31f9 vs PLAN-g7-mm3-elastic.md / REPORT-g7-mm3-elastic.md)

**FIX-FIRST**

## Major (fix before merge)

1. **`kvh_trim` unregisters at a pointer that is not a registration base - the trim breaks the
   conversation it trims, and the given-back RAM is not actually given back.**
   `kvh_ensure` registers fresh *suffixes*: each grow calls `cudaHostRegister(sl.a[i] + have*bpp,
   (target-have)*bpp)` (src/mm3/mm3_model.cu:890), so a conversation's registrations are the successive
   runs `[0,t1) [t1,t2) [t2,t3) ...` whose bases are the historical `kvh_backed` values
   (`step_up` of each grow's need - typically one step, the prompt's step, then doublings).
   `kvh_trim` then unregisters the whole range `[keep, backed)` with a SINGLE
   `cudaHostUnregister(sl.a[i] + keep*bpp)` (src/mm3/mm3_model.cu:921-923), where
   `keep = kvh_trim_pos(backed, n)` is the step-rounded request length - in general an
   *interior* pointer of some historical run (e.g. registrations `[0,S) [S,4S) [4S,8S)`, trim to
   `keep=2S`). The CUDA header installed here is explicit: "Unmaps the memory range whose **base
   address** is specified by ptr ... The base address must be the same one specified to
   `cudaHostRegister()`" (/usr/local/cuda/include/cuda_runtime_api.h:4999-5004). So the call fails
   with InvalidValue, `kvh_unregister` swallows it (src/mm3/mm3_model.cu:872) and then runs
   `madvise(MADV_DONTNEED)` **while the range is still registered** (src/mm3/mm3_model.cu:873-875) -
   the opposite of the reference, which madvises only after the unregister succeeded
   (engines/qfn/src/core/layer.cpp:878-887). Consequences after one such trim: the pages stay pinned
   (the trim reports RAM back that it keeps holding); their host mappings vanish under a live device
   mapping, so a host read of those rows (e.g. `Model::state_save`, rows_io fwrite,
   src/mm3/mm3_model.cu:4588-4592) silently saves zeros for rows `>= keep`; and the conversation's
   next grow calls `cudaHostRegister` inside the still-live run and fails with
   `cudaErrorHostMemoryAlreadyRegistered`, so every later request on that slot dies with
   "KV streaming: ... not registered (RAM?)" even with free RAM. QFN's pieces path unpins piece by
   piece, each at its own base (engines/qfn/src/core/layer.cpp:820-830), and its prefix path
   unregisters/re-registers the whole prefix at the array base - never an interior pointer.
   Fix: keep each conversation's step intervals (the grow-time `target` list), unregister each
   `[t_j, t_{j+1})` at base `t_j`, madvise per run only after a successful unregister; the same fix
   covers teardown (src/mm3/mm3_model.cu:1184-1189), whose single unregister at the slab base frees
   only the first step and leaks the rest of the pinned steps (harmless at exit, wrong across an
   in-process model swap - mm3_main does swap models, mm3_main.cpp:393).
   This fires on the plan's own card test 5 (trim after a long conversation, next grow re-pins) and
   on any slot reuse/resume that trims to a length that is not a historical `kvh_backed` value.
   The unit test cannot catch it: `mm3_kv_host_growth.hpp` has no notion of registration intervals -
   the pure arithmetic (grow/trim/step-up, matching strata's engines/qfn/include/strata/core/kv_host_growth.hpp)
   is right; it is the model code's interval discipline that is wrong. A fixed design should let the
   test assert "every trim boundary is a registration base".

## Minor

2. **`kvh_ensure`'s rollback unregisters ranges it never registered**
   (src/mm3/mm3_model.cu:892-897): the all-or-nothing loop unregisters all four arrays of every slab
   of the conversation, including arrays not yet reached - it works only because the failure is
   swallowed, and it `madvise`-touches pages of the failed registration. Same missing interval
   records as finding 1; tracking what was registered makes the rollback exact.

3. **SETTINGS.md says the mmap-failure case is silent; it is not** - docs/SETTINGS.md (new
   `SAGUARO_MM3_KV_HOST_ELASTIC` row: "off silently ... or when the mmap fails") vs the NOTE actually
   printed on a failed mmap (src/mm3/mm3_model.cu:2196-2198). The probe-refusal case is the silent
   one, as the row also says. One-word doc fix.

4. **Elastic default-on also flips the KV gather's default with it** - `kvg_ensure` gates on
   `el_pos <= 0` (src/mm3/mm3_model.cu:738) and `SAGUARO_MM3_KV_GATHER` defaults to 1
   (src/mm3/mm3_model.cu:727-733), so today the default config runs the gather path where the old
   default did not. DIVERGENCE item 2 documents it bit-identical and report card-test 3 ("same
   answers ... with the defaults") covers it, but neither "What changed" nor the load INFO names
   the coupling - a card run should know the default now exercises gather on top of elastic.

5. **`ctx_room` ignores the host steps** (report open question 1, unchanged code): a conversation
   can be admitted and then fail mid-request when a grow runs out of RAM
   (src/mm3/mm3_model.cu:879-901 -> ERR per request at src/mm3/mm3_main.cpp:1213,1226-1228,1411),
   the same shape as an index-key refusal. Consistent with the house pattern; keeping as an open
   question, not a blocker.

6. **Cosmetic**: the CMakeLists change reindents the untouched `mm3_slots_test` block
   (CMakeLists.txt:945-949, 8 -> 6 spaces) - unnecessary diff noise; and `kvh_unregister`'s `bytes`
   parameter only gates the zero case (the unregister itself is sizeless), which is what hid
   finding 1's range semantics.

## Checked and sound

- **Feature OFF unchanged**: `SAGUARO_MM3_ELASTIC=0` skips the whole block (src/mm3/mm3_model.cu
  ~1910-1913) exactly like the old absent-env case; `SAGUARO_MM3_KV_HOST_ELASTIC=0` returns from
  `kvh_host_wanted` before any CUDA call (src/mm3/mm3_model.cu:505-513) and lands on the untouched
  clamp chain (1790-1802), the old `cudaHostAlloc` (2201-2205), the old INFO line (2749-2756) and
  `cudaFreeHost` teardown - byte-identical. Non-Linux and unproven cards take the same path
  silently. `--tp` keeps the whole pin: with `tpe` live `Impl::load` never runs
  (src/mm3/mm3_model.cu:4542-4544).
- **Grow path**: fresh pages only, never re-registers a live run, no pointer moves, no kernel
  change; registrations and carve offsets are page-aligned (step forced to whole 4096s,
  `max_ctx % 4096` gate, `rows` a multiple of 4096); the `KvSlab` array offsets/sizes match
  `k::kv_carve` exactly for all four formats including bf16's two-array shape
  (src/mm3/mm3_model.cu:2212-2231 vs src/mm3/mm3_kernels.cuh:51-65); a failed grow is all-or-nothing
  and fails only that request.
- **Trim/threads**: trim runs only from `ctx_fit` with `pipe_busy()==0`
  (src/mm3/mm3_model.cu:4951-4955) and syncs every card before unregistering (914-917), the same
  quiet-ownership rule ctx_trim already uses (641-642); grows during an in-flight pipeline
  (`pipe_tick`, 4966) are safe because they only add mappings. `state_load` pins rows before writing
  them via the pre-existing `ctx_ensure` (4637, present at base too). No locks at all, so no nested
  acquire; the new log lines are single `fprintf(stderr, "saguaro mm3: ...")` calls matching the
  existing convention (720, 851) - protocol lines stay on stdout.
- **Probe**: per card, latched once, restores the current device, drains the error - mirrors QFN's
  proof (engines/qfn/src/core/layer.cpp:698-712); all new CUDA names are in the HIP map
  (include/maya/hip_compat/cuda_runtime.h:96-100).
- **Generated file rule**: the diff touches neither `serve/server.py` nor `serve/qfn_engine.py` -
  nothing for `tools/saguaro/extract_qfn_engine.py`. No paths outside the repo, no secrets; commit
  trailers clean.

## What I ran (each module alone, no servers, no GPU touched)

- Fresh configure + build per the plan's commands in `scratch/build-r1` (new dir):
  `mm3_kv_host_growth_test mm3_slots_test mm3_sampler_test mm3_lane_plan_test` and `maya-mm3`
  (sm_75) all exit 0; zero warnings from `mm3_model.cu` (the 31 log warnings are pre-existing
  files outside the diff).
- `mm3_kv_host_growth_test` ok; `mm3_slots_test` ok; `mm3_sampler_test` OK (0 of 13107 differ);
  `mm3_lane_plan_test` passed; `mm3_lane_test` SIGILL (exit 132) - pre-existing/environment: its
  three inputs and `-mavx2 -mfma -mf16c` (CMakeLists.txt:932) are identical to base and this host
  has no AVX2/FMA, as the report says.
- `serve.test_server`: 197 tests OK; `serve.test_priority`: 80 tests OK
  (`/opt/llm/saguaro/.venv/bin/python -m unittest`).
- HIP: `tools/hip_syntax_check.py` cannot run here (no `/opt/rocm`), so `tools/check_hip_compat.py`
  as the coder's stand-in - "every CUDA name ... has a mapping" (verified for the five new names).
