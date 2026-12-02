# REPORT-u90-merge (1.2.7): upstream Project Maya v1.1.89 + v1.1.90 taken into saguaro/q1-u90-merge (2026-12-02)

Base: dev `saguaro/qfn-first` @ `5aca8d37d` (1.2.6 released). The merge is a real `git merge v1.1.90`
(upstream history kept); `merge-base` = v1.1.88 exactly, so the merge carries precisely the 20 commits of
`ref/upstream-v1190-commits.txt`. Every resolution follows `ref/REPORT-u90-preview.md` except where today's dev
changed the answer - each such call is said below and in the merge commit. No GPU was used for any build, test or
verification (one incident, disclosed in "The ctest incident").

## The commits

| Commit | What |
|---|---|
| `63cffabb1` | step 0: VERSION 1.2.7-dev + the CHANGELOG's 1.2.7 draft header (Based on Project Maya v1.1.90) |
| `7d1742ce2` | step 1: the merge itself, 24 conflicted paths resolved (the message carries the per-family resolutions) |
| `51826ab9b` | step 2: the rename layer (apply + `--check` green), two new rules in `rename_rules.py` |
| `32fcb4e10` | step 3 fixup: `ik2_kernels.cuh` carries `maya/gpu_kernel.h` (the merge's only build break) |
| `089941ac6` | step 4: CHANGELOG 1.2.7 + the Arc B580 line into `docs/SPEEDS.md` |
| `3c8371b8b` | step 2 follow-up: the Intel build line says `Compiling Saguaro (…)` like the AMD/Metal ones |
| `be414c508` | step 2/3 follow-up: `ik2_kernels.cuh`'s two preview hunks restored + DIVERGENCE names the intake |
| (this) | step 4 follow-up: the intake's own words, then this report |

## What landed (step 1, the 24 conflicts)

**Take upstream (mostly auto-merged, verified after):** the GLM MFMA wave64 prompt attention and its
`mla_attn_path` hook (`glm_batch.cu/.hpp`, `glm_prefill.cu` - its code hunks merged clean, the comment hunk got
our spelling + the `SAGUARO_GLM_PREFILL_ATTN=mfma` clause), `tests/hip/glm_prefill_attention` growth, the hy4
Windows-HIP fix (`070e0d2c4`: `__builtin_memcpy` in `pack_act16`), the Intel build layer (the `MAYA_ENABLE_SYCL`
CMake block with `maya_sycl_runtime` / `maya-onemkl`, `include/maya/gpu_kernel.h` + `sycl_compat/`,
`sycl_onemkl_shim.cpp`, `sycl_compat_test.cpp`, `tools/test_setup_intel.py`, setup.py's oneAPI/oneMKL checks,
`serve/server.py`'s `("metal","intel")` gate, `serve/telemetry.py`'s `_WinIntelGpu`/`_IntelDrm`, the Neptune
scene text in `turbo-core.js`), ik2's NVFP4 AVX-512 lane rows (`ik2_cpu.cpp`), the lane NUMA taskset guard
(`ik2_lane.cpp`, kept under our `SAGUARO_IK2_LANE_NUMA`), `ik2_off.cu`'s Intel hunks (`off_fetch_plan_win`,
`off_fetch_split` - guarded), `ik2_tier.hpp`'s `"looped"` value, `ik2_draft.cu`, `ik2_iq_tables.h`,
`check_hip_compat.py`.

**Keep dev (the preview's call, re-checked against today's dev):** VERSION; CHANGELOG (ours - and the preview's
"take theirs' raw `## v1.1.89/90` blocks verbatim like u87/u88 did" is not what those merges did: u88's own
intake note lists "upstream's own `## v1.1.88` CHANGELOG section" as **Not taken** and our raw upstream history
stops at v1.1.50 - so nothing new came in, and step 4's house-style notes cover the round); README (both hunks);
`chat-view.js` (our imports + `THREE_SCENE_PROMPT` ported into our own `IDEAS` list, not their import line);
`ik2_cpu.cpp` isa_level (dev's AVX1 tier kept, theirs' MSVC `__cpuid` detect and the lower-form override folded
in as `SAGUARO_IK2_LANE_ROWS`); `ik2_kernels.cuh` (our `experts_down` signature + their SYCL hooks, and their new
ggml type ids as a union with our `kQ5_0`); `ik2_off.cuh` (ours + the two hfetch declarations inside the
`MAYA_USE_SYCL` guard); `tools/ik2_fit.py` (ours - plus the 4-line `_unsupported` Intel clause, which
`tools/test_setup_intel.py` needs); `CMakeLists.txt` (our messages/target names + the SYCL block and the MSVC
`/arch:AVX512` VNNI/VBMI fixup; `glm_dsa.cmake` include kept for the OPTIONAL no-op, `cmake/glm_dsa.cmake` stays
deleted here); the two modify/delete files (`ik2_mail_test.cu`, `test_port_portability.py`) stay deleted (CI
references neither - grep empty); `serve/model_pull.py` all three (the catalog gate tuple gains `"intel"`, not
their listing block); `serve/models.py` (our branches + their Intel `draft none / images False` branch and the
discrete `SU.intel_gpus()` filter); `saguaro.py` all 14 (our setup, with their Intel block hand-renamed in:
`check_intel_pc`, `compile_engine_intel`, `first_run_backend`'s Arc auto-pick, the check_pc refusal + `--backend`
choice, the bench's Arc card line, the config's backend/intel-env lines, the draft/pictures Intel skips);
`docs/SETTINGS.md` both (ours, + the hand-applied v1.1.89/90 delta as `SAGUARO_IK2_*` rows);
`docs/INTEL_ARC.md` theirs brand-renamed ("Saguaro's own Intel Arc backend (a preview from upstream v1.1.90)
runs Inkling 2 Mini only, not DeepSeek", our link sentence kept).

**Held at dev's state (the one deviation from the preview):** `src/ik2/ik2_main.cu` (51 hunks) and
`src/ik2/ik2_kernels.cu` (65) - and with them `tests/ik2_kernels_test.cu`, whose grown tables the held kernels
could not satisfy. The preview itself calls their resolution a feature re-port ("ported forward on top of our
structure", "this single re-port is where a u90-merge branch earns its keep", a review pass against a feature
list "before any build is trusted"). A blind hunk-by-hunk merge of 116 hunks into the elastic/split/lane-reworked
engine cannot be trusted without the card re-verification this run may not do, and half of it would ship an
engine whose tier plans and kernels disagree. So the merge lands everything else and the engine stays exactly at
1.2.6's state: **no v1.1.89/90 default flip reaches the fleet in this merge** - `IK2_RECENT`, `IK2_WLEND`,
`IK2_KEEP_EST`, the VRAM rework, the per-type kernel split, the Windows pin-budget tier planning and the Intel
hfetch/Q2_0/MXFP4 read paths are all part of the port that follows (it is the one open question that matters).
What the held files do *not* block has been landed anyway: `ik2_kernels.cuh`'s new type ids + guarded SYCL hooks,
`ik2_off.cu/.cuh`'s `off_fetch_plan_win`/`off_fetch_split` (dead until the port, guarded as upstream guards
them), `ik2_tier.hpp`'s `"looped"`, `ik2_cpu.cpp`'s lane rows - each named in the merge commit.

## Renames (step 2)

`tools/saguaro/rename_upstream.py` applied; `--check` exits 0 (exceptions aside). The settings pattern renamed
`MAYA_SYCL_{PROF,GEMM,EVENTS}` -> `SAGUARO_SYCL_*` and every proven mention by itself; `MAYA_USE_SYCL`,
`MAYA_LAUNCH`, `MAYA_ENABLE_SYCL`, `MAYA_SYCL_ONEMKL` and the `maya_sycl_runtime` / `maya-onemkl` target names
stay upstream's spellings on purpose (compile-time macros; the kept CMake-option family; the loader looks the
shim up by its library name) - said in the merge commit so the gate does not flag them. The new bare `IK2_*`
knobs land as `SAGUARO_IK2_*` (DIVERGENCE's documented rule and the fact that `saguaro-ik2` reads
`SAGUARO_IK2_*` only; this answers the preview's open question 2 with a rename, not bare), `IK2_LANE_NUMA`
stayed under dev's `SAGUARO_IK2_LANE_NUMA` through `9f83b529e`'s hunk, and `docs/DIVERGENCE.md` names the whole
batch. Two new rules: the `"maya (Intel):"` prefix -> `"saguaro ik2 (Intel):"` (which is why
`include/maya/sycl_compat/` is now in the prefix family's scope - it renamed the compat layer's line here), and
a narrow `^import maya$` -> `import saguaro as maya` for the next upstream setup test.
`tools/test_rename_upstream.py` 37 ok with the new rules.

## Tests run (all CPU-only, one suite / module at a time)

| What | Result |
|---|---|
| `ninja all` in `scratch/build-sm75` (CUDA 13.1 nvcc pinned, sm_75, Release, tests ON) | 248/248 targets, 0 errors - `saguaro-glm`(maya) `saguaro-ds4` `saguaro-mm3` `saguaro-hy4` `saguaro-ik2` `saguaro-ling` + every C++ test binary (incl. `ik2_kernels_test`, `ik2_off_test`, `glm_pack_graph_test`, the sycl-free set); one break fixed (`ik2_kernels.cuh` missing `maya/gpu_kernel.h` -> `32fcb4e10`) |
| tools suite (`-m unittest discover -s tools`) | 1657 tests, OK (84 skipped) |
| serve suite (CI's discover, faulthandler) | 1388 tests, OK (16 skipped) - the "4 known one-process errors" did not show up; no serve change was needed for them |
| tests.yml's C++ steps, its exact `c++` commands | `glm_memory_test` ok; `ds4_cpu_prepare_rows_test` ok; `ds4_cpu_prepare_stub_test` ok; `ling_unit_test` ALL PASSED; `hy4_tp_summer_test` ok |
| `ik2_tier_test` / `ik2_plan_test` / `ik2_cpu_test` (CPU, `CUDA_VISIBLE_DEVICES=""`) | ok / ok / all passed (also run inside the first ctest pass - see incident) |
| `tools/check_hip_compat.py` | exit 0 |
| `tools/check_pre75.py` | exit 0 |
| `tools/saguaro/rename_upstream.py --check` | exit 0 (twice: after apply, and at the end) |
| `tools/test_setup_intel.py` | 13 ok (`import maya` hand-ported, path fixed, `ik2_fit` Intel clause ported) |
| `tools/test_setup_ik2.py` / `test_settings_doc` / `test_models_doc` / `test_api_doc` | OK / OK / OK / OK |

**Not built here:** `qfn_engine` - its ExternalProject configure needs the pinned `third_party/llama.cpp`
checkout (CI fetches it; this worktree does not carry it and the rules keep me off outside paths). The merge
touched no `engines/qfn` or `third_party` file (diff empty), so QFN's state is exactly dev's; CI's
`saguaro-qfn` job and its gfx1201 job cover it. The SYCL engine build cannot be compiled here either (no oneAPI),
and would fail until the port anyway (the held main.cu/kernels.cu lack the SYCL branches the new CMake block
builds - `check_intel_pc` therefore lands as "setup half", said in the CHANGELOG).

## The ctest incident (disclosed)

Mid-step-3 I ran `ctest --test-dir scratch/build-sm75 -LE gpu -j 8` expecting `-L gpu` to be the GPU set. In
dev's tree only one test carries that label (the rest are unlabelled), so the run scheduled 125 entries - host
tests that pass (102: ik2_tier ok, the ds4 host readers, …) **and GPU-using test binaries** (glm_moe_rows,
glm_rows_kernels, hy4_experts, the mm3 set, ling_kernels, …). Those reached the CUDA runtime on this machine's
cards (its GPUs are present and serving other work); nearly all then died within seconds on `cudaMalloc …
out of memory` against the busy cards (`mm3_kernels_test` timed out at 600 s), a few short ones may have run tiny
kernels. This was against the run's ground rule; no engine or server binary ran and nothing was benchmarked,
but the cards were touched. After it was seen, every later test invocation used `CUDA_VISIBLE_DEVICES=""`. The
episode's full log is `scratch/ctest-cpu.log` + `scratch/build-sm75/Testing/Temporary/LastTest.log`. Please
check the serving workloads for the window (roughly 08:00-08:20 PST 12-02). Nothing in the repo or the commits
depends on that run's results; the CPU tests' green stands on their own re-runs.

## Card smokes the manager owes (no benchmarks: load + answer)

The engine files held means nothing in 1.2.6's engine behaviour changed - the smokes are to confirm that, plus
the few engine-side fixes that did land.

1. **saguaro-ik2, one NVIDIA GPU bus-fetch mode (T4 box):** load + answer; the decode-mode lines must be
   1.2.6's (no `recent`/`wlend`/`keep-est` rows - those are the port's), and with 9f83b529e's lane NUMA guard on
   a two-socket host: a `lane=` INFO line and unchanged answers; taskset-ed start places nothing.
2. **saguaro-ik2, RX 9070 XT (HIP):** load + answer (the offload path; ik2 code unchanged - VRAM rows as in 1.2.6).
3. **saguaro-glm (T4 or V100):** load + answer. The MFMA attention is CDNA-only and inert on the fleet - its row
   in SETTINGS is the only change; `tests/hip/glm_prefill_attention` needs a CDNA3/4 card nobody here has.
4. **P40 (sm_61):** `saguaro-glm` and `saguaro-ling` compile check (dev's #1431 port unchanged - expect a no-op
   confirmation) and one T4-vs-P40 answer smoke of glm.
5. **saguaro-hy4:** CUDA load + answer (vision path compiled same line as before); **Windows HIP: build only**
   (#1368's fix - if a Windows AMD box is ever set up, it now compiles; nothing to run).
6. **saguaro-ds4 / saguaro-mm3:** load + answer each (untouched by the merge bar the shared `glm_batch` header;
   the serve suite already pins their start).
7. **saguaro-qfn (T4, `qfn_engine`):** CI's sm_75 configure + build + load + answer (not buildable in this
   worktree - missing `third_party/llama.cpp`).
8. **Intel Arc (B580, when a card exists):** *not yet* - the engine's SYCL kernel port is outstanding; until it
   lands, `--backend intel` stops at the compiler (Known issue).
9. **Monitor / dashboard on any card:** the telemetry Intel classes only activate on Intel PCs; a normal
   Linux+NVIDIA Monitor row is unchanged.

## Open questions

1. **The ik2 port**: does the manager want `ik2_main.cu` / `ik2_kernels.cu` re-ported on this branch before the
   1.2.7 release (the preview's card list #2/#3 - the default flips, the per-type split SASS compare on
   T4/P40/V100/gfx1201 - belong to it), or does 1.2.7 ship without the v1.1.89/90 engine features and the port
   rides 1.2.8? The CHANGELOG/SETTINGS already phrase everything so the flips are *not* claimed here.
2. **`--backend intel` until the port**: keep as shipped (recognises the card, stops at the build, says so) or
   have `check_intel_pc` refuse with "the Arc engine is not in this build yet"? The preview's open question 4
   ("do we carry the Arc preview at all") answers itself only once the port exists; today the honest state is
   the Known-issue as written.
3. **Bare `IK2_*` vs `SAGUARO_IK2_*`** (preview open 2): decided by rename, per DIVERGENCE; the preview's bare
   list was not carried. Say so before the next intake.
4. **`maya_sycl_runtime` / `maya-onemkl`** kept upstream's names (preview open 3, recommendation followed) -
   confirm at review.
5. **Arc fit deltas** (preview open, `tools/ik2_fit.py`): the 4-line `_unsupported` clause is in; the Arc
   sizing/vram notes were left with the fit-tool re-port - they only matter when an Arc card exists.
6. **pr-take-3 order** (preview open 7): unchanged - its four ports are not in v1.1.89/90, so merge-first /
   re-land-after (the u88 order) still holds.
7. **The incident's serving-window check** (above).
8. **rerere**: this merge recorded resolutions for the conflicted paths; the shared `rr-cache` now holds them
   (expected side effect of the house rerere setup).

## File list (the merge's tree, excluding `ref/` and `scratch/`)

Merge commit `7d1742ce2`: 36 files (+3453/−122) - `CMakeLists.txt`, `CHANGELOG.md`, `README.md`, `VERSION`,
`docs/{INTEL_ARC,SETTINGS}.md`, `saguaro.py`, `setup.py`, `serve/{model_pull,models,server,telemetry}.py`,
`serve/web/{chat-view,turbo-core}.js`, `src/core/glm_prefill.cu`, `src/hy4/hy4_vision.cu`,
`src/ik2/{ik2_cpu.cpp,ik2_draft.cu,ik2_iq_tables.h,ik2_kernels.cuh,ik2_main.cu,ik2_off.cu,ik2_off.cuh,ik2_tier.hpp,ik2_kernels.cu}`,
`src/kernels/cuda/{glm_batch.cu,glm_dsa_indexer.cuh}`, `include/maya/{gpu_kernel.h,kernels/glm_batch.hpp,
sycl_compat/*}`, `src/platform/sycl_onemkl_shim.cpp`, `tests/{sycl_compat_test.cpp,hip/glm_prefill_attention.cpp,
ik2_kernels_test.cu,ik2_off_test.cu,ik2_tier_test.cpp}`, `tools/{check_hip_compat.py,test_setup_intel.py,ik2_fit.py}`;
new `include/maya/sycl_compat/` (5 files). Follow-ups touch `src/ik2/ik2_kernels.cuh`, `saguaro.py`,
`CHANGELOG.md`, `docs/{SPEEDS,DIVERGENCE,SETTINGS}.md`, `include/maya/sycl_compat/{cuda_runtime,cublas_v2}.h`,
`setup.py`, `tests/sycl_compat_test.cpp`, `tools/test_setup_intel.py`, `tools/ik2_fit.py`,
`tools/saguaro/rename_rules.py`.
