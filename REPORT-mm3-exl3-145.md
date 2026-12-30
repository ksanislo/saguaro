# REPORT-mm3-exl3-145

MiniMax's own EXL3 device kernels and dense GEMV are gone: one source for all
families. Plan `PLAN-mm3-exl3-145.md`, base `quant-kernels-one-145`
(`f887960a1c`). Rules `ref/RULES.md`; goal `ref/PORTS.md`; map
`ref/MAP-mm3.md` §3 step 1 (and §2.1). No GPU of any kind was used: every gate
below is a compile, a syntax pass, a CPU test, or a static check. The device
parity runs are owed to the manager and are listed at the end.

## Verdict

All four plan steps are done, one commit each. The two duplicate kernel families
MiniMax carried — `src/mm3/mm3_exl3.cu`/`.hpp` (3,258 lines) and
`src/mm3/mm3_gv.cu`/`.cuh` (528 lines), 3,786 lines in all — are deleted; their
jobs now run on the shared `src/kernels/cuda/exl3.cu` + `exl3_legacy.cu` (the
same two files `maya_kernels` compiles for GLM) and the shared `iq` source. The
glue that lived inside `mm3_exl3.cu` (the GGUF `kFmtGG` hand-off dispatch, the
`act` selection, the WM70 token path) moved to call sites in the ds4 engine's
shape — not as a wrapper around the old code and not as a second copy
(plan line 8). GLM's `exl3` parity test (`tests/exl3_test.cu`) is unchanged.

Every step-4 gate is green on the no-GPU surface: HIP `-fsyntax-only` is 757/757
clean for gfx1201 through a freshly regenerated database (the stale `mm3_exl3.cu`/
`mm3_gv.cu` entries gone, `exl3.cu`/`exl3_legacy.cu` now compiled by both
`maya_kernels` and `mm3_engine`); the old program (`maya-mm3`) and `saguaro-model`
both build at CUDA arch 75 rc 0; the CPU build is rc 0 and ctest is 289/290 (the
13 non-passes — 12 `EXCLUDE_FROM_ALL` programs CI builds by name, and
`host_e2e_py` in untouched `serve/` code — are triaged below as pre-existing and
outside this plan, and every mm3 CPU test passes); `check_env_ban`, the settings
doc and the env-switch table are clean but for the one pre-existing base red. The
device parity runs — T4 decode against today's, GLM `exl3_test` parity, the
`act = 1` swigluoai bits, the WM70 token path — need a card and are listed at the
end as owed.

## Old lines before/after (plan line 10)

Measured as tracked source lines per directory at the base (`f887960a1c`) and at
HEAD, plus the per-commit git stat:

| directory | base | HEAD | delta |
|---|---|---|---|
| `src/mm3` | 26,337 | 22,530 | **-3,807** |
| `src/kernels` | 61,269 | 61,350 | +81 |
| `include/saguaro/kernels` | 8,529 | 8,538 | +9 |

The old duplicate kernels left `src/mm3` (-3,807); the shared source that
absorbed them grew by +81 +9 (step 1's `act`/`swigluoai`/WM70 in the shared
`exl3`). Deleted files (line counts at the base):

| file | lines |
|---|---|
| `src/mm3/mm3_exl3.cu` | 3,016 |
| `src/mm3/mm3_exl3.hpp` | 242 |
| `src/mm3/mm3_gv.cu` | 479 |
| `src/mm3/mm3_gv.cuh` | 49 |
| **total** | **3,786** |

Per-commit stat:

| step | commit | files | + | − | what went |
|---|---|---|---|---|---|
| 1 | `5960624ee1` | 2 | 115 | 25 | shared `exl3.hpp`/`exl3.cu` gain `act`, `swiglu_oai`, WM70 token path |
| 2 | `cf2262a5d8` | 3 | 3 | 136 | `mm3::gg::mv` loses the `mm3_gv` fast path; `q8s`/`Scratch ms` dead code out |
| 3 (clean half) | `4d293eef23` | 2 | 0 | 528 | `git rm` the orphaned `mm3_gv.cu`/`.cuh` |
| 3 (exl3 half) | `5c9195e7de` | 16 | 154 | 3,386 | `git rm` `mm3_exl3.cu`/`.hpp` (3,258); rewire every caller to `maya::kernels::exl3` |
| 4 | (this commit) | 1 | 0 | 3 | `config/names.csv`: the 3 orphaned `SAGUARO_MM3_EXL3_*`/`_GV` rows out |

## What each step did

**Step 1 — `5960624ee1`.** The shared `exl3` source gains MiniMax's `swigluoai`
as a picked activation and the WM70 token path behind one build flag, both off
for every other family until measured. `kSwigluAlpha = 1.702f` (MiniMax-M3.1-Flash's
`swiglu_alpha`); `MoeArgs`/`WinArgs`/`SetArgs` gain `int act = 0` (0 the clamped
swiglu every family uses today, 1 MiniMax's `swigluoai`); `swiglu_oai` is the
clamp the shared swiglu already applies then
`__fmul_rn(__fdiv_rn(gv, 1+exp(-alpha*gv)), uv+1)`, term for term
`mm3_exl3.cu`'s `swiglu_rows_kernel` body; all 11 swiglu call sites pass `a.act`,
so `act = 0` is every family's bits unchanged. `EXL3_WM70_TOKENS` (the engine's
define; MiniMax's pack picks it in step 3) brings the WM70 tiles the prompt path's
`EXL3_WMMA_V70` branch already proves, for sm_70/75 only (`!MAYA_USE_HIP`,
`__CUDA_ARCH__` 700-799); under the flag `EXL3_LEGACY`/`EXL3_LEGACY_MOE` are no-ops
and `use_legacy()` says false on every GPU, so v1.1.8's kernels are not built into
MiniMax's pack. Verified without a GPU: CUDA arch-75 build of `maya_kernels` +
`exl3_test` rc 0; a single-TU `-DEXL3_WM70_TOKENS` arch-75 compile of `exl3.cu`
rc 0; HIP `-fsyntax-only` rc 0 for gfx1201 with the 15 warning categories
byte-identical to the base; `maya-mm3`/`mm3_exl3_test`/`mm3_gguf_test` rc 0.

**Step 2 — `cf2262a5d8`.** MiniMax's dense GEMVs come from the shared `iq` source.
`mm3::gg::mv` loses `mm3_gv`'s fast path and every job goes to `iq::mv`, the rows
it already carried for everything `mm3_gv` did not cover. `mm3_gv` was a duplicate
of `ds4_iq`'s `mv` by construction (same decode, `sub_dot`, butterfly; differing
only in how weights are read), so the swap is a source unification, not new
arithmetic. The rounding is the same `q`/`d` either way and `iq::mv` computes the
activation sums in its own kernel, so a job `mm3_gv` covered gets bit-identical
output and one it did not cover already took `iq::mv`. `q8s_kernel`/`q8s` and the
`Scratch ms` field are removed as dead. `mm3_gguf_test` is re-pointed
(`test_gv`, `q8s_ref_kernel` out; `test_dense` now exercises the `iq::mv` path).
**Cost, card run owed:** `mm3_gv` read Q4_K/Q5_K weights with 16-byte uint4 loads,
staged them through shared memory and prefetched, where `iq::mv`'s Q4_K path reads
with `ld4`; adopting `mm3_gv`'s reads into the shared source is a cross-family
change this plan does not call for, left as a future measured task. Verified: CUDA
arch-75 build of `maya-mm3`/`mm3_exl3_test`/`mm3_gguf_test` rc 0; HIP
`-fsyntax-only` of `mm3_gguf.cu` rc 0 (only the 2 pre-existing
nodiscard-on-`cudaGetLastError` warnings).

**Step 3 — `4d293eef23` (clean half) + `5c9195e7de` (exl3 half).** Delete
`mm3_exl3.cu`/`.hpp` and `mm3_gv.cu`/`.cuh`. The clean half `git rm`s the
orphaned `mm3_gv.cu`/`.cuh` (no consumers left after step 2). The exl3 half
deletes `mm3_exl3.cu` (3,016) + `mm3_exl3.hpp` (242) and rewires `mm3_engine`,
`mm3_exl3_test` and `mm3_gguf_test` to compile the shared `exl3.cu` +
`exl3_legacy.cu` and to call the shared namespace `maya::kernels::exl3`
(`x3 = maya::kernels::exl3`). The GGUF `kFmtGG` hand-off dispatch that lived in
`mm3_exl3.cu` moves to per-call `fmt` ternaries at the call sites (the
`ds4_model.cu`'s shape), the mm3 callers set `act = 1` on `MoeArgs`/`WinArgs`/
`SetArgs` (the shared structs default to 0), and mm3's pack defines
`EXL3_WM70_TOKENS` so the shared file keeps the tensor-core decode on T4/V100
instead of falling back to `exl3_legacy`. `_mm3_nv_sources` now lists
`src/kernels/cuda/exl3.cu src/kernels/cuda/exl3_legacy.cu`; `EXL3_WM70_TOKENS`
joins `MAYA_DS4_IQ_ONLY` on `mm3_engine`, `mm3_exl3_test`, `mm3_gguf_test`.
Where the glue lives is the coordination the map books as its own open question
(`MAP-mm3.md:164-166`), not something guessed at without a card. Verified: CUDA
arch-75 reconfigure + build of `maya-mm3`/`mm3_exl3_test`/`mm3_gguf_test` rc 0
(`scratch/build-step3.log`); `nm libmm3_engine.a` shows no `blas_enable`/
`blas_wanted`/`hbounds` symbols; the shared `exl3.cu`/`exl3.hpp`/`exl3_legacy.cu`
are not in the changeset (GLM's `exl3_test` parity untouched).

**Step 4 — this commit.** The gates below; no GPU use of any kind.

## Step 4 gate results (plan line 7)

- **HIP syntax of every changed file — rc 0.** `tools/hip_syntax_check.py`
  re-configures from the current CMakeLists (wiping the stale database) and runs
  `-fsyntax-only` per entry with the exact recorded flags: **757 of 757 entries
  clean for gfx1201** (app 2, engines/qfn 284, ggml 56, models/ 92, runtime/ 35,
  scratch 6, src/ 203, tests/ 77, tools/ 2), zero errors and zero warnings
  (`scratch/hip-step4.log`). The fresh database confirms step 3 is reflected:
  `mm3_exl3.cu` = 0 and `mm3_gv.cu` = 0 (the stale entries are gone), and
  `exl3.cu` = 2 / `exl3_legacy.cu` = 2 (now compiled by both `maya_kernels` and
  `mm3_engine`). Every changed file is reached: `mm3_model.cu`, `mm3_tp.cu`,
  `mm3_dspark.cu`, `mm3_gguf.cu`, `mm3_kernels.cu` ×2, `iq.cu` ×6, `exl3.cu` ×2,
  `exl3_legacy.cu` ×2.
- **CUDA build of the old program (arch 75) — rc 0** (step 3: `maya-mm3`,
  `mm3_exl3_test`, `mm3_gguf_test`, `scratch/build-step3.log`).
- **CUDA build of `saguaro-model` (arch 75) — rc 0.** The standard model-host
  build (NemoChonk + Glimmer + QFN, `SAGUARO_HOST_*` off — the config CI builds,
  windows.yml:254/353): 117/117 tasks, `scratch/build-cuda/saguaro-model` is a
  90 MB ELF executable, **0 errors**, 7 warning lines all pre-existing in untouched
  code (`engine_server.cpp:52` unused-function, `moe_cpu_lane.cpp:263/267`
  -Wcomment, `store.cpp:1441` unused-parameter). `maya_kernels` — which compiles the
  shared `exl3.cu` — was already built and cached at arch 75 (`libmaya_kernels.a`,
  `exl3.cu.o` at 08:30), so this build linked it rather than recompiling it; the
  shared `exl3.cu`'s arch-75 compile is verified by four objects in
  `scratch/build-cuda`: `maya_kernels` plus the three mm3 targets (`mm3_engine`,
  `mm3_exl3_test`, `mm3_gguf_test`, step 3). The binary was not run — no GPU use of
  any kind.
- **CPU build + ctest — rc 0; 289 of 290 pass.** CPU-only configure
  (`MAYA_ENABLE_CUDA=OFF MAYA_ENABLE_HIP=OFF MAYA_BUILD_TESTS=ON`, ggml from the
  pinned toolchain checkout, `MAYA_GGML_DIR` so nothing re-fetches) built [100%]
  with **0 errors** (`scratch/build-cpu-step4.log`). `ctest` run sequentially (one
  test at a time): 290 registered — **277 Passed, 12 "Not Run", 1 "Failed"**
  (96%, `scratch/ctest-step4.log`). The two non-pass sets are both unrelated to
  this plan and are triaged below; **every mm3 CPU test passes** (`mm3_spec_test`,
  `mm3_stages_test`, `mm3_serve_wire_test`, …), the direct evidence the unification
  did not break the CPU lane.

### ctest triage — the 13 non-passes are all outside this plan

- **12 "Not Run" are `EXCLUDE_FROM_ALL` by design.** `ds4_engram_reader_test`,
  `ds4_multi_attn_plan_test`, `ds4_prompt_mem_test`, `ds4_cpu_prepare_rows_test`,
  `ds4_cpu_prepare_stub_test`, `hipblaslt_table_list_test`, `env_report_test`,
  `env_switch_test`, `idle_gate_test`, `glm_live_pf_test`, `granule_arena_test`,
  `granule_arena_lock_test` — each is `add_executable(... EXCLUDE_FROM_ALL ...)`
  (CMakeLists.txt:1173/1204/1212/1219/1237/1251/1262/…) with a matching
  `add_test`, so ctest lists it but the default `all` target does not build it. CI
  builds them by name (tests.yml:168: *"the eleven EXCLUDE_FROM_ALL test programs
  are not in `all`; built by name"*). My CMakeLists.txt diff is mm3-scoped only
  (`_mm3_gguf_sources`, `_mm3_nv_sources`, `EXL3_WM70_TOKENS` on the three mm3
  targets, the two mm3 test source lists, one comment) and names none of them. Built
  those 12 by name (rc 0) and re-ran: **12/12 Passed**
  (`scratch/ctest-excluded.log`). That closes the suite at **289/290**.
- **1 "Failed" is `host_e2e_py`, a serve-side test of code this plan never touched.**
  The failing subtest is `HostPicturesTest.test_a_host_that_ends_before_its_hello_
  says_why` (serve/test_model_host.py:1159): a pure-Python check of
  `serve/model_host.py` that writes a fake `#!/bin/sh` host echoing "Segmentation
  fault" and `exit 139`, then asserts the engine's `exception.lines ==
  ["Segmentation fault"]`; it got `[]` (`AssertionError: Lists differ:
  [] != ['Segmentation fault']`). It runs no binary and no source this plan
  changed. The changeset (base..HEAD, 20 files) touches **no `serve/` and no
  `app/` file** (`git diff --name-only` is empty for both), so the test and the code
  under it are byte-identical to the base and this cannot be a regression from the
  unification; it reproduces identically on a re-run (76 subtests: 45 pass, 30
  skip, 1 fail — consistent, not flaky), so it is a pre-existing/environmental
  failure in the host's stderr-line capture for a segfault exit, flagged for the
  manager, not this plan.
- **`tools/check_env_ban.py` — rc 1, the one pre-existing base red.**
  `tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR`, already recorded as base-red
  in the quant-kernels review (`f887960a1c`); a file this plan does not touch.
- **Settings docs regenerated — current.** `tools/gen_settings_doc.py --check`
  rc 0 and `tools/gen_env_switch_table.py --check` rc 0: both generated docs match
  the tree, nothing to regenerate.
- **`config/names.csv` — 3 orphaned rows removed.** Step 3 deleted the last readers
  of `SAGUARO_MM3_EXL3_BLAS_ROWS`, `SAGUARO_MM3_EXL3_WM70` and `SAGUARO_MM3_GV`,
  orphaning their `names.csv` rows (2,442 → 2,439 lines, the three reads all in
  the deleted `mm3_exl3.cu`/`mm3_gv.cu`); `tools/names_check.py --check` now reports
  **0 "reads it nowhere"**. A tree-wide grep finds no stale reference to any of
  the three outside `scratch/` and this report. The remaining `names_check` rc 1
  (63 problems) is entirely pre-existing batch lag on files this plan does not
  touch — "the CSV lacks it" for names the tree reads (`ds4_pack.hpp`,
  `glm_host.cu`, `qfn_shared_experts.cpp`, `mm3_spec.hpp:159/210/220`, …) and
  "unclassified occurrence" new read shapes (`glm_pack.hpp`, `hy4_spec_test.cpp`,
  `saguaro.py`, …); several trace to the quant-kernels base, which updated
  `config/env_reads_allow.txt` but not `names.csv`. A full
  `tools/names_scan.py --csv` regeneration is the maintainers' batch job (it would
  add ~60 names across unrelated families) and is out of this plan's scope; the
  registry is not a CI gate.

## Behaviour differences and findings

1. **EXL3 cuBLAS FP16 prompt path dropped.** `mm3_exl3.cu` carried a cuBLAS FP16
   prompt path (`BlasCtx`, `gemm16`, `blas_rows_mat`, `blas_enable`/`blas_bytes`/
   `blas_wanted`, the `SetArgs::hbounds`/`x16` wiring) for the busy matrices before
   sm_80. The shared `exl3` has no blas API (its `Mat` sends a GGUF matrix "to its
   own kernels, never to these", `exl3.hpp:48`), so that path is gone for the EXL3
   pack. The GGUF path keeps `mm3::gg::gemm_rows`' cuBLAS. Card run owed: no
   regression on the pre-sm_80 prompt path (T4/V100).
2. **`MM3_EXL3_WM70` runtime A/B toggle lost.** WM70 is now compile-time only
   (`EXL3_WM70_TOKENS`); the runtime environment toggle that could A/B it is gone.
3. **`win_wait_kernel` 120 s give-up lost.** mm3's `wait_timeouts` aggregated a
   120 s give-up (`g_win_timeouts`) that the shared `win_wait_kernel` does not
   carry; the stale comment was repointed, not the behaviour preserved.
4. **Step 2's Q4_K-wide/staging/prefetch reads not adopted** into the shared `iq`
   (cross-family change; future measured task — see step 2).
5. **Double-`exl3` coordination.** `saguaro-model` always links `nemochonk_model`
   and `glimmer_model` (CMakeLists.txt:3962), and under CUDA both PUBLIC/INTERFACE
   link `maya_kernels` (nemochonk:141, glimmer:30/52), which compiles `exl3.cu`.
   With `SAGUARO_HOST_MM3=ON`, `mm3_engine` now also compiles `exl3.cu`, so that
   one binary would carry two copies of `maya::kernels::exl3`. The standard
   `saguaro-model` build (NemoChonk + Glimmer + QFN, `SAGUARO_HOST_MM3` off — what
   CI builds, windows.yml:254/353, and what `build_stamp.py:59`,
   `check_posix_guards.py:5`, `maya_quants.py:388` all describe) is unaffected, and
   the ds4+mm3 pair is likewise a non-standard host combination. This is the merge
   `MAP-mm3.md:164-166` books as coordination, not duplication; it must be resolved
   before any host build enables mm3 beside a `maya_kernels` consumer.
6. **`mm3_kv_fmt.hpp:15-17`** still self-containedly defines
   `maya::mm3::exl3::kSwigluAlpha` (a distinct symbol from the shared
   `maya::kernels::exl3::kSwigluAlpha`), checked by `mm3_geo.hpp:65`; intentionally
   left unchanged.

## Card runs owed to the manager (plan line 10)

No GPU of any kind was run here. These are the device runs the unification owes:

1. **T4 decode against today's** — the headline parity/perf run for the unified
   source on the T4 (sm_75) decode path.
2. **GLM parity** — `tests/exl3_test.cu` (unchanged) must pass; the shared
   `exl3.cu` it exercises changed in step 1 (`act`/`swigluoai`/WM70), and GLM uses
   it through `maya_kernels`.
3. **`act = 1` swigluoai bits** — `mm3_exl3_test` / `mm3_gguf_test` parity for the
   new activation path (the routed experts' swigluoai).
4. **WM70 token path** — the sm_70/75 tensor-core decode (T4/V100) the shared file
   now carries under `EXL3_WM70_TOKENS`, instead of the `exl3_legacy` fallback
   (its own note measures the 4.9 → 4.4 tok/s V100 regression, `exl3.cu:20-21`).
5. **Dropped EXL3 cuBLAS FP16 prompt path** — no regression on the pre-sm_80 prompt
   path now that the EXL3 pack has no blas route.
6. **Step 2's dense GEMV reads** — `mm3_gguf_test`'s `test_dense` over the
   `iq::mv` path, and T4 decode, to measure the uint4-load/staging/prefetch delta
   against today's `mm3_gv` reads.
7. **`MM3_EXL3_WM70` runtime toggle** and the **`win_wait_kernel` give-up** — if
   either behaviour is still wanted, it must be reintroduced deliberately.
8. **Double-`exl3` coordination** — resolve before any host build enables mm3
   beside a `maya_kernels` consumer (ds4, glimmer, nemochonk).

## Pre-existing items (not from this plan)

- `tools/check_env_ban.py`'s one hit (`small_ram.py:677`), base-red since the
  quant-kernels review.
- `tools/names_check.py --check`'s 63 problems (batch lag on untouched families).
- Build warnings, all proven pre-existing via `git diff`: `#177-D ×42` in the
  shared `exl3.cu` (`WmmaSmem::kUnion`/`block_out_r`/`wmma_rows`/`wmma_shape` —
  `maya_kernels` emits the same set, now compiled into three mm3 targets);
  `#128-D ×8` (`mm3_kernels.cu:1064/1213`); `#225-D ×2` (`mm3_tp.cu:1342`);
  `#3012-D ×8` (`mm3_os.hpp`); plus `weights.cpp:144` -Wformat, `glm_fast.cu:6873`
  #549-D, the CMake `FetchContent_Populate` deprecation, and the HIP 15 warning
  categories byte-identical to the base.