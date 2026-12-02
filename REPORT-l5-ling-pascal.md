# REPORT - L5 (1.2.7): Ling on Pascal (sm_6x) - saguaro-ling compiles for the P40

Branch `saguaro/q1-l5-ling-pascal`, base `5aca8d37d`. Three parts, one commit each; no GPU was run and nothing
outside the worktree was touched. The manager's sm_61 build (CUDA 12) and the P40 smoke close the plan (§5).

## 1. What changed

**Part 1 - f5d46e50c - guard every sm_70+ construct saguaro-ling compiles** (`src/hy4/hy4_kernels.cu`, the
saguaro-ling block comment in `CMakeLists.txt`). The 12-02 P40 build failed on exactly two sites, both in
`src/hy4/hy4_kernels.cu`; each site and its fallback, as the plan asks:

| # | site | guard | fallback on sm_6x |
| - | ---- | ----- | ----------------- |
| 1 | `attn_tc_kernel` WMMA body (`src/hy4/hy4_kernels.cu:1396-1532`, `namespace wm = nvcuda::wmma` at 1396 - the build's 84 errors) | `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700` -> `__trap();` `#else` the wmma body (the `src/ds4/ds4_gguf.cu:1011` `mx_set_tc_kernel` shape: the kernel exists in every device pass so the host pass's instantiations stay identical) | never launched: `attn_tc_on()` wants `cudaDevAttrComputeCapabilityMajor >= 7`, so `attention()` dispatches `attn2_kernel` - the FP32 CUDA-cores sums (`HY4_ATTN_TC=0`'s own path) |
| 2 | `attn_flash_kernel` WMMA body (`src/hy4/hy4_kernels.cu:1555-1725`) | same trap | never launched: `attn_flash()` wants major >= 7 and returns false there - the prompt path runs its two GEMMs + softmax (`src/hy4/hy4_model.cu:6626/6784/6826` take the `!k::attn_flash(...)` branch) |
| 3 | `wait_for()` `__nanosleep(64)` (`src/hy4/hy4_kernels.cu:3972`, the TP mailbox wait) | `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700` (the `src/ik2/ik2_off.cu:707` / `ik2_kernels.cu:8102` form; HIP keeps its sleep through hip_compat's `__nanosleep` mapping) | a plain spin below Volta; the timeout still counts on `%globaltimer`, which Pascal has |
| 4 | `__match_any_sync` in `src/kernels/cuda/glm_dsa_indexer.cuh:447` | already fixed before this branch (9917010d7 / 9f8758448): shuffle-emulated mask for `__CUDA_ARCH__ < 700` | (named only for the full list the P40 build met) |

Everything else in the target's compile closure was already clean, verified by reading each file under a
`__CUDA_ARCH__ = 610` world (`scratch/scan_ling_pre75.py`, scratch-only helper around `tools/check_pre75.py`):
`src/ling/ling_kernels.cu` keeps its wmma bodies behind `#if __CUDA_ARCH__ >= 700` with an empty `#else` and gates
launches on `cc_maj >= 7/8` (`mla_dec_wmma_tile_ok` -> glmd::mla_dec on Pascal), `src/ds4/ds4_iq.cu` has its pre-700
branch at 1239, `glmd_arch.cuh` (GLMD_WMMA / MAYA_GRID_CONSTANT), `glm_fast.cu` (6832: guarded `__nanosleep`),
`glmd_batch.cu`, `exl3.cu`, `iq_kernels.cu`, `verify_kernels.cu`, `glm_batch.cu` and the whole linked
`maya_kernels` / `maya_kernels_cpu` read clean; no raw `__grid_constant__` / cooperative-groups / PTX outside the
checked patterns; the reachable `.hpp` headers are HIP-guarded (`rdna_wmma.hpp`) or host prototypes whose names only
contain "wmma".

**Part 2 - 8d247fbd5 - `tools/check_pre75.py` extended**: the scan set gains the saguaro-ling tier - `saguaro-ling`
plus its CUDA tests `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`, read off the root
CMakeLists.txt with the libraries they link - under a new `WORLD_LING` (`__CUDA_ARCH__=610` + the targets'
`MAYA_DS4_IQ_ONLY` / `DS4_IQ_MIN_FORMS` / `MAYA_LING_SWIGLU`). `cuda_files()` now keeps a *list* of worlds per file
(a file two tiers compile is read under each; offenders still reported once per `file:line:name`). Scanned set:
86 files before, **152** now, all clean.

**Part 3 - d4348a340 - gate lifted + docs**: `tools/ling_fit.py` `MIN_CC = 70 -> 61` (6.1 second class on, 6.0 -
no DP4A - refused; the comment names the guards and the checker as the build gate), the refusal and Metal one-liners
say the L3 wording again; `tools/test_check_pre75.py` grows with part 2 (a ling-shaped target in the fixture: the
trap shape stays clear and a `MAYA_LING_SWIGLU`-guarded sleep is an offender; the hy4 trap guard pinned as
load-bearing - strip it and `wmma` must come back; the six ling target/test sources pinned into the scan);
`tools/test_ling_fit.py` accepts cc 6.1 and still refuses 6.0 / 5.2; `docs/LING.md` and the `docs/MODELS.md` Ling
row read Tesla P40 / GTX 10 and newer, second class, again; `CHANGELOG.md` gains the Pascal bullet and the known-issue
line now names AMD only.

## 2. Files

`src/hy4/hy4_kernels.cu`, `CMakeLists.txt` | `tools/check_pre75.py` | `tools/test_check_pre75.py`,
`tools/ling_fit.py`, `tools/test_ling_fit.py`, `docs/LING.md`, `docs/MODELS.md`, `CHANGELOG.md`.
`serve/qfn_engine.py` untouched (nothing re-extracted); no other file changed.

## 3. Runs (all CPU-only, one module at a time, nvcc 13.1 + /opt/llm/saguaro venv)

| run | result |
| --- | ------ |
| `tools/check_pre75.py` | rc=0 - "152 CUDA source(s) ... every sm_70+ intrinsic sits in a guard" (was 86) |
| `python -m unittest tools.test_check_pre75` | 7 OK (5 existing + 2 new) |
| `python -m unittest tools.test_ling_fit` | 12 OK |
| `tools/check_hip_compat.py` | rc=0 (its own `_eval_if` SyntaxWarning is pre-existing - prints identically on the pristine base tree; left alone) |
| `python -m unittest tools.test_models_doc` | 6 OK |
| `python -m unittest tools.test_docs_new_engines` | 7 OK |
| `python -m unittest tools.test_settings_doc` | 5 OK |
| `python -m unittest serve.test_update` | 17 OK (pins CHANGELOG's top section to VERSION - why the bullet sits in the 1.2.6 draft, see OQ1) |
| `c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp` + run | ALL ling_unit_test PASSED (incl. the slot-order, restore-point, NUMA, direct-read suites) |
| `c++ ... -Isrc/ling tests/ling_mv_heads_test.cpp` + run | ALL ling_mv_heads_test PASSED |
| `c++ ... -DHY4_TP_HOST_ONLY tests/hy4_tp_summer_test.cpp src/hy4/hy4_tp.cpp` + run | PASS |
| `nvcc -c src/hy4/hy4_kernels.cu -arch=sm_75 -std=c++20` with the ling include dirs + `MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU` | rc=0 - host and sm_75 passes intact (only the file's pre-existing #177-D unused-constexpr warnings) |

`nvcc -arch=sm_70` is not possible with this box's CUDA 13.1 (CUDA 13 cut Pascal *and* Volta); sm_75 stands in for
the ">= 700" branch here and the real sm_61 compile is the manager's (OQ3).

## 4. Not run, on purpose

No GPU binary was started or listed: no engine, no ctest GPU suite, no nvidia-smi. No `git add -A`, no stash, no
sub-agents. scratch/ holds the throwaway helpers (`scan_ling_pre75.py`, the compiled test binaries, `hy4_kernels_sm75.o`).

## 5. The manager's card list (CUDA 12.x - CUDA 13 has no sm_61 - on the P40 box)

1. **The build**: full `cmake --build` with the arch list at 61 (or `61;...`): `saguaro-ling` must compile - it died
   on `hy4_kernels.cu` 12-02 after the `__match_any_sync` fix; `saguaro-hy4` and `saguaro-ds4` compile the same
   `hy4_kernels.cu` and must compile too; the three CUDA tests build for sm_61 as well.
2. **Ling setup + smoke on the P40**: `./setup.sh --model ling-3.2-air-maya-s` no longer refuses cc 6.1 - a short
   prompt answers; decode runs on `glmd::mla_dec` (no tensor cores) and the experts on the FP32 / DP4A rows; watch
   the log for a `saguaro hy4 kernel ...` fault (a `__trap()` firing would mean a runtime gate let a WMMA kernel
   reach the Pascal device - the gates say it cannot).
3. **The three CUDA tests on the sm_61 card** (they need a card by their CMake note): `ling_kernels_test`,
   `ling_mixed_gu_test`, `ling_mv_heads_parity_test`.
4. **Volta+ regression for the two touched WMMA kernels** (bodies unchanged, but the file moved): on a T4/V100 a
   `HY4_ATTN_TC=1` window decode and a `HY4_ATTN_FLASH=1` prompt read of saguaro-hy4 still take the tensor-core
   kernels (and the sm_75 tree builds, as M126's did).
5. **`--tp` on a Pascal pair, if it is ever run**: `wait_for` now spins plainly there - one look at the mailbox-wait
   timings (`g_wait_timeouts` stays 0) closes it; single-card runs do not touch that path.

## 6. Open questions

1. **CHANGELOG seat**: the bullet sits in the "Saguaro 1.2.6 (unreleased - draft)" section because
   `serve.test_update.test_version_file_is_the_changelog_s_release` pins the top `### Saguaro` section to VERSION
   (1.2.6-dev). The plan calls L5 a 1.2.7 change - if 1.2.6 ships without this branch, re-home the bullet into the
   1.2.7 draft at merge, the way e1/e2's were.
2. **`docs/release-notes-1.2.6.md`** (r9's 1.2.6 draft) still says "Ling is not offered on AMD or on Pascal yet";
   if the release carries this branch, drop the Pascal half of that known-issue line (out of the plan's named docs,
   so left for the release preparer).
3. **Volta (sm_70) is unverified here** - CUDA 13.1 on this PC cannot emit sm_70 either; the trap / `>= 700` split
   is identical for 61-vs-70 by construction, and the house's P40 box builds with CUDA 12 anyway.
4. **HIP + src/ling stays owed** (unchanged from L3): `tools/hip_syntax_check.py` for `src/ling` has never compiled;
   this plan's guard shapes do not change that (the `MAYA_RDNA_WMMA` bodies and the HIP `__nanosleep` mapping are as
   they were).
5. **Pascal `--tp` speed**: the plain spin replaces a 64 ns sleep; nobody runs Ling TP on a P40 today, so it is a
   watch-item, not a number.
