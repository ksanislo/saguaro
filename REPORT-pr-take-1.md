# PR-take-1: upstream #1335, #1256 and #1371's hy4_tp half into Saguaro dev (1.2.5-dev)

Per `PLAN-pr-take-1.md`, after the reviewed `ref/REPORT-pr-eval-upstream.md`. One commit per PR; the PR diffs
are kept in `scratch/prs/pr<n>.diff` (scratch is git-ignored, nothing else of the take lives there).

| Commit | PR | Files changed |
|---|---|---|
| `2e8c27a49` | #1335 | `src/program/generate.cpp` (+12) |
| `a17693f5d` | #1256 | `src/mm3/mm3_link.cuh` (+132/-3), `docs/SETTINGS.md`, `docs/INKLING2.md` |
| `78520a49a` | #1371 (hy4_tp half) | `src/hy4/hy4_tp.cpp` (+4/-2) |

## #1335 - glm: a reset drops the snapshot past the reused prefix

**Applied**: the PR's 12 lines as one insert in `prep_prompt` (src/program/generate.cpp:2059), right after
`ckpt_drop_past(reuse);` and before the THE TURN'S START block - `if (snap_tokens.size() > reuse)` clears
`snap_tokens` and `snap_in_slot`, so a snapshot reaching past the reused prefix cannot survive the reset and be
restored over cells a later prompt rewrote. The names are upstream's (our tree already had `snap_tokens` /
`snap_in_slot`).

**Adapted**: placed by hand - `git apply` fails (the hunk's 3rd context line is upstream's ablation block
`abl_flip`, which our generate.cpp does not carry), as the eval expected. The comment names `slot_put` only:
upstream also names `engine_put` (the glm-dsa NVMe prompt cache), which we do not carry - the comment says so and
cites #1335.

**What a card test must check** (4x T4 GLM, `--parallel`, `SAGUARO_GLM_MULTI_CKPTS=1`, slots on):
1. The leak: conversation B sends a *fresh prompt under the token path's minimum* (8 tokens one GPU, 32 split)
   and cancels before its snapshot saves (client disconnect - the `serve/test_lost_read.py` path); conversation A,
   idle since, then sends its next message. A must continue *its own* context. Pre-fix, A could restore B's
   cancelled prompt as its start (another client's words).
2. Exactness: normal snapshot reuse is untouched - the same conversations with no cancelled short prompt give the
   same answers and the same `reused` figures as the 1.2.4 engine.
3. The author's caveat (carry into the 1.2.5 notes, no CHANGELOG 1.2.5 section exists yet): a slot written by an
   affected build can still hold the leaked state - clear the GLM slot folder after the update on servers where
   cancelled reads are common.

## #1256 - mm3/ik2 link: a pair without peer access takes the shorter wait, timed at load

**Applied**: the whole upstream `src/mm3/mm3_link.cuh` change - our file was byte-identical to the PR's base
blob, so all four hunks landed: the header-comment update, `<cstdlib>` / `<cstring>`, the `pick_by_time()` call
in `Links::setup()` after the soundness checks (skipped when the setting says `driver` / `off` / `0`), and the
`pick_by_time()` method itself (three pairs of timed round-trip chains, driver copy vs the pinned-host path, host
memory taken when ours is the shorter by the margin in the middle and in two of three pairs).

**Adapted** (per the plan - keep the MAYA_ name, add the SAGUARO_ alias the way our other settings do): a new
`gpulink::env()` helper follows `src/mm3/mm3_env.hpp`'s rule - reads `SAGUARO_LINK_PICK` /
`SAGUARO_LINK_PICK_MARGIN` first, then the upstream `MAYA_LINK_PICK` / `MAYA_LINK_PICK_MARGIN` names. Comments
name our spelling with the upstream one noted. The upstream `docs/SETTINGS.md` / `docs/INKLING2.md` hunks fail by
design (rename layer); both were rewritten for our names: a `SAGUARO_LINK_PICK` row in the mm3 settings table
(naming the alias and `SAGUARO_LINK_PICK_MARGIN`), the `SAGUARO_MM3_HOST_STAGE` row's cross-reference, and the
INKLING2.md two-card sentence (timed at load; 97-116 us vs 120-170 us).

**What a card test must check** (this is the live profile - saguaro-ik2 `--tp 2` on two Tesla T4s, no P2P):
1. Load with the setting unset: the engine's link line shows `driver copy (tested)` or
   `through host memory (measured: X us a round trip against Y us by the driver)` - keep that log line in the
   card report - and note the extra load seconds the timing costs.
2. Answers: six 512-token races, unset vs `SAGUARO_LINK_PICK=driver` vs `SAGUARO_HOST_STAGE=1`-style forced host -
   identical tokens (upstream: same bytes both paths; the choice only moves the wait).
3. Speed: decode tok/s unset vs `driver` (upstream saw +5..8% on an asymmetric no-P2P pair; our pair may tie -
   then driver stays by the margin).
4. HIP + mm3: `maya-mm3` builds for AMD and compiles this header; run the mm3 layer split once on the 9070 XT for
   form, and `mm3_link_test` (built here, `LABELS gpu`, skipped without two GPUs - not run this pass: no GPU use).

## #1371 (hy4_tp half) - hy4: a Summer helper must not miss generation 1

**Applied** to `src/hy4/hy4_tp.cpp` with `git apply`, no fuzz: `unsigned seen = 0;` in the helper thread instead
of `gen_.load()` (a helper that came up after the constructor returned, the caller already dispatching, skipped
generation 1 and waited in the `done_` loop forever - a hang of saguaro-hy4 `--tp` at first use/restart), plus the
two `HY4_TP_HOST_ONLY` guards (the `cuda_runtime.h` include, `gpu_numa_node`) that make the CPU-only test shape.

**Left for the u84a intake** (clean there per the eval; NOT touched on dev): all ten `src/hy4/hy4_model.cu` hunks
(moving `x16_multi` / `x16_made` / `x16_ld` / `x16_T` / `x16_k` from `Model::Impl` into `Gpu`, and `kv_load_mu`
around `kv_spill_on_plan`, the spill-file setup in `spill_layer`, `kv_host_rows` and the `info.push_back` sites -
the `x16_*` fields do not exist in our dev at all); the new `tests/hy4_tp_summer_test.cpp`; its `CMakeLists.txt`
registration; the `.github/workflows/tests.yml` step (both fail on dev for want of context).

**What a card test must check**: start saguaro-hy4 `--tp 4` on the four T4s several times in a row (the race is at
the first dispatch after construction) and answer the first prompt each time - no hang; the CPU-only regression
test above covers the mechanism itself.

## Build

`scratch/build-sm75` (new dir, kept on disk for re-runs, git-ignored): CMake 3.31 + Ninja, CUDA 13.1
(`/usr/local/cuda`, `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, `-gencode ... compute_75,code=sm_75`
verified in `build.ninja`), `-DMAYA_BUILD_TESTS=ON`, 40-core box. Targets `maya` (saguaro-glm), `saguaro-ik2`,
`maya-mm3` (saguaro-mm3), `maya-hy4` (saguaro-hy4) plus the test binaries: **195/195 steps clean, 0 errors**; the
warnings are pre-existing (`weights.cpp` `%llu` formats, unused kernel symbols, the `Slot::data`
missing-field-initializer lines in generate.cpp - none in the changed regions). No server was started, no GPU was
touched.

**HIP**: the compiler-level `tools/hip_syntax_check.py` cannot run on this PC (no ROCm clang:
`/opt/rocm/llvm/bin/clang++ not found`) - it must run on the AMD box before 1.2.5. Its scan counterpart
`tools/check_hip_compat.py` does run and passes: every `cuda*` name `pick_by_time` adds (`cudaEventDestroy`,
`cudaFreeHost`, `cudaHostAlloc`, ...) has a mapping in `include/maya/hip_compat/`.

## Tests run (each module on its own)

| Test | Engine | Result |
|---|---|---|
| `glm_memory_test` | glm | PASS (CPU only) |
| `glm_split_devices_test` | glm | PASS |
| `mm3_sampler_test` | mm3 | PASS (0 of 13107 distributions differ, "OK") |
| `mm3_lane_plan_test` | mm3 | PASS |
| `mm3_slots_test` | mm3 | PASS ("ok") |
| `ik2_plan_test` | ik2 | PASS ("ok") |
| `ik2_cpu_test` | ik2 | PASS (all rows, avx + scalar + pool) |
| `hy4_plan_test` | hy4 | PASS ("ok") |
| `hy4_populate_test` | hy4 | PASS ("ok") |
| `hy4_ring_test` | hy4 | PASS ("ok") |
| `hy4_tp_summer_test` (the PR's new test, built ad hoc in `scratch/summer/`, NOT added to the tree) | hy4 | PASS with the fix; with only the `seen = 0` line reverted it deadlocks (watchdog abort, rc 134) - the fix is what the test catches |
| `serve.test_server` (`python -m unittest serve.test_server`, venv, mock engine - no model server, no GPU) | server | 197 tests, OK, 72 s |
| `tools/check_hip_compat.py` | HIP parity | PASS (see HIP above) |

Results are unchanged everywhere except where a PR fixes a bug: #1335 changes behaviour only for a conversation
that had leaked (and #1256 only picks a different, byte-identical copy path on a no-peer pair); #1371 turns the
deadlock case (a hung engine) into a working one - shown by the ad-hoc test above. Not run (GPU or out of scope):
`mm3_link_test` (built, `LABELS gpu`), the GPU-labeled glm/hy4/mm3 kernel tests, the ds4 suites, the rest of the
serve and tools suites.

## Open questions

1. **HIP compiler check**: on which box does `tools/hip_syntax_check.py --arch gfx1201` (and gfx1100) run before
   1.2.5? This PC has no ROCm; only the scan check is green here.
2. **mm3_link.cuh vs the u84a merge**: the u84a intake carries upstream's own (older) mm3 trees, and #1256's
   `MAYA_LINK_PICK` naming on dev now reads through `gpulink::env()`. A later upstream touch to this file will
   conflict; the resolution is to keep our helper. Worth a line in the u84a review notes?
3. **The Summer test on dev**: `tests/hy4_tp_summer_test.cpp` + CMake + tests.yml apply cleanly on dev too (used
   ad hoc from scratch to validate the fix). Hold them for u84a as the plan says, or land them in a follow-up so
   CI guards the fix now?
4. **1.2.5 release notes** (section does not exist yet): add #1335's slot-folder caveat, #1256's
   `SAGUARO_LINK_PICK` line, and #1371's "hy4 `--tp` first-start hang fixed" when the section is written.
5. The eval's open question 3 (#1371 twice - dev now vs u84a carrying it) is answered here as the plan directed:
   dev took the hy4_tp.cpp half; u84a must resolve that file's hunks as already-applied rather than re-applying.
