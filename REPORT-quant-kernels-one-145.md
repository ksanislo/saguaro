# REPORT-quant-kernels-one-145.md

quant-kernels-one-145, executed on branch `saguaro-q1-quant-kernels-one-145`, base `a13b49abf2`
(int-145-prep review). Plan: `PLAN-quant-kernels-one-145.md` (4 steps). Commits: step 1 `c9a8815339`,
step 2 `cab5bd3b90`, this report committed after it. One commit per step, named paths only, nothing pushed.

Machine: 20 cores, no GPU of any kind. Every gate below was re-executed in this worktree, CPU-only.
The machine was shared during the run with a live `saguaro-model --serve` and another worktree's build
(load 23-35); the test-binary build was therefore run in the background under `nice -n 15 -j 4` after two
external interruptions, and completed (511/511 tasks).

## Step 1 - the move (commit `c9a8815339`)

The 14 shared quant files git-mv'd from `src/ds4` to `src/kernels` under family-free names
(`iq.cu`, `iq.cuh`, `iq1_codes.hpp`, `par_exp.h`, `q6k.cuh`, `q6k_mmv.hpp`, `iq512_kern.inc`,
`iq_cpu.cpp`, `cpu_prepare_rows.hpp`, `gguf_cpu.cpp`, `gguf_cpu.hpp`, `mx_kern.inc`, `lt.cu`,
`lt.hpp`), every consumer rewired, no forwarding header, no copy left behind. The namespace
`maya::ds4::gguf::iq` and every `SAGUARO_DS4_*`/`SAGUARO_IQ_*` env name unchanged. What is DeepSeek's
alone (`src/ds4/ds4_pdl.cuh`, `ds4_kernels.*`, `ds4_gguf.*`, `ds4_os.hpp`, ...) stayed. Verified: the
13 baseline test programs pass one at a time exactly as at the base
(`scratch/baseline-tests.txt` vs `scratch/after-move-tests.txt`), and the kernel census is identical
per engine before and after (`scratch/census-before.json` vs `scratch/census-after-move.json`).
One pre-existing defect found and proven not this branch's: `ds4_q6k_mmv_bench` does not link at the
base either (`graphs::note` is defined only in `src/ds4/ds4_kernels.cu`, which the bench does not
compile; reproduced in a base worktree, since removed).

## Step 2 - the merge (commit `cab5bd3b90`)

`src/hy4/ds4` (8 files, 6,122 lines) is merged into the shared source and deleted, with ling's two
routing headers (`src/ling/ds4_iq.cuh`, `src/ling/ds4_gguf_cpu.hpp`) and the adapter
`src/ling/ling_ds4_compat.cu` deleted with it - with the copy gone there is nothing left to route.
Every name-based include is repointed to `../kernels/` (src/hy4/hy4_model.cu, src/hy4/hy4_lane.hpp,
src/ik2/ik2_main.cu, src/ling/ling_model.cu, src/ling/ling_parity.cpp, and the four test programs).
The divergences below are the plan's "list every other difference and say which side is right and why";
the rule applied throughout is the plan's: the newer rows win unless a test says otherwise.

| # | Difference | Side taken | Why |
|---|------------|-----------|-----|
| 1 | The six expert dispatch sites (LG_/LD_/GU_/DN_/SG_/SD_): hy4's `SWITCH_EXP` form | hy4 | The newer rows. Inert for ds4 and mm3 because both gate through `iq::supported`, which excludes the Q6_K/Q8_0 types the switch adds (src/ds4/ds4_gguf.cu:1704, src/mm3/mm3_gguf.cu:286/312), and inert for ling because it calls only `iq::mv`/`iq::mv_heads`. |
| 2 | The minimum rounding forms (MF): hy4-only bodies reading `DS4_IQ_MIN_FORMS` | hy4, behind the ONE compile flag the plan names | This is the flag. The kMinG/kMinU/kMinDN/kMinMV thresholds and `min_bar` sit under the file's existing `MAYA_USE_HIP && !DS4_IQ_STRICT_FP` fence, and `sub_dot`/`sub_dot_s` take an `MF` parameter whose `-1` instantiation is the pre-merge ds4 body term for term - every engine that does not set the flag compiles the bits it had (proven by the 13/13 CPU tests below). |
| 3 | The whole hy4-only `mv_heads` cluster: mv8/mv56 entry points, the Q8_0 `q8_wide`/`decode_q8_wide` reg path, hy4's single-row `mv_kernel` (renamed `mv_kernel_w`), `mv_reg_body`/`mv_reg_kernel`/`mv_heads_reg_kernel`/`mv_heads_rows_kernel`/`mv_heads_rows_nc`/`mv_heads_nc` and the host side `mv_heads`/`set_mv_rows`/`mv_rows_on` | hy4 | Ported whole. Ling's decode calls `iq::mv_heads` (src/ling/ling_model.cu), so the cluster must live in the shared source; hy4's perf rows are the newer work. Where a target never instantiates a template it emits no code. |
| 4 | `mv_nc` dispatch: hy4's non-wide NC 5/6/8 ladder | ds4 (ladder kept; hy4's non-wide ladder dropped) | The only hy4-only perf path not ported. ds4's newer R-row ladder covers 1/2/4/8/16 rows; keeping both would be two dispatches for the same rows. hy4's Q8_0 wide prefixes ARE ported, ahead of the ladder. Cost: hy4's 5/6/7-row non-wide counts fall to the general path - a perf delta for the card run (list item 6). |
| 5 | `set_tc_kernel`: hy4's RM-restructured body vs ds4's body with its sub-`__CUDA_ARCH__ < 700` trap guard and `act_out`/`act_split` calls | both | The template gains `RM` (hy4's restructure, with `tc_rows_mult` reading `SAGUARO_DS4_IQ_TC_RM`, gfx11 defaulting to 4); ds4's trap guard is a correctness floor and its act calls are the ds4 rows - the merged body keeps all three. |
| 6 | hy4-only additions: `dn_rw4` + the RW4 branch in `launch_dn`, `ne56` + the NE 5/6 branches in gu_ne/dn_ne, give_way (`g_give_way`, the light_buf single retry, `set_give_way`) | hy4 | Ported. `set_give_way` is called by src/hy4/hy4_model.cu:13458; the rest are hy4's newer tuning rows. |
| 7 | `iq_cpu.cpp`: hy4's copy (the superset: the SiTU clamp path, the q4x family, the IQ2V/IQ3V/IQ4V second-generation forms) | hy4, with ds4's SiTU block re-inserted | The merged file keeps ds4's SiTU block at its place in `iq_cpu_gate_up` and hy4's forms with it - a true superset. `ling_gu_clamp_test` (39 s) and `ds4_iq_host_test` pass: the CPU rows' bits are unchanged. |
| 8 | `gguf_cpu.hpp`/`gguf_cpu.cpp`: hy4's q4x declarations, `iq_cpu_row_hint`, the `MAYA_NO_AVXVNNI` gate | hy4 | Supersets of ds4's; ds4's base kept under them. |
| 9 | `lt.cu`/`lt.hpp`: hy4's copies | hy4 | Supersets of ds4's. |
| 10 | `DS4_IQ_MIN_FORMS` placement: the flag comes OFF ling_engine, ling_mixed_gu_test and ling_mv_heads_parity_test | step 3's requirement | The flag was inert there before the merge (those targets compiled neither the MF-reading source). After it, the merged `iq.cu` would switch the minimum forms on in their HIP builds - and step 3 requires the same bits for ds4, mm3, ling and ik2. It stays ON maya-hy4, hy4_lane_bench, hy4_experts_test, hy4_lane_concurrent_test (the flag's actual users) and, inertly (ik2 compiles no `iq.cu`), saguaro-ik2 and ik2_off_test. |

Two comment-only completions ride in the same commit, in files the change set already touches:
tests/ds4_q6k_mmv_test.cpp's header path and `ds4_q6k.cuh` citation, and src/mm3/mm3_gguf.cuh:60's
`src/ds4/ds4_lt` -> `src/kernels/lt`.

CMake: maya-hy4, hy4_lane_bench, hy4_experts_test, saguaro-ik2, ik2_off_test, ling_engine,
ling_mixed_gu_test, ling_mv_heads_parity_test, ling_gu_clamp_test and hy4_lane_concurrent_test all
compile the `src/kernels` sources; no target names `src/hy4/ds4` anywhere (`grep -n "hy4/ds4"
CMakeLists.txt` is empty). `config/env_reads_allow.txt`: the 34 `src/hy4/ds4` pairs drop, 15 arrive
(10 on `src/kernels/iq.cu`: SAGUARO_DS4_IQ_TC_RM, SAGUARO_IQ_DN_RW4, SAGUARO_IQ_MV56, SAGUARO_IQ_MV8,
SAGUARO_IQ_MV_REG, SAGUARO_IQ_MV_REG_MIN, SAGUARO_IQ_MV_REG_THREADS, SAGUARO_IQ_MV_RW,
SAGUARO_IQ_NE56, SAGUARO_IQ_Q8_WIDE; 5 on `src/kernels/iq_cpu.cpp`: SAGUARO_DS4_IQ2V,
SAGUARO_DS4_IQ3V, SAGUARO_DS4_IQ4V, SAGUARO_DS4_IQ_Q4X, SAGUARO_DS4_Q4XV); 2,333 data pairs,
re-sorted, 0 `src/hy4/ds4` pairs left, 274 `src/kernels` pairs.

## Step 3 - same maths, same bits

**The moved tests pass after the merge**: the 13 baseline CPU test programs, one at a time, exactly as
before (`scratch/after-merge-tests.txt`). That is the bit-parity evidence available without a card: the
IQ1_S pdep rows (hy4's rewrite), ling's SiTU clamp path and the q6k bodies are unchanged, and the MF
`-1` instantiation is the pre-merge ds4 body term for term.

**The GPU parity tests are card runs** (list below): `src/kernels/iq_parity.cpp` and `s_gemv_parity.cpp`
are card-machine targets, not registered with ctest; the 25 registered `*_parity` tests need a device.

**The compiled kernels' names and counts per engine, before/after** (`scratch/census-before.json` vs
`scratch/census-after-merge.json`):

| Engine | inputs | kernels | change |
|--------|--------|---------|--------|
| maya-ds4 | 141 -> 141 | 433 -> 438 | +5 definitions (the mv_heads cluster now lives in the shared iq.cu they compile; uninstantiated templates emit no code where unused) |
| maya-mm3 | 100 -> 100 | 108 -> 113 | +5, same |
| saguaro-ling | 144 -> 143 | 461 -> 466 | -1 input (the compat adapter deleted), +5 definitions (ling calls mv_heads, so the cluster is live here) |
| saguaro-ik2 | 102 -> 102 | 185 -> 185 | identical - names, counts, everything |
| maya-hy4 | 87 -> 87 | 124 -> 126 | +`mv_kernel_w` (hy4's single-row body, renamed) and +`q6k_mmv_kernel` (the newer lineage's X11 kernel hy4's copy lacked). The name `mv_kernel` persists but now denotes the newer multi-row kernel. |
| saguaro-model | 457 -> 452 | 1152 -> 1138 | -5 inputs and -14 kernel definitions: the deleted duplicate copy's definitions, which the link line had been carrying twice |

No kernel name was removed from any engine. The census moves are purely additive or deduplicating.

## Step 4 - the gates

**CPU build + ctest.** `scratch/build-base` (CUDA 13.1, arch 75, all `SAGUARO_HOST_*` ON,
`MAYA_BUILD_TESTS=ON`) reconfigures clean; every test binary built (the 344 the default target skips,
plus the two `*_describe` helpers the loader tests need). Full `ctest`, 370 registered tests, serial
(`scratch/step2-ctest-full.log`): 299 passed, 71 failed. Triage of the 71:

- 68 are GPU-dependent tests - every `*_parity`, `*_fixture`, `*_device`, model, glimmer, nemochonk,
  glm, mm3, ik2 and `cuda_device_selftest`. Sampled across those families, each fails with
  "no CUDA-capable device is detected" or aborts in device init. This machine has no GPU; these are the
  card runs, not regressions - they fail identically at the base here.
- 2 loader tests (`nemochonk_loader_py`, `glimmer_loader_py`) failed on missing `*_describe` helper
  binaries - not ctest-registered, so not in the first build list. Built, both pass on re-run
  (10.2 s). Effective tally: 301/370.
- 1 is `program_symbol_duplicates`, pre-existing, proven: all 14 clashing names are weak `mm3::` and
  `gpulink::` symbols defined in models/mm3 and src/mm3 files and gpulink targets this branch never
  touched (the diff's only mm3 changes are include and comment lines), compiled with flags this branch
  never changed - so the clash set and its verdict are identical at the base. `tools/kernel_symbol_dup.py:26`'s
  `OURS` regex does not cover the `mm3::`/`gpulink::` namespaces, and CI does not gate the test.

**CUDA builds of the six engines** - `saguaro-model maya-ds4 saguaro-ling saguaro-ik2 maya-mm3
maya-hy4`, arch 75: rc 0 (`scratch/step2-engines-build.log`), no warning from any merged file. The
warnings in the log are the pre-existing ones in files this branch does not touch (`mm3_os.hpp:156`,
`hy4_vision.cu:454`, `hy4_kernels.cu:757`, nemochonk's, and `hy4_model.cu:10419`'s missing-return
lambda - that file's only changes are two includes and one comment).

**HIP syntax of every file that changed or includes a changed one.** The one-time configure through
`tools/hip_syntax_check.py`'s own line (ROCm syntax toolchain `/data/llm/toolchains/rocm-7.1-syntax`,
ggml pin `llama.cpp-3cf03257`, gfx1201) wrote a 757-entry database. From it, every TU whose source
changed or whose include graph - resolved over each entry's recorded `-I`/`-isystem`/`-iquote` roots -
reaches a changed file: 89 entry compiles over 45 unique sources (31 changed sources have their own
entry; a source compiled into several targets is checked with each target's flags). **89 of 89 rc 0**
(`scratch/step2-hip-syntax.log`). Coverage audit (`scratch/step2-hip-coverage.txt`): of the 58 changed
C-family files (42 sources, 16 headers/inc), every changed header except one is reached and checked
through at least one selected TU - `iq.cuh`, `gguf_cpu.hpp`, `lt.hpp`, `q6k.cuh`, `q6k_mmv.hpp`,
`par_exp.h`, `iq1_codes.hpp`, `iq512_kern.inc`, `mx_kern.inc`, `cpu_prepare_rows.hpp`,
`hy4_kernels.cuh`, `hy4_lane.hpp`, `hy4_scratch.hpp`, `mm3_gguf.cuh`, `ling_parity.hpp`. The one
exception, `src/ling/ling_mv_heads.hpp`, is a comment-only change in this branch and is included by
nothing but `tests/ling_mv_heads_test.cpp` - the configure runs `MAYA_BUILD_TESTS=OFF`, so it has no
HIP part, the same finding the prep report made for its changed test programs. The 10 changed
test/bench programs likewise have no HIP part. `src/ds4/ds4_ernie_rx.cu` (one include line changed;
built only by `tools/ds4/build_ernie_rx.sh`, the AMD helper-GPU script, which step 1 already pointed at
`src/kernels/iq.cu`) has no main-configure entry either, so it was syntax-checked directly with the
script's own flags under the syntax toolchain: rc 0, no errors (`scratch/step2-ernie-rx-hip.log`; the
one `nodiscard` warning is pre-existing, in code the branch does not touch). The 668-file full sweep
stays the manager's, as the prep left it.

**tools/check_env_ban.py**: green but for the one pre-existing base red (`tools/gate/small_ram.py:677`
`SAGUARO_IK2_SLOT_DIR`, proven at the base in step 1). **gen_env_switch_table --check**: rc 0.
**Licence headers kept**: no moved file carried a standalone licence header (verified against the
base: `src/ds4/ds4_iq.cu` has no Copyright/SPDX line), and the attribution notes that do exist are
kept - `src/kernels/iq.cu:2`'s ggml MIT line among them.

## Old lines before/after (the plan's measure: `ninja -t inputs saguaro-model`)

Input-based, per tree (the base measured in a worktree of `a13b49abf2`, since removed;
`scratch/lines-at-base.txt`, `scratch/lines-after-step2.txt`, `scratch/lines-step2-summary.txt`):

| | src/ds4 | src/hy4 | src/kernels | TOTAL | sources |
|---|---------|---------|-------------|-------|---------|
| base | 52,988 | 30,488 | 34,642 | 118,118 | 568 |
| after step 2 | 48,217 | 24,817 | 40,768 | 113,802 | 558 |

ds4 -4,771 (the quant set moved out), hy4 -5,671 (the deleted copy's share of the inputs), kernels
+6,126 (4,771 moved in + 1,355 the merge added), total -4,316 (the duplicate copy deduplicated).

On-disk totals over tracked files, for the whole tree:

| | src/ds4 | src/hy4 | src/kernels | TOTAL |
|---|---------|---------|-------------|-------|
| base | 63,438 | 33,695 | 53,633 | 150,766 |
| after step 2 | 57,204 | 27,573 | 61,269 | 146,046 |

ds4 -6,234 (step 1's move), hy4 -6,122 (the copy), kernels +7,636 (6,234 in + 1,402 the merge added),
total -4,720 = 6,122 - 1,402. Every figure reconciles.

## Pre-existing reds (not this branch's, left as they were)

1. `tools/gate/small_ram.py:677` `SAGUARO_IK2_SLOT_DIR` - the allowlist pair absent at the base
   (proven in step 1); `check_env_ban` is otherwise green.
2. `program_symbol_duplicates` - proven above (weak `mm3::`/`gpulink::` symbols, untouched files and
   flags, `OURS` regex gap, not CI-gated).
3. `ds4_q6k_mmv_bench` does not link (`graphs::note` defined only in `src/ds4/ds4_kernels.cu`, which
   the bench does not compile) - reproduced at the base in step 1; an `EXCLUDE_FROM_ALL` card-machine
   target.
4. `tools/names_check.py --check`: 37 missing names, all in models/, saguaro.py, serve/, src/core,
   src/ik2/ik2_main.cu - none from this branch.
5. Stale citations left as-is, per precedent: `config/names.csv`'s file:line citations (the checker
   enforces name coverage only), `tools/ds4/all_quants_1214.json` (a dated snapshot), and comments in
   untouched `src/ds4` files that still cite pre-move names (`ds4_lane_parity.*`, `ds4_pdl.cuh`,
   `ds4_gguf.*`, `ds4_model.cu`) - prose only; the `v1.1.8x:path:line` form is the house's historical
   citation style and stays.

## The card runs still owed

1. `iq_parity` and `s_gemv_parity` - the plan's step-3 parity tests, card-machine targets; the
   CPU-side parity evidence is the 13/13 above.
2. The 25 registered GPU parity tests (iq1_s_parity, the glm/mm3/nemochonk/glimmer families,
   sampler/quantize_act/router/elementwise/kv_q4) - failed here only for the absent device.
3. `hy4_experts_test` with `HY4_EXPERTS_K` - the MF minimum-form bits, the flag's actual users. The
   `-1` instantiation is proven bit-identical to the pre-merge ds4 body; the MF-on bits need hy4's card.
4. `ling_mv_heads_parity_test` and `ling_mixed_gu_test` - ling's mv_heads and gu paths on hardware.
5. `ds4_gguf_test` - the ds4 engine's GGUF path.
6. hy4's perf deltas: the newer R-row mv/gu/dn bodies now serve hy4's experts; ds4's `PAIR` now applies
   to hy4's IQ2_XXS/IQ3_XXS experts; and hy4's dropped non-wide NC 5/6/8 ladder leaves 5/6/7-row
   non-wide counts on the general path.
7. `libmaya_ds4_ernie_rx.so` on the AMD helper GPU (`tools/ds4/build_ernie_rx.sh`; its source is
   syntax-checked here, rc 0).
8. The full HIP sweep (668 files) - left to the manager by the prep; this branch covers its
   changed-file scope (89 compiles, all rc 0).

## Rules and disclosures

No GPU run of any kind: no GPU test binary executed, no engine started, no nvidia-smi/rocm-smi load.
Relative paths only, with the four standing exceptions (the nvcc install, the ROCm syntax toolchain,
the ggml pin, the venv python). No `cd` out of the repo, no `git stash`, no `pkill -f`/`pgrep -f`.
Every log and script lives in `scratch/`. One commit per step, `git add` of the changed files only,
never `-A`; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed. Test modules run one
at a time, as the plan names them; no sub-agents; no questions asked.

`tools/test_repo_tidy.py` disclosure, the same the prep made (its nit N1): this report is tracked per
the plan's own paper rule, committed named-path `-f` past the shared git-dir exclude - the standing
pattern - and the tidy test's regex flags tracked task reports at the task branch's tip. The house
answer is the manager's merge dropping it, as it did for `REPORT-int-145-prep.md` and `REVIEW-RESULT.md`.