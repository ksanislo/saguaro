# REPORT-ling-kernels-145.md - Ling's five kernel groups into the shared src/kernels, one source, Ling's copies deleted

Base `3b3ba08cc2` (tip of q1-int-145-prep after the hip-chat-ram merge), branch `saguaro/q1-ling-kernels-145`.
Five steps, five commits, one per plan line: `0ca478bb9b` (grouped router -> router_sigmoid), `998d4a6c34`
(fused + window KDA -> glm_kda), `76c6d7d70e` (Q8-row embedding -> iq_kernels, next to but NOT merged into
iq_embed_rows), `dc62724a0d` (fused add/add2 + RMSNorm + Q8 -> quantize_act, with the one contractible
accumulation pinned), `60882e289f` (argmax / top1 -> sampler). Then this step 6: every gate below, run
CPU-only with **no GPU of any kind** - the four cards on this host run the production Qwen4 server (seen in
the process table; not probed, not touched, no nvidia-smi), the GPU tests are built and not run, and the
card runs are owed and listed exactly. Rules followed: ref/RULES.md line 4 (build only the touched targets,
at most 6 jobs under nice -n 10; CPU tests close to the change; HIP = only the changed files through the
check tool's own one-time configure database, the full sweep NOT run - integration runs the full builds and
sweeps once), the 12-28 additions (no new env read; REPORT/PLAN committed by named path -f past the shared
git-dir exclude, the standing pattern, disclosed below), and the plan's own line 5: both the host and
saguaro-ling call the shared kernel, Ling's copy DELETED in the same commit, the same launches and the same
bits, a fused kernel stays fused, and no family that did not use it gets it by default.

## Lines DELETED and lines MOVED (the plan's three numbers, first two)

| measure | base `3b3ba08cc2` | now | delta |
|---|---|---|---|
| src/ling/ling_kernels.cu | 3,016 | 1,926 | **-1,090** |
| src/ling (all files) | 19,847 | 18,747 | -1,100 |
| src/kernels/cuda/router_sigmoid.cu | 95 | 399 | +304 |
| src/kernels/cuda/glm_kda.cu | 209 | 642 | +433 |
| src/kernels/cuda/iq_kernels.cu | 1,361 | 1,515 | +154 |
| src/kernels/cuda/quantize_act.cu | 313 | 423 | +110 |
| src/kernels/cuda/sampler.cu | 746 | 982 | +236 |

The five shared files gain 1,237 lines where ling_kernels.cu loses 1,093 (numstat deletions per step: 275 +
394 + 141 + 68 + 215): the difference is the provenance comment blocks, the copied warp helpers (warp_sum_f
now stands in four files, r_better / warp_best in two - each an anonymous namespace, internal linkage, no
link-time meeting; the two symbol-duplication gates pass on the result), and the three host entries whose
stream parameter follows the destination files' convention (`void* stream`, cast to cudaStream_t at the
launch - every launch line byte-identical, diff-verified). The declarations ride along: +94 lines across the
five saguaro/kernels/*.hpp; src/ling/ling_kernels.cuh nets -10 (the five `using maya::kernels::...` bridges
replace the old declarations, the names stay bound so no call site changes); CMakeLists.txt +5/-1 in step 1
only (ling_kernels_test links maya_kernels for the moved kernels; its comment already named the steps that
follow).

What moved, and its bit-safety status - every kernel body byte-identical to Ling's copy (diff-verified
against `git show HEAD~n:src/ling/ling_kernels.cu` at each step):

| step | group | kernels / entries | rewrite |
|---|---|---|---|
| 1 | grouped router (table 2 row 1) | router_grouped_kernel + router_grouped; helpers r_better / warp_best / sigmoid_exact copied | none - verbatim |
| 2 | fused + window KDA (row 2) | kda_prep_full / kda_rec_q8 / kda_prep_window / kda_conv_rollback / kda_rec_window_q8 / kda_replay_state + 6 entries; 5 helpers copied, warp_sum_d's orphan deleted from Ling | none - verbatim |
| 3 | Q8-row embedding (row 5) | 8 emb_rows_*_kernel + emb_h2f / emb_q4k_scale + emb_rows | none - verbatim |
| 4 | fused rmsnorm + Q8 (row 6's fused forms) | add_rmsnorm_q8_kernel<NADD> + add_rmsnorm_q8 / add2_rmsnorm_q8; warp_sum_f / lanes16_xor_f / warp_max_f copied (Ling keeps its own - ref_rmsnorm_q8 and q8_store_warp still use them) | **one line**: `ss += v * v` pinned to `ss = __fmaf_rn(v, v, ss)` - see the finding below |
| 5 | argmax / top1 (row 7) | argmax_stage1 / argmax_stage2 / top1_prob_s1 / top1_prob_s2 + argmax_f32 / top1_prob_f32 / argmax_rows_f32; r_better / warp_best copied and DELETED from Ling (the argmax stages were their only users), warp_sum_f copied and KEPT in Ling (eight remaining call sites: kv_store_split, concat_norm_eh, mla_online_softmax, mla_dec_wmma_combine, ref_rmsnorm_q8) | none - verbatim; neither group has a contractible mul+add (compares, shuffles, expf, one bare multiply, one divide), so no -ffp-contract setting can touch it |

The map's rows 3-4 (the WMMA MLA decode, the prompt MLA M-RoPE) are NOT in this plan's five steps and stay
in ling_kernels.cu, with the online softmax - CMakeLists' step-1 comment names exactly what stayed. MAP-ling
section 3 step A lists ten commits for the whole "tricks and twins" step; this plan is its kernel half, the
five above. The map's "rows 1-5" pointer is stale against its own table (the plan says check the code first;
the code's five groups are the five commits above).

## The step-4 finding, recorded for the next move into that file

quantize_act.cu is compiled **-ffp-contract=off on HIP** (CMakeLists 1485-1492, deliberate: the Q8_K
multiply / magic-bias rounding and the embedding gather there need their operations as separate FP32 steps;
elementwise.cu the same, exl3.cu forced on). Ling's sum-of-squares `ss += v * v` CONTRACTS to an FFMA under
ling_kernels.cu's settings - measured here: nvcc 13.1 default on sm_75 emits `fma.rn.f32` with zero
`mul.f32` (PTX checked), clang -ffp-contract=on (what gfx942/950 get via MAYA_HIP_FP_CONTRACT_ON, and
clang's own default) emits `fmuladd`, and `__fmaf_rn(v, v, ss)` emits the identical instruction. A verbatim
move into the -off file would split the FFMA and change the bits, so the accumulation is pinned - the
codebase's own convention (q8k_rows and the Q8_0/Q8_K quantizers already pin with __fmul_rn / __fadd_rn).
Everything else in that kernel is div / mul-mul / fmax, no mul+add. The linkage is safe on flags: maya_core
links ${_maya_gpu_runtime_target} PUBLIC, maya_kernels links maya_core PUBLIC, ling_engine links it directly
- source and destination carry the same interface flags on every arch; the per-source overrides above are
the only divergence. RDNA (MAYA_HIP_FP_CONTRACT_ON off, clang's device default -ffp-contract=fast per
hip_backend.cmake 62-64) is the one place the contraction is reasoned rather than measured - the device
codegen could not be exercised here (the syntax toolchain carries no device libraries), so the RDNA card
run below closes it out.

## Step 6's gates, all run here CPU-only

- **Touched-targets build** (nvcc 13.1, arch 75, -j 6, nice -n 10): saguaro-model (122,498,408 B),
  saguaro-ling (38,318,888 B), ling_kernels_test (1,806,800 B), ling_mv_heads_parity_test (20,747,040 B),
  ling_unit_test, ling_mv_heads_test, ling_capture_test, ling_yarn_test, router_sigmoid_parity,
  glm_kda_parity, quantize_act_parity, sampler_parity, iq_parity, nemochonk_kernels - 131/131 steps, rc 0,
  re-run "no work to do"; the build's 7 warnings are all outside the branch's files (moe_cpu_lane.cpp x2,
  moe_gpu.cu, engine_server.cpp, store.cpp and one command-line artifact from the nemochonk tables). nm: the moved entries defined (T) in
  maya_kernels' objects, undefined in ling_model.cu.o, resolved with no unresolved symbol in both
  executables (per step, see the commit messages).
- **Tests re-pointed and building** (plan line 6): ling_kernels_test was re-pointed in step 1 (it compiles
  src/ling/ling_kernels.cu and links maya_kernels for the moved kernels - the CMake comment names all five
  steps); ling_mv_heads_parity_test needs NO re-point - it builds the already-shared src/kernels/iq.cu and
  references none of the moved names (grep-verified), the mv_heads row having stayed shared since
  quant-kernels-one-145. Both build; the four shared-file parity harnesses and iq_parity build too (they
  link the changed maya_kernels; run on a card they would pin the destinations against their host
  references - owed below).
- **Row tests where a host-compiled path exists**: NONE of the five moved groups has one - maya_kernels_cpu
  is pool / expert_layout / exl3_ref / glimmer_* / expert / q2_avx2 / exl3_cpu / portable only (CMakeLists
  3318-3327) - so no row test can run here; the nearest card-free module, ling_mv_heads_test (the
  card-free half of the mv_heads contract, CMakeLists 2616-2622; that row was not moved), runs and passes.
- **ctest**: the six CPU entries close to the change - ling_unit_test, ling_mv_heads_test, ling_capture_test,
  ling_yarn_test, kernel_symbol_duplicates, program_symbol_duplicates - **6/6 Passed** (1.77 s). The full
  suite was NOT run here and cannot be on this host: the GPU entries would launch on cards 0-3 where the
  production server runs (no GPU use of any kind; AGENTS.md: card use needs Ken's cleared day), and a
  CPU-only configure would not register any ling test at all (the whole ling block sits under
  `if(MAYA_ENABLE_CUDA AND _ling_os ...)`, CMakeLists 2457). The full-suite run belongs to integration
  (RULES line 4), as do the full builds and the sweep.
- **HIP syntax of the changed files**: scratch/hip_changed.py drives tools/hip_syntax_check.py's own
  one-time configure (rocm-7.1-syntax at /data/llm/toolchains, ggml pin 3cf03257 at
  /data/llm/toolchains/llama.cpp-3cf03257, gfx1201; the 759-entry database under scratch/hip145) and runs
  its own entry_command conversion to -fsyntax-only on the six changed compile units -
  **6/6 rc 0**, the full sweep NOT run (RULES). The changed headers (the five *.hpp, ling_kernels.cuh) are
  not compile units; they are parsed through those TUs (ling_kernels.cu includes ling_kernels.cuh, which
  now includes all five shared headers). The pure-CPU test files carry no database entry under
  MAYA_BUILD_TESTS=OFF and are covered by the ctest entries above.
- **tools/check_env_ban.py**: rc 0 - 3,173 reads, all in the allowlist (the branch adds no env read).
  **tools/names_check.py --check**: rc 0 - 2,470 names / 4,034 sites, no unclassified occurrence, no stale
  row (the base drift other rounds recorded is not present on this branch).

## Card runs owed - exactly what each must show (RULES line 4; MAP-ling step A's card column)

1. **ling_kernels_test on a CUDA card (sm_75: T4 or P40) and on the RX 9070 XT (gfx1201)**: every check in
   it passing as before - it drives the moved router_grouped, all six KDA entries (Test 1, windowed vs the
   sequential single-step), argmax_rows_f32 / top1_prob_f32 (Test 4) and verify_fused_kernels'
   fused-vs-unfused self-check (add_rmsnorm_q8 / add2_rmsnorm_q8 / swiglu_clamp_out / kda_prep_full), the
   unchanged checks (M-RoPE, the WMMA decode, the online softmax, q8k_rows) alongside them.  On the RDNA
   card this also closes step 4's reasoned-not-measured contraction note: the __fmaf_rn-pinned
   sum-of-squares must match the unfused reference bit for bit under clang's device default, as it does
   under nvcc's PTX (verified here) and clang's host IR (verified here).  NOTE - the test never called
   emb_rows (a gap that predates this branch): the moved embedding group's bits are exercised by the engine
   path, i.e. by run 4 below, not by this test.
2. **ling_mv_heads_parity_test on the same cards**: unchanged behavior of the shared iq.cu's mv_heads
   family as saguaro-ling links it (it was already shared; the run confirms the branch's maya_kernels
   additions did not disturb it).
3. **The four parity harnesses whose destination files changed** - router_sigmoid_parity, glm_kda_parity,
   quantize_act_parity, sampler_parity (plus iq_parity for step 3) - built here, run on a card: their
   existing pins against the host references must pass unchanged (the moves are additive to those files;
   a failure would mean an addition collided with something the harnesses pin).
4. **One host chat at the old speed** (MAP-ling step A's card column, after 1-2): the model host serving
   Ling on the moved kernels at the speed the old program ran (decode of one chat, then two, then prompt
   reads - RULES' measures; no family may lose).
5. Integration (not owed to this branch): the full HIP sweep and the full builds, once (RULES line 4).

## Open questions and notes

- The pin in step 4 is the only non-verbatim line in the five commits. If a future move lands a
  contractible accumulation into quantize_act.cu or elementwise.cu (both -off on HIP), it needs the same
  treatment; the two files' CMakeLists comments say why the flag is there.
- warp_sum_f now stands in four files and r_better / warp_best in two, each an anonymous-namespace copy.
  That is the conservative reading of "the same bits" and matches what glm_kda.cu / quantize_act.cu already
  did before this branch; a shared helper header would be a separate, measured change (it would touch every
  family that includes it), not part of this plan.
- No step needed the plan's escape hatch ("if a step does not fit"): every group fit its destination file
  with no signature change at any call site - cudaStream_t -> void* is implicit at every site, so step 5's
  four ling_model.cu sites and the two ling_kernels_test sites are byte-unchanged (as were the earlier
  steps' sites), and no test file needed an edit.

## Disclosures

REPORT-ling-kernels-145.md and PLAN-ling-kernels-145.md are named in the shared git-dir's
info/exclude (lines 3126-3127, pre-existing); this report is committed by named path `git add -f` past the
exclude, the standing pattern for this task's PLAN/REPORT pair, disclosed here; the PLAN stays untracked.
Every log, driver and build directory is under scratch/ (gitignored): step{1..5}_move.py,
step5_verify.py, commit_msg_step{2..6}.txt, hip_changed.py + hip145/ (the one-time configure and its
759-entry database), cuda145/ (the CUDA build) and cuda145_step{1..6}*.log, the fp-contract experiments
(fptest.*, ssshost.*, sship.hip.cpp). Relative paths only in commands; the only paths outside the worktree
are the sanctioned toolchains (nvcc 13.1, rocm-7.1-syntax, the ggml pin). No sub-agents; no cd out; no git
stash; git add by named path only, never -A; no Co-Authored-By / Assisted-by lines; nothing pushed (the
manager's job). No GPU of any kind was used: no card probe, no GPU test binary run, no engine start, no
nvidia-smi.