VERDICT: MERGE

# REVIEW-RESULT.md - ling-kernels-145 review (local agent, CPU-only, no GPU of any kind)

Diff reviewed: `git diff 3b3ba08cc2..HEAD` (the five step commits `0ca478bb9b` / `998d4a6c34` / `76c6d7d70e` /
`dc62724a0d` / `60882e289f` and the step-6 report commit `58b8baea34`; 14 files, +1,549/-1,148) against
PLAN-ling-kernels-145.md and REPORT-ling-kernels-145.md. Every gate the plan names re-executed here, CPU-only,
with no GPU of any kind (no card probe, no GPU test binary run, no engine start, no nvidia-smi/rocm-smi load):
the CUDA build of the changed targets (nvcc 13.1, arch 75, -j 6, nice -n 10), the HIP syntax of the changed
files through the check tool's own one-time configure (the full sweep NOT run - integration runs it once), the
six CPU ctest entries one at a time, tools/check_env_ban.py, tools/names_check.py --check. All green; every
figure the report states matched my independent re-run exactly (759-entry HIP database, 3,173 env reads,
2,470 names / 4,034 sites, the binary sizes below). No findings at any severity; two disclosed observations
recorded for the record.

## Correctness - the move is sound, verified at source

The branch is a pure code move: five kernel groups out of src/ling/ling_kernels.cu into the five shared
src/kernels/cuda files, one source, Ling's copies deleted in the same commits. I verified the "same bits"
claim myself, function by function, against `git show 3b3ba08cc2:src/ling/ling_kernels.cu`:

- All 19 moved device kernels are BYTE-IDENTICAL to Ling's copies: router_grouped_kernel (265 lines,
  src/kernels/cuda/router_sigmoid.cu:88-352); the six KDA kernels kda_prep_full_kernel / kda_rec_q8_kernel /
  kda_prep_window_kernel / kda_conv_rollback_kernel / kda_rec_window_q8_kernel / kda_replay_state_kernel
  (src/kernels/cuda/glm_kda.cu:196-530); the eight emb_rows_*_kernel (src/kernels/cuda/iq_kernels.cu:968-1093);
  add_rmsnorm_q8_kernel<NADD> (src/kernels/cuda/quantize_act.cu:259-314, the one exception below); argmax_stage1_kernel /
  argmax_stage2_kernel / top1_prob_s1_kernel / top1_prob_s2_kernel (src/kernels/cuda/sampler.cu:780-954).
- Every copied warp/format helper is byte-identical too: warp_sum_f (glm_kda.cu:168, quantize_act.cu:237,
  sampler.cu:756), warp_sum_d (glm_kda.cu:174), warp_max_f (glm_kda.cu:180, quantize_act.cu:253),
  sigmoid_exact (router_sigmoid.cu:70, glm_kda.cu:186), q8_store_warp (glm_kda.cu:188), r_better / warp_best
  (router_sigmoid.cu:72-86, sampler.cu:763-777), lanes16_xor_f with its MAYA_USE_HIP branch (quantize_act.cu:246),
  emb_h2f (iq_kernels.cu:1007), emb_q4k_scale. All copies sit in anonymous namespaces (internal linkage):
  router_sigmoid.cu:25-367, glm_kda.cu:30-530, iq_kernels.cu:968-1093, quantize_act.cu:34-316,
  sampler.cu:755-954 - no link-time meeting; both symbol-duplication gates pass on the result (re-run here).
- The 13 host entries differ from Ling's only in the stream parameter (`cudaStream_t s` -> `void* stream` +
  the cast, the destination files' convention); every launch is the same grid, block and shared memory
  (router_grouped: T x 256, 0; kda_prep_full / kda_prep_window: (n_head,4) x 128; kda_conv_rollback:
  (n_head,3) x 128; the recurrences and replay: n_head x 256; emb_rows: ((k+255)/256, T) x 256;
  add/add2_rmsnorm_q8: T x 512; argmax stages 128 x 256 then 1 x 128) - diff-verified line by line.
  kda_commit_window keeps its D2D-memcpy-or-replay shape (glm_kda.cu:631-641).
- THE ONE non-verbatim line, disclosed and justified: quantize_act.cu:289 pins the sum-of-squares
  `ss += v * v` to `ss = __fmaf_rn(v, v, ss)`. I verified the reason at source: quantize_act.cu is compiled
  -ffp-contract=off on HIP (CMakeLists.txt:1488-1489, deliberate), so a verbatim line would split the FFMA
  that Ling's build (no per-source override on ling_kernels.cu) contracts; the pin is the identical
  fma.rn.f32 the contracting builds emit, and the codebase's own convention (the Q8_K / Q8_0 quantizers in
  the same file already pin with __fmul_rn / __fadd_rn). The self-check stays valid: verify_fused_kernels'
  unfused reference (ref_rmsnorm_q8_kernel, ling_kernels.cu:1694-1729) keeps its contracted `ss += xv[j]*xv[j]`
  in ling_kernels.cu, which contracts to the same FFMA under every backend setting the tree uses
  (nvcc default; clang's device default fast on RDNA per cmake/hip_backend.cmake:62-64; -ffp-contract=on on
  gfx942/950 via MAYA_HIP_FP_CONTRACT_ON, hip_backend.cmake:65-70). The linkage carries identical interface
  flags both ways: maya_core links ${_maya_gpu_runtime_target} PUBLIC (CMakeLists.txt:1358), maya_kernels
  links maya_core PUBLIC (CMakeLists.txt:1401), ling_engine links both (CMakeLists.txt:2511); the only
  per-source fp-contract overrides are elementwise.cu / quantize_act.cu (-off) and exl3.cu (-on), none of
  them on ling_kernels.cu. The RDNA contraction is reasoned-not-measured (the syntax toolchain carries no
  device libraries) - the report says so and the owed RDNA card run closes it out.
- ling_engine's PUBLIC MAYA_DS4_IQ_ONLY / MAYA_LING_SWIGLU (CMakeLists.txt:2517) do not touch the moved code:
  neither macro is referenced by any of the five destination files nor by Ling's copy (grep-verified); they
  act on src/kernels/iq.cu, a different, already-shared file this branch does not touch.
- No stale declaration of any moved name survives outside the five shared headers + the bridge
  (grep-verified); the moved names are called by no family but Ling's (the other trees' same-word identifiers
  - ds4_model.cu:749's emb_rows buffer, mm3's set_emb_rows, glm_mtp's emb_rows_h, ik2's Metal emb_rows -
  are unrelated locals), so "no family that did not use it gets it by default" holds: the five destination
  files' diffs are PURELY ADDITIVE (zero removed lines in all five, git-diff verified), the existing glm5-next
  pieces (glm_kda_conv/_gate/_recurrence/_out_gate, iq_embed_rows) untouched.
- The bridges keep every call site byte-unchanged: src/ling/ling_kernels.cuh binds the thirteen names with
  `using maya::kernels::...` (:34-35, :41, :74, :125, :132-133, :158-161, :186-187); src/ling/ling_model.cu,
  tests/ling_kernels_test.cu and tests/ling_mv_heads_parity_test.cu are NOT in the branch's diff. Both
  saguaro-model (host) and saguaro-ling link ling_engine + maya_kernels, so both call the shared kernel:
  nm-verified in my own build - the 13 entries defined (T, void* stream signature) in maya_kernels' objects,
  undefined (U) in ling_model.cu.o and ling_kernels.cu.o (the self-check), both executables and the test
  linked with no unresolved symbol.
- Step 3's destination: the plan says "into iq_embed_rows"; the code lands in iq_kernels.cu right next to
  iq_embed_rows (iq_kernels.cu:1098, after iq_embed_rows at :951) and is NOT merged into that function -
  the commit message and the report disclose it with the reason (iq_embed_rows is the IQ3+/IQ4-xs path
  dequantized through dq_dispatch, a different type set, row layout and callers; merging would violate the
  plan's own line 5 - same bits, no family gets another's kernel by default). The map the plan points at
  (ref/MAP-ling.md section 2 row 5) names "iq_kernels.hpp:31 iq_embed_rows" as the shared part that takes
  the group, and the plan's own preamble says "the map may be stale: check the code first" - the coder checked
  and built on the existing shape. I read the item as done (see the table); the literal alternative is
  self-contradictory with line 5. Recorded as Observation 1, not a finding.

## The brief's other checks

- Feature OFF / unchanged behaviour: there is no runtime switch to turn off - the change is a move, and the
  paths that existed before are byte-identical: the five destination files purely additive (above), the call
  sites unchanged (above), the engine's launches the same grids/blocks/shared memory (above). The only CMake
  change is ling_kernels_test gaining maya_kernels on its link line (CMakeLists.txt:2579, step 1) - the test
  drives the moved kernels, so it must link them.
- Locks / threads / stdout: the branch adds no lock, no thread and no print site (grep over the added lines:
  no printf/fprintf/cout/cerr, no mutex/atomic beyond the kernels' own device-side atomics that moved with
  the kernels). No interleaving surface.
- Generated files: serve/ and every generated file untouched (the diff's 14 files are the five shared .cu,
  the five shared .hpp, ling_kernels.cu/.cuh, CMakeLists.txt, the REPORT). serve/qfn_engine.py not in the diff.
- Tests that really exercise the change: ling_kernels_test (re-pointed at maya_kernels, CMakeLists.txt:2579;
  built here, 1,806,800 B - the report's exact size) drives four of the five groups on a card: Test 1 the
  windowed-vs-sequential KDA (tests/ling_kernels_test.cu:86-120), Test 4 the router + argmax_rows_f32 +
  top1_prob_f32 against double-precision CPU refs (:435-437, :504) and verify_fused_kernels the fused-vs-
  unfused self-check (:519, src/ling/ling_kernels.cu:1747-1840). The fifth group (emb_rows) the test never
  called - a gap that predates this branch, disclosed at REPORT-ling-kernels-145.md:126-127; its bits ride
  the engine path, which the owed card run 4 covers. The parity harnesses pin the five destination files
  (their runs are owed, listed below). No test file is in the branch's diff: nothing weakened, nothing turned
  from answered to refused. ling_mv_heads_parity_test needed no re-point - grep-verified, zero references to
  any moved name; it builds src/kernels/iq.cu (already shared, untouched by the branch) - built here,
  20,747,040 B, the report's exact size.
- Paths outside the repo / secrets: the code diff carries no absolute path and no secret (grep over the
  added code lines: clean); the REPORT's only out-of-worktree paths are the sanctioned toolchains it discloses.
- D-069: no decision anywhere in the code by a card's product name - the moved kernels are arch-generic and
  compiled per-arch as before; product names appear only in the REPORT's owed-card-run prose.
- The report's numbers, all re-verified against my own runs: the DELETED/MOVED table (ling_kernels.cu
  3,016 -> 1,926; src/ling 19,847 -> 18,747; the five shared files' deltas +304/+433/+154/+110/+236; the
  headers' +94 = 45+9+10+11+19; ling_kernels.cuh net -10; CMakeLists +5/-1 in step 1 only); the build sizes
  (saguaro-ling 38,318,888 B and ling_kernels_test 1,806,800 B exact; my saguaro-model is 122,494,312 B vs
  the report's 122,498,408 B - my configure takes ggml through -DMAYA_GGML_DIR against the coder's
  FetchContent, a wiring difference in MY build, both link clean; size is not a gate); check_env_ban 3,173
  reads rc 0; names_check 2,470 / 4,034 rc 0; the 759-entry HIP database (my configure produced exactly 759).

## Plan conformance

| item (PLAN-ling-kernels-145.md) | status |
|---|---|
| 1. the grouped router into router_sigmoid's file | done - commit 0ca478bb9b; kernel byte-identical (router_sigmoid.cu:88-352), Ling's copy deleted same commit, bridge ling_kernels.cuh:41 |
| 2. the fused and window KDA into glm_kda | done - commit 998d4a6c34; six kernels byte-identical (glm_kda.cu:196-530), orphan warp_sum_d deleted from Ling, six entries + bridge ling_kernels.cuh:34-35/:158-161 |
| 3. the Q8-row embedding into iq_embed_rows | done - commit 76c6d7d70e; eight kernels + two helpers byte-identical, placed in iq_kernels.cu:968-1098 next to iq_embed_rows, NOT merged into that function (the plan's line 5 forbids the merge; disclosed, Observation 1), Ling's copy deleted, bridge ling_kernels.cuh:74 |
| 4. the fused rmsnorm + Q8 into elementwise / quantize_act | done - commit dc62724a0d; quantize_act.cu (one of the two the plan names), kernel byte-identical except the one disclosed __fmaf_rn pin (quantize_act.cu:289), Ling's copies deleted, bridge ling_kernels.cuh:132-133 |
| 5. argmax / top1 into the sampler | done - commit 60882e289f; four kernels + three entries byte-identical (sampler.cu:755-982), r_better / warp_best deleted from Ling (the argmax stages were their only users; warp_sum_f kept, its eight remaining call sites counted and found), bridge ling_kernels.cuh:125/:186-187 |
| 6. row tests where a host-compiled path exists; ling_kernels_test and ling_mv_heads_parity_test re-pointed and building; ctest; CUDA build saguaro-model + saguaro-ling (arch 75, <= 6 jobs); HIP syntax of the changed files; tools/check_env_ban.py; tools/names_check.py --check; no GPU use of any kind | done - commit 58b8baea34; row tests: none of the five groups has one (maya_kernels_cpu carries pool / expert_layout / exl3_ref / glimmer_* / expert / q2_avx2 / exl3_cpu / portable only, CMakeLists.txt:3318-3327 - verified); the re-point + both builds re-run here (below); all six gates re-run here green, CPU-only |
| one commit per step | done - 0ca478bb9b / 998d4a6c34 / 76c6d7d70e / dc62724a0d / 60882e289f, one per plan line, plus the step-6 report commit 58b8baea34 |
| REPORT: lines DELETED, lines MOVED, card runs owed | done - REPORT-ling-kernels-145.md:18-56 (the table; every figure re-verified above) and :116-138 (the five owed card runs, each saying exactly what it must show) |
| "if a step does not fit: say the exact dependency and go on" | not needed - every group fit its destination with no signature change at any call site (the report says so at :149-152; verified: the call-site files are untouched) |
| line 5 invariants: both host and saguaro-ling call the shared kernel; Ling's copy deleted in the same commit; same launches, same bits; a fused kernel stays fused; no family that did not use it gets it by default | done - verified per step above (nm symbol flow, byte-identical bodies, purely-additive destination diffs, no other caller of the moved names) |

## Observations (disclosed by the coder, not findings - recorded for the record)

1. Step 3's destination reads "next to iq_embed_rows, not merged into it" (REPORT-ling-kernels-145.md:5-6,
   the commit message). I judge the item done on the plan's own preamble ("the map may be stale: check the
   code first") and line 5, which forbids the literal merge; a future reader looking for an emb_rows inside
   iq_embed_rows will not find one - the pointer is iq_kernels.cu:1098.
2. ling_kernels_test never calls emb_rows (a gap that predates this branch; REPORT-ling-kernels-145.md:126-127
   says so and routes the group's bits through the engine-path card run 4). The owed run list keeps it honest.

## GPU tests left to the manager (none run here; what each must show - the report's list, restated)

1. ling_kernels_test on a CUDA card (sm_75: T4 or P40) and on the RX 9070 XT (gfx1201): every check passing
   as before - the moved router_grouped, all six KDA entries (Test 1 windowed-vs-sequential), argmax_rows_f32 /
   top1_prob_f32 (Test 4), verify_fused_kernels' fused-vs-unfused self-check - alongside the unchanged checks
   (M-RoPE, the WMMA decode, the online softmax, q8k_rows). On the RDNA card this also closes step 4's
   reasoned-not-measured contraction note (the __fmaf_rn-pinned sum-of-squares must match the unfused
   reference bit for bit under clang's device default). The test never called emb_rows (Observation 2).
2. ling_mv_heads_parity_test on the same cards: the shared iq.cu's mv_heads family unchanged as saguaro-ling
   links it (it was already shared; the run confirms the maya_kernels additions did not disturb it).
3. The four parity harnesses whose destination files changed - router_sigmoid_parity, glm_kda_parity,
   quantize_act_parity, sampler_parity (plus iq_parity for step 3) - built by the coder, run on a card: their
   existing pins against the host references must pass unchanged (the moves are additive to those files).
4. One host chat at the old speed (MAP-ling step A's card column, after 1-2): the model host serving Ling on
   the moved kernels at the speed the old program ran (decode of one chat, then two, then prompt reads -
   RULES' measures; no family may lose). This is also the only path that exercises the moved emb_rows group.
5. Integration (not owed to this branch): the full HIP sweep (668 files) and the full builds, once (RULES line 4).

## Gates re-executed here (CPU-only, no GPU of any kind; logs under scratch/rv/)

- CUDA build of the changed targets (nvcc 13.1 at /usr/local/cuda-13.1/bin/nvcc, arch 75, -j 6, nice -n 10,
  my own fresh configure scratch/rv/cuda145): saguaro-model, saguaro-ling, ling_kernels_test, then
  ling_mv_heads_parity_test + the four CPU test binaries - 215/215 + 11/11 steps rc 0, re-run "no work to do",
  zero warnings in any of the branch's files (the build's warnings are all pre-existing, outside it:
  glm_fast.cu, glm_ffn.cu, weights.cpp and friends). nm proofs above. (scratch/rv/build_targets.log,
  scratch/rv/build_tests.log, scratch/rv/configure.log)
- HIP syntax of the changed files: my own one-time configure through tools/hip_syntax_check.py's own
  prepare()/run_configure() (rocm-7.1-syntax at /data/llm/toolchains, ggml pin 3cf03257 at
  /data/llm/toolchains/llama.cpp-3cf03257, gfx1201 - the sanctioned toolchains; 759-entry database,
  scratch/rv/hip145), its full sweep NOT run (RULES line 4 - integration runs it once); then the tool's own
  entry_command conversion to -fsyntax-only on the six changed compile units (the five shared .cu +
  src/ling/ling_kernels.cu - the changed headers are parsed through them: ling_kernels.cu includes
  ling_kernels.cuh, which includes all five hpp, and each moved kernel's .cu includes its own hpp): 6/6 rc 0,
  quantize_act.cu's entry carrying its -ffp-contract=off. The pure-CPU test files carry no database entry
  under MAYA_BUILD_TESTS=OFF and are covered by the ctest entries below. (scratch/rv/hip_check.py,
  scratch/rv/hip_check.log)
- The six CPU ctest entries, one at a time, all passed: ling_unit_test, ling_mv_heads_test, ling_capture_test,
  ling_yarn_test (44,000 checks), kernel_symbol_duplicates, program_symbol_duplicates (the two symbol gates
  over the built archives and saguaro-model's link line). (scratch/rv/*.log)
- tools/check_env_ban.py rc 0 (3,173 reads, all in the allowlist - the branch adds no env read);
  tools/names_check.py --check rc 0 (2,470 names / 4,034 sites, no unclassified occurrence, no stale row).
  (scratch/rv/check_env_ban.log, scratch/rv/names_check.log)
- The full ctest suite was NOT run here and cannot be on this host: the GPU entries would launch on cards
  where the production server runs (no GPU use of any kind), and the suite's CPU entries beyond the six above
  sit far from the change; RULES line 4 puts the full builds and the sweep at integration, as it does the
  card runs.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree, verified - no plans/
dir); ref/RULES.md 1.4.1 checked instead (line 4: only the touched targets built at <= 6 jobs under nice -n 10,
CPU tests close to the change, HIP only the changed files through the check tool's own one-time configure the
sweep not run here, the report saying exactly what a card run must show; the 12-28 additions: no new env read -
check_env_ban rc 0; the REPORT/PLAN/REVIEW-RESULT named-path commit pattern the coder disclosed and this review
follows), ref/PORTS.md's goal (one set of kernels for all families - the branch's own purpose) and the brief's
D-069 checked; review_lint OK.

Review hygiene: REVIEW-RESULT.md the only file written and committed (named path, git add -f past the shared
git-dir's exclude - the standing trio pattern the manager's merge drops; the coder's REPORT is tracked the same
way, disclosed at REPORT-ling-kernels-145.md:156-158); no code edited, nothing else committed; scratch/rv/ for
every log, the HIP driver and the two build directories; relative paths only in commands, the only paths outside
the worktree the sanctioned toolchains (nvcc 13.1, rocm-7.1-syntax, the ggml pin) and /proc reads of my own
build's processes; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; the plan's test modules run one
at a time; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By / Claude-Session /
Assisted-by lines; no git add -A; nothing pushed (the manager's job - the branch's local commits satisfy the
plan).