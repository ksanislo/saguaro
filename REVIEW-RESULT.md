MERGE-WITH-NITS

# REVIEW-RESULT.md - int-gl0a: Muse Glimmer GL0 integration, first part, onto the 1.4 line

Read-only review of `git diff 15f9eb396..HEAD` (50 files, +10157/-18; the +202 line report included) against
PLAN-int-gl0a.md and REPORT-int-gl0a.md. The integration merges the nine GL0 job branches onto the q1-int-14n tip,
drops the task papers per the plan's rule, and keeps the Q15 layout. Every plan-named check was re-run first-hand by
this reviewer (CUDA sm_75 ninja build, all 18 glimmer ctest modules one at a time, the plan's exact HIP syntax check
command, check_non_linux, check_env_ban, the five gen_* --check, the tools/glimmer suite) - all green, CPU-only or
compile-only; no GPU binary, engine or nvidia-smi run. Verdict MERGE-WITH-NITS: no correctness bug, no required item
unmet, the nits below are informational / pre-existing / manager-flagged follow-ups.

## Checks re-run first-hand (this reviewer, this worktree)

- **CUDA sm_75 ninja** - fresh configure scratch/review-build-cuda (cmake 3.31, Ninja, -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON):
  817/817 targets, rc 0, zero errors. All five glimmer .cu sources compiled (maya_kernels' glimmer_attn.cu +
  glimmer_linear.cu objects present; glimmer_kernels' glm_attn.cu.o, glimmer_head's head.cu.o, glimmer_tp's
  glm_tp.cu.o linked), every glimmer test and both parity tests linked. Compile + link only; no binary run.
  (The report's "123/123" is the coder's pre-existing build dir's count; a fresh full build is a superset - green.)
- **CPU ctest, all glimmer modules, one at a time** (fresh scratch/review-build-cpu, 417/417 rc 0): 18/18 pass -
  glimmer_fixtures, glimmer_ref_test (246 checks 0 failed; head 1.18e-07 / embd 7.05e-08 / q 1.34e-07 - the report's
  figures exactly), glimmer_loader_test, glimmer_loader_py, glm_attn_ref_test, glm_kv_fmt_test, glm_ring_test,
  glm_rows_test, glm_fake_host_test, glimmer_linear_test, glimmer_linear_fixture_test, glimmer_linear_parity,
  glimmer_head_test, glimmer_head_fixture_test (102 checks 0 failed; worst rel 1.51e-07 at the 1e-5 bar, q8_1
  5.4e-03 at 0.1 - exact), glimmer_attn_parity, glm_tp_split_test, glm_tp_comm_test, glm_tp_layer_test.
- **HIP syntax check, the plan's exact command** (tools/hip_syntax_check.py --rocm rocm-7.1-syntax --ggml
  llama.cpp-3cf03257 --arch gfx1201 -j 16): rc 0 - src/ 106 of 106 and engines/qfn 82 of 82 clean for gfx1201, the
  report's figures exactly. (The tool's glob covers src/ + engines/qfn, not models/glimmer - the known lineage gap;
  the family .cu files are nvcc-verified in the CUDA build above, and the diff's -I models addition lets a named
  family file be checked.)
- **check_non_linux** (--ggml-dir the in-worktree build's ggml checkout): rc 0 - 642 kernel entry points declared,
  564 called, all defined in every backend (CUDA, HIP, Metal); the designed pool.cpp skip stands.
- **check_env_ban**: rc 0 - 3132 SAGUARO_* reads, all in the allowlist. The merges add no env read.
- **gen_* --check, all five** (gen_env_switch_table, gen_kernel_registry, gen_region_map, gen_settings_doc,
  gen_tuning_table): rc 0 - the generated files, including include/saguaro/config/kernel_registry_generated.hpp,
  are generator-consistent after the merges; tools/test_kernel_registry.py OK.
- **tools/glimmer suite, one module at a time**: test_grade OK (both arms of the 12-20 ruling); test_fixtures OK
  (2 skipped by design - the two-run reproducibility checks need a CPU llama.cpp build under scratch/, the manager's
  batch; the equality is enforced in code at goldens.py's real()); test_loader OK with --describe-bin (no skips, the
  ctest condition); test_q4k_dequant skipped by design (the real slice + CPU llama.cpp build live outside this
  worktree - the manager's real-slice batch; q4_k_decode's bit-equality to llama.cpp 3cf03257 was verified
  first-hand by the gl0-1b job and re-verified by that job's reviewer 0662fe03b with a C ground truth on 4096
  synthetic blocks).

## Brief checks

- **Correctness bugs: none found.** The merge resolutions hold: head.hpp's bridge carries all seven public linear
  names including the e01a04f81 gemv_q fix (models/glimmer/kernels/head.hpp:46-52); head_cpu.cpp:19-21 and
  head.cu:26-28 bridge the detail names (dot_f32_act, dot_q81_act, head_epilogue) into glimmer::kernels::detail;
  glm_tp_layer_test.cpp:37-39 bridges gemv / kF32 / swiglu; glimmer_linear_body.inc is the single body under
  GLM_LINEAR_DEVICE (its :36-38 macro split, dots at :370/:392, epilogue at :438) and src/kernels/cuda/
  glimmer_linear.cu:86,97 calls the body's dots. The two carried manager-ruled fixes verified: the 2^-24 scale
  floor exactly at include/maya/kernels/glimmer_attn.hpp:97 and models/glimmer/kernels/glm_kv_fmt.hpp:64,105, with
  the tests deriving it via std::ldexp (src/kernels/glimmer_attn_parity.cpp:50,
  models/glimmer/tests/glm_kv_fmt_test.cpp:56,104) so a wrong literal fails them; C1's null-weight guard at
  src/kernels/cuda/glimmer_linear.cu:144,155 matches rms_norm_kernel's. gguf.q4_k_decode's get_scale_min_k4
  transcription is the collision-free 96-bit packing of the K-quant format (bytes 0-3 low-6 scales + high-2 of
  scales 4-7, bytes 4-7 same for mins, bytes 8-11 split low-4 scales 4-7 / low-4 mins 4-7), matching the two
  recorded bit-equality verifications.
- **Feature OFF unchanged (byte-identical paths):** the diff is additive on every existing surface - root
  CMakeLists.txt appends the two glimmer CUDA sources to maya_kernels' list and the two CPU sources to
  _maya_cpu_sources (CMakeLists.txt:1095-1110, :2879-2883); the registry diff is pure appends (the existing five
  ops' picks untouched, the fat-binary lists unchanged); ref.py's mm() routes only Q4_K weights (the tiny model is
  F32, so GL0.1's path is untouched - glimmer_ref_test reproduces); gguf.py adds one decode branch; goldens.py adds
  subcommands and a run_llama `read` parameter defaulting to True (existing callers unchanged); hip_syntax_check.py
  adds -I models after include/ so it never shadows. serve/qfn_engine.py, serve/, engines/, runtime/ are untouched.
- **Locks / threads / stdout:** no new concurrency surface beyond the already-reviewed gl0-6 Comm (bounded poll
  budget, D-054 one-line-per-member stderr log, caller-serialized single-threaded driver - reviewed at e8b8496d7).
- **Generated files:** serve/qfn_engine.py not in the diff; the one generated file touched,
  include/saguaro/config/kernel_registry_generated.hpp, changed only via tools/gen_kernel_registry.py (--check rc 0).
- **Tests really exercise the change:** the golden-driven fixture tests run the merged bridge call sites (head over
  the bridged linear, the TP layer over maya::kernels), glimmer_linear_parity pins the shared-lane move bitwise
  against the frozen family-local version, and the 18-module ctest run above is the merge resolution's proof.
- **Out-of-repo paths / secrets:** none in any code path the integration's checks run. Two informational defaults
  name the manager's real-slice batch paths - goldens.py's REAL_GOLDENS (/opt/llm/models/.../goldens) and
  test_q4k_dequant.py's slice - both plan-named destinations, read-only, with the in-worktree scratch/ fallback
  (real_goldens_dir()); the suite passes without them. No secrets.
- **Commit hygiene:** zero attribution trailers in the range (Co-Authored-By / Claude-Session / Assisted-by /
  Signed-off grep count 0); named-path commits; the branch is local (pushing is the manager's job per the brief).

## Task papers and layout

- Every merge commit git rm --cached'd the root papers it carried (verified per merge against the second parent:
  BLOCKED.md, REPORT-gl0-1b-real-goldens.md, REPORT-gl0-1b-bar.md, REPORT-gl0-3a-attn-decode.md,
  REPORT-gl0-4-linear.md, REPORT-gl0-4-shared.md, REPORT-gl0-5-head.md, REPORT-gl0-6-tp.md, REVIEW-RESULT.md,
  plus the base's int-14l drops standing - MANAGER-NOTE.md, REPORT-gl0-1-fixtures.md, REPORT-int-14*.md). No
  REPORT-*/REVIEW-*/PLAN-*/BLOCKED* file is tracked at HEAD; the only root papers tracked are the base's
  MANAGER-COMPILE-CHECK.md (the manager's own record, predates this branch) and REPORT-int-gl0a.md (committed with
  add -f as the harness names, the report's own disclosed exception).
- Q15 layout verified against ref/DECISIONS-ken-glimmer.md:39 ("what both need goes in the shared registry, not the
  family" - on disk, untracked): the five shared linear rows + the attn shared pieces live in include/maya/kernels/
  + src/kernels/{cpu,cuda}/ + the registry (10 ops, 16 variants); the family code (INT4-g32 KV format, ring/store,
  RoPE, TP, head) stays under models/glimmer/. The head and TP are family-local per the manager's accepted gl0-4
  pattern (the 5-head review flagged the head for the shared-lane follow-up).

## Plan conformance

The plan is prose, not numbered rows; each requirement clause it names, with the commits that satisfy it:

| # | Plan requirement | Status | Where |
|---|------------------|--------|-------|
| 1 | Base saguaro/q1-int-14n, fetched, newest tip | done | 15f9eb396 is the branch point; the local tip is the newest (the remote-tracking ref is its ancestor - REPORT §Base) |
| 2 | Merge the nine branches with --no-ff, in the plan's order | done | 1d38ceb9e, 12c6cbd2a, 89eeb675f, af92f6114, 1d20d8af9, f8909c523, 7835ce0b3 in order; fixtures + loader are ancestors of the base so git creates no commit for an ancestor tip - their content (tools/glimmer, models/glimmer loader/ref, the tiny goldens, the describe CLI) is in the tree from the base, verified present |
| 3 | Conflicts resolve to the later job's version unless the later job only inherited | done | each of the 7 conflict calls documented in REPORT §Each conflict call; the tree builds and all 18 ctest modules pass on it (above) |
| 4 | Task papers git rm --cached in the merge commit | done | verified per merge (diff against the second parent); none tracked at HEAD |
| 5 | Glimmer code under models/glimmer/, shared kernels in src/kernels + the registry (Q15) | done | layout verified above; the registry regenerated via its generator |
| 6 | GL0 is CPU/correctness: no card time | done | every check above is CPU-only or compile-only; no GPU binary run |
| 7 | Checks: CUDA sm_75 ninja + CPU ctest (all glimmer tests), HIP syntax check, check_non_linux, env_ban + gen_* --check (incl. gen_kernel_registry), tools suite (tools/glimmer tests) | done | all re-run first-hand by this reviewer, all green (above); test_q4k_dequant skips by design here - its real-slice input is the manager's batch, outside the worktree, and its substance was verified in the gl0-1b lineage |
| 8 | REPORT-int-gl0a.md: each conflict call | done | REPORT §Each conflict call (7 entries) |
| 9 | Commits on the local branch; plain messages, no attribution lines | done | 0 attribution trailers in the range; the branch is local (the manager pushes) |

The plan names no PLAN-UPDATE or RCA as binding beyond ref/DECISIONS-ken-glimmer.md Q15 (verified above); the
12-20 rulings the lineage carries are implemented in the merged branches themselves and verified in the tree
(REAL_BARS 4.5e-2 + grade_pass at tools/glimmer/goldens.py, the 2^-24 floor, C1's guard).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent - no plans/ dir; this
integration merges already-reviewed branches and adds only CMake source lists, registry appends and additive tool
code, no runtime/engine/spec surface; the plan's own binding rules - Q15 layout, the task-papers rule, --no-ff
order, no card time, the CUDA sm_75 + gfx1201 checks, named-path commits, no attribution, no push - verified
directly).

## Nits / observations (do not turn the verdict)

1. goldens.py lacks a trailing newline (pre-existing; recorded at 0662fe03b).
2. The HIP tool's default glob still misses models/glimmer - the lineage's standing follow-up (REPORT §GPU item 3);
   the family .cu files are nvcc-verified by this review's CUDA build, and the diff's -I models addition covers
   naming them.
3. The head stays family-local although DESIGN-glimmer-shared.md:37 marks it shared - the manager's accepted gl0-4
   pattern; the shared-lane follow-up (head + its registry variants) remains open (REPORT open question 3).
4. .gitignore:36 (/models/*) does not re-include models/glimmer - new family files need add -f; left as the base
   has it (REPORT open question 2).
5. MANAGER-NOTE.md's drop stands (the base's int-14l drop; not in the plan's drop list; the merges kept it out) -
   REPORT open question 1, the manager's call.
6. The two vacuous merges produced no commits (git refuses to merge an ancestor tip even with --no-ff); if empty
   merge commits are wanted as landmarks they can be added - REPORT open question 5.

## GPU / card work owed to the manager (not run here - none is a review item)

The report's batch stands: on-card parity for the attn / linear (incl. C1) / head (incl. q8_1 bit-exactness) / TP
kernels from the CUDA test binaries built here; the real-slice end-to-end (check-real + grade() at 4.5e-2 + 1.2x,
test_q4k_dequant on the real slice, the two-run reproducibility); the family .cu HIP glob follow-up; the engine
build's registry test + the read/MMQ benchmark batch.

REVIEW-RESULT.md the only file written and committed (named-path add -f past the shared exclude, the house
pattern); no code/plan/config/test/fixture/generated file edited; builds, logs and the fresh configure/build dirs
under the gitignored scratch/; no GPU/engine/nvidia-smi run, no CUDA/HIP test binary executed; relative paths only;
no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session
/ Assisted-by lines; no git add -A; tools/review_lint.py OK (rc 0).