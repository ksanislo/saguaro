VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - int-nc0 (NemoChonk N0 integration onto the 1.4 line), at 04fc5f4f7

Read-only review of `git diff 15f9eb39635c834d45321bb74247a52a914f4502..HEAD` (five commits on the base:
the merge fa151a0aa, the three review-nit folds 250f4e7c5 / 3467d8e9a / e3d88a66f, the report 04fc5f4f7;
the merge carries saguaro/q1-nc-n0-11's own history, reviewed MERGE-WITH-NITS at 2ad943c59 and not
re-litigated here) against PLAN-int-nc0.md (incl. the MANAGER NOTE 12-20), REPORT-int-nc0.md and the refs
they name. 14 files, +479/-64: models/nemochonk/** (ten files), tools/hip_syntax_check.py, .gitignore,
the report. Nothing under serve/, engines/, src/ or include/ moves, so serve/qfn_engine.py (generated) is
untouched and the engine surface is untouched. All by Ken Sanislo, no attribution trailers on the five,
no push, clean tree. Every check the plan names that is runnable here was re-run by this review first-hand
(CPU-only: nvcc/ROCm-clang builds and -fsyntax-only, ctest); nothing that touches a GPU was run.

## The merge and its four content conflicts

- **models/nemochonk/CMakeLists.txt** - HEAD's union kept whole, verified by target-set comparison: every
  add_executable/add_library the n0-11 tip (2ad943c59) declares is present at HEAD, and HEAD adds the
  n0-2 loader, n0-8 lane, n0-9 dense, n0-10 mtp targets and nemochonk_describe the branch predates. The
  14-test python3-absent WARNING names all fourteen fixture-dependent tests (CMakeLists:216-220).
- **models/nemochonk/moe/moe_gpu.cu** - the two sides verified unioned, not merged by eye: the diff vs the
  n0-7b tip (073e0ca3e) is 97 lines and equals the diff vs the base exactly, i.e. HEAD = the n0-7b file +
  n0-11's change set and nothing else; the branch's own changes (the moe_tune.hpp include, the
  blockDim.x-striding loops, the expert item split, the router's nw fix, the thr reads) are all present in
  that 97. The 7b dispatch stands: launch_expert_down carries all nine type branches (MXFP4, IQ3_S, Q2_K,
  IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ2_S, Q8_0 fallback) under n0-11's dim3(nexp, isplit) grid, and
  moe_gpu.cu:670's up_ok is the expanded type list. The split is contiguous and disjoint (lo/hi slice
  offsets[e]..offsets[e+1] by gridDim.y; items are unique (t,j) pairs, so the slot writes are disjoint);
  every barrier is block-uniform (counts[e] and lo/hi are block-uniform; an empty slice skips the loop
  with no barrier left dangling); the router's red_v/red_i are kWarps-sized and nw = blockDim.x >> 5 is
  <= 8 for every table block (all <= 256 = the launch bounds). Default shape {256, 1} reproduces N0.7's
  launches exactly (256 threads = kThreads, isplit 1 = the whole-list block).
- **models/nemochonk/tests/moe_parity_test.cpp** - both additions kept: the branch's shape_table() and the
  base's iqxxs() (n0-7b); main() calls both (moe_parity_test.cpp:863). The test diff is pure addition
  (+21, 0 deletions) - no assertion weakened, nothing turned from answered to refused.
- **tools/hip_syntax_check.py** - the base's QFN machinery and two-count summary kept whole (the diff vs
  the base is the 6-line models-arm split and nothing else); the split matches the CMake seats
  (models/nemochonk/moe/ -> NEMOCHONK_MOE_GPU=1 = nemochonk_moe, CMakeLists:57; the rest of models/ ->
  NEMOCHONK_BACKEND_HIP=1 = nemochonk_kernels, CMakeLists:39 - the define the HIP build sets, so
  gdp_chunk.cu's HIP tier is the one syntax-checked). The tool's own test module passes at HEAD: 15/15.
- **models/nemochonk/kernels/gdp_chunk.cu** - the base's int-14j include fix (cuda_fp16.h under HIP too,
  gdp_chunk.cu:35) stands beside the branch's gdp_half split (:67-75); Ws::tm is gdp_half and the Sm75
  allocation sizes with sizeof(gdp_half), so the host struct and the device type agree per backend.
- **Task papers** - no tracked task papers at the repo root at HEAD (git ls-files: only REPORT-int-nc0.md,
  the integration report itself); the merge commit's message records the git rm --cached the plan names.
- **Feature OFF** - the three shape tables' entry 0 is the library's own launch on each kernel (gdp
  {64, 128, 32} = N0.4's, mqa 256 = kMqaBlock, moe {256, 1} = N0.7's), and the CPU lane / host cores are
  untouched by the diff, so the default path is the prior behaviour line for line.

## MANAGER NOTE 12-20 (binding)

- "In moe_gpu.cu launch_expert_down KEEP the 7b dispatch (IQ2_XXS/XS/S, IQ1_S, IQ3_XXS) and add n0-11's
  change on top" - done, verified above: the nine-branch dispatch stands with n0-11's grid/threads on top;
  taking the branch's 4-type chain would have dropped the five IQ formats, and it did not.
- "The moe_parity test must cover every format afterwards" - done: encodings() pins row_bytes for eight
  types (moe_parity_test.cpp:166-173), q2k() is the full Q2_K parity (dense_mm / expert_up / expert_down
  and the synthetic layer), iqxxs() walks the five IQ types (kIqTypes:612) with known-answer decodes and
  random-row matmul parity against a naive f64 view, MXFP4 and Q8_0 ride the synthetic layers; 11601
  checks, 0 failed (re-run direct by this review).

## The checks re-run first-hand (CPU-only; logs under scratch/review-*)

Host load was 100-138 from other tenants throughout (the coder's run saw 40-48); everything below still
ran to completion, nice -n 10, -j 16, cards hidden (CUDA_VISIBLE_DEVICES=), no GPU program run.

1. **CUDA sm_75 ninja** - fresh configure + engine build into scratch/review-build-cuda: rc 0, 249 files;
   11 `warning:` lines, every one in an engines/qfn core file the merge never touched (layer.cpp, verify.cpp,
   conversation_file.cpp, generate.cpp - pre-existing engine warnings; the per-file set differs from the
   coder's 16 because their build carried the test targets too), zero in any merge-touched file. Then the
   merge-relevant family targets: nemochonk_kernels / nemochonk_moe / nemochonk_mtp + the three tests the
   merge touched, rc 0 - all ten family .cu (gdp, gdp_chunk, dsa, dsa_launch, mqa, mqa_launch, mm, hc,
   moe_gpu, mtp) through nvcc 13.1, 0 warnings. Scope note: the other 17 test targets are merge-untouched
   .cpp (the test diff is additive in three files only) and build + pass in the CPU build below; the
   coder's full 750-target build stands as their record.
2. **CPU ctest -L nemochonk** (the plan's "NemoChonk's CPU tests must pass") - fresh CPU build
   (scratch/review-build-cpu, Ninja, -DMAYA_BUILD_TESTS=ON): 377 steps rc 0, 0 errors. ctest -L nemochonk:
   21/21 passed, 0 failed (73.73 s*proc serial, cards hidden). The three merged modules re-run direct:
   nemochonk_moe_parity_test 11601 checks 0 failed, nemochonk_mqa_test 913/0, nemochonk_gdp_chunk_gate_test
   ok - the report's figures to the digit.
3. **HIP syntax check** - the brief's exact command (python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
   -j 16): rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201", 0 FAIL.
4. **check_non_linux** - rc 0: "33 of 33 source(s) checked", 642 backend entry points declared / 564
   called / all defined in every backend (CUDA, HIP, Metal), SAGUARO_GGML_DIR at the toolchain. The two
   SKIPs are the documented pair (pool.cpp, generate.cpp), both outside every merged hunk.
5. **check_env_ban** - rc 0: "3132 reads, all in the allowlist (2281 pairs)". The merge adds no env read.
6. **The five gen_* --check** - all rc 0 (gen_env_switch_table, gen_kernel_registry, gen_region_map,
   gen_settings_doc, gen_tuning_table): the generated files are in sync, and serve/qfn_engine.py is
   untouched by the diff.
7. **serve + tools suites** - relied on the coder's record, not re-run here (55 min at their load, hours
   at this one; the merge touches no serve/, engines/ or src/ path, and the tools suite's one merge-relevant
   module - tools/test_hip_syntax_check.py, for the only tools/ file the diff moves - was re-run: 15/15 OK).
   The record: serve 2528 tests OK skipped=24, zero FAIL/ERROR; tools 3958 tests, 3871 ok, 85 skipped,
   2 failed = the two test_rename_upstream.RealTree worktree checks, in files the merge never touched.

No card time was taken: no GPU test binary run, the engine binary built and never executed, no nvidia-smi
or NVML load; the nvcc / ROCm-clang activity is build and -fsyntax-only only.

## Findings, by severity

No correctness bug found; no weakened assertion; no test turned from answered to refused; no lock, thread
or stdout hazard (the diff adds no threading or locking - the three shape slots are write-once load-time
statics, the report's owed I1, already routed); no path outside the repo and no secret in the code (the
report's toolchain paths are the plan's own, arguments to its commands); commit hygiene clean (five
commits, named paths, no attribution trailers, no push). No N findings. The three items below are
confirmations of disclosures the coder's report already raises - they are the manager's calls, not defects
of the merge:

- **I1** (report open question 1): the plan's "merge with --no-ff, in order" for the ten branches is
  satisfied by the base - all twelve tips (nc-n0-1..10, 7b-iq2xxs, n0-11) were verified ancestors of HEAD
  independently of the report; git creates no merge commit for an already-merged branch ("Already up to
  date" by design), and the int-14k precedent ("satisfied by the base, no action taken") stands. The plan's
  substance - every branch's code on the 1.4 line - is complete and verified; whether empty --no-ff commits
  recording the order are wanted anyway is the manager's call (the report offers them on request).
- **I2** (report open question 3): REPORT-int-nc0.md is tracked at the root, force-added past the shared
  clone's info/exclude (the house pattern, int-14o's open question 5); test_repo_tidy re-run after the
  fact would name it and this review's file. The rc-final untracking stays the manager's call.
- **I3** (report open question 2, verified here): the plan's "known failures as int-14n's REPORT" names a
  document that exists in no tree and no history (git log --all over REPORT-int-14n.md is empty; the base's
  root carries no REPORT-int-14* file). The coder's substitute - REPORT-int-14o's record, taken on int-14n's
  tip - is the nearest available and is disclosed; the two failures this run hit match it exactly and live
  in files the merge never touched.

## Plan conformance

| # | PLAN-int-nc0.md requirement | status |
|---|---|---|
| 1 | Base: saguaro/q1-int-14n, its newest tip (:2) | done - the diff starts at 15f9eb3963, the local tip carrying the test_priority race fixes (the report records the remote's q1-int-14n one step behind at b782e8616) |
| 2 | Merge with --no-ff, in order: nc-n0-1..10, 7b-iq2xxs after nc-n0-7, nc-n0-11 last (:3-4) | done - n0-11 merged --no-ff at fa151a0aa (Merge: 15f9eb396 + 2ad943c59); the other ten + 7b verified ancestors of the base (all twelve tips are ancestors of HEAD; git's "Already up to date" on them is by design - int-14k precedent; the empty-commit question is the manager's, I1) |
| 3 | All eleven reviews passed; fold the one-liner nits, list the others owed in REPORT-int-nc0.md (:4-6) | done - all twelve branch-tip reviews read from history at MERGE / MERGE-WITH-NITS; three one-liners folded and verified present (250f4e7c5 mtp.hpp comment, 3467d8e9a moe_tune.hpp trailing newline, e3d88a66f .gitignore ref/ re-include - git check-ignore rc 1 after); the already-in-base nits verified no-action; seven owed items listed, spot-checked against the review files (n0-5 N6/I1 and n0-9 N2 match their reviews' own routing) |
| 4 | Resolve onto 1.4's structure; NemoChonk code under its family dir per ref/PLAN-nemochonk.md and ref/DECISIONS-ken-nemochonk.md (:6-7) | done - both refs present in the tree; every changed file is models/nemochonk/** plus tools/hip_syntax_check.py, .gitignore and the report; nothing lands outside the family dir |
| 5 | Task papers at the repo root: git rm --cached in the merge commit (:7) | done - no tracked task papers at HEAD (git ls-files); the merge commit's message records the removals |
| 6 | CUDA sm_75 ninja (:8) | done - re-run first-hand: fresh engine build rc 0 (249 files, 0 warnings in any merge-touched file); the family libraries + the three touched tests rc 0 with all ten family .cu through nvcc 13.1 |
| 7 | CPU ctest - NemoChonk's CPU tests must pass (:8) | done - re-run first-hand: fresh CPU build 377 steps rc 0; ctest -L nemochonk 21/21; the three merged modules direct: 11601/0, 913/0, gate ok - the report's figures to the digit |
| 8 | HIP syntax check (:8-9) | done - re-run first-hand with the brief's exact command: rc 0, src/ 101 of 101 + engines/qfn 82 of 82 clean for gfx1201, 0 FAIL |
| 9 | check_non_linux (:9) | done - re-run: rc 0, 33/33, 642 declared / 564 called / all defined in CUDA + HIP + Metal; the two SKIPs are the documented pair |
| 10 | env_ban + gen_* --check (:9) | done - re-run: env ban rc 0 (3132 reads / 2281 pairs); all five gen checks rc 0 |
| 11 | serve + tools suites, known failures as int-14n's REPORT (:9) | done (coder's record; not re-run here - see the checks section and I3) - serve 2528 OK skipped=24; tools 3871 ok / 85 skipped / 2 failed = the disclosed known set; the merge-relevant tools module (test_hip_syntax_check) re-run: 15/15 |
| 12 | No card time (:9) | done - no GPU test binary run, the engine built and never executed, no nvidia-smi/NVML load; this review ran nothing on a GPU either |
| 13 | Commits on the local branch (the manager pushes); plain messages, no attribution lines (:10) | done - five commits, named paths, no trailers (verified over the range), no push |
| 14 | MANAGER NOTE: keep the 7b dispatch in launch_expert_down, add n0-11's change on top; the four conflict files resolved (NOTE 12-20) | done - verified line by line above: nine-branch dispatch + n0-11's grid/threads, CMakeLists union, both moe_parity additions, the hip_syntax_check arm split matching the CMake defines |
| 15 | MANAGER NOTE: the moe_parity test must cover every format afterwards | done - eight-type encodings + Q2_K full + five-IQ known-answer/random-row parity + MXFP4/Q8_0 synthetic layers; 11601 checks 0 failed (re-run direct) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the merge adds no
runtime/engine/spec surface - family kernels, tests, one tool's arm split, .gitignore; the plan's own checks
were re-run directly by this review).

## GPU / card work owed to the manager

Nothing in this review touched a GPU. REPORT-int-nc0.md's owed list (its nine items) stands, re-read and
confirmed against the code at this HEAD: the N0.11 card batch (the timing sweep over the three set_shape
toggles in one load, the per-candidate VGPR/LDS/occupancy, the real HIP build + alternate shape entries),
the real-weight NC BAR seams, the device execution past blockDim 1 behind the device-memory harness, the
avx2/avx512 CPU-lane tiers, the WMMA-MoE scoping call, the Q5 scoping flag, the dense K-quant scope call,
the inherited n0-5/6/7/9 card obligations, and the toolchain-location confirmations.

## Run discipline

CPU only throughout: no GPU test binary run, no engine run, no nvidia-smi as a command, no NVML load. Stayed
inside the worktree; relative paths only, the plan's own toolchain paths and the venv python
(/opt/llm/saguaro/.venv/bin/python) as arguments to its commands, nothing read or listed outside them. Temp
files and logs under scratch/ (scratch/review-*: the two build dirs, the configure/build/ctest/hip logs).
No cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; named-path adds only (never
git add -A); no Co-Authored-By / Claude-Session / Assisted-by lines; no push. REVIEW-RESULT.md the only file
written and committed (force-added past the shared clone's info/exclude, the house pattern - I2); no code
edited; tools/review_lint.py run on this file.