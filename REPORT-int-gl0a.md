# REPORT-int-gl0a.md - Muse Glimmer GL0 integration, first part, onto the 1.4 line

The plan (PLAN-int-gl0a.md): fetch saguaro/q1-int-14n (newest tip), merge the nine GL0 job branches onto it with
--no-ff in the plan's order, drop the task papers the merges carry at the repo root, keep the Q15 layout, run the
plan's checks (CPU-only, no card time), and report each conflict call. Done; every check green. The branch is
local-only (the manager pushes); all eight commits plain, no attribution lines.

## Base and branch state

- Base: saguaro/q1-int-14n @ 15f9eb396 - the local branch tip is the newest (fetched; its remote-tracking ref
  b782e8616 is an ancestor, the local branch carries four unpushed telemetry/test_priority commits on top).
  The worktree branch saguaro/q1-int-gl0a started exactly there.
- The two vacuous merges: saguaro/q1-gl0-1-fixtures and saguaro/q1-gl0-2-loader were already in the base (merged
  into q1-int-14l by e0941933b and 1bc797172, which the 14-line descends from), so `git merge --no-ff` on each
  answered "Already up to date" - git creates no commit for an ancestor tip, and none was forced. Everything the
  plan lists from those two jobs (tools/glimmer, models/glimmer, the tiny goldens, the loader + describe CLI) is
  in the tree from the base.
- The previous interrupted run's leftovers (.merge-rc, MERGE-STATUS.md) were moved to scratch/ untracked.

## The merges, in the plan's order

| # | branch | commit | what it brought |
|---|--------|--------|-----------------|
| 1 | q1-gl0-1-fixtures | (vacuous - already in base) | - |
| 2 | q1-gl0-1b-real-goldens | 1d38ceb9e | gguf.q4_k_decode + q4k_dequant_ref.c, the Q8_K path in ref.py's mm(), the real/check-real goldens runner, test_q4k_dequant.py |
| 3 | q1-gl0-1b-bar | 12c6cbd2a | the manager's 12-20 ruling implemented: check-real at REAL_BARS 4.5e-2 with the measured floor printed, grade()/grade_pass() (4.5e-2 AND 1.2x ref.py's own rel), test_grade.py |
| 4 | q1-gl0-2-loader | (vacuous - already in base) | - |
| 5 | q1-gl0-3a-attn-decode | 89eeb675f | the family attention decode (glm_attn.*), the shared attn pieces (include/maya/kernels/glimmer_attn.hpp + glimmer_decode_body.cuh + glimmer_splitk.hpp, src/kernels/{cpu,cuda}/glimmer_attn.*), five kernel tests + glm_attn_ref_test, the registry's attn variants |
| 6 | q1-gl0-4-linear | af92f6114 | the dense linear layers (linear.*), linear_test + linear_fixture_test, the registry's linear variants |
| 7 | q1-gl0-4-shared | 1d20d8af9 | the five shared linear rows moved to include/maya/kernels/glimmer_linear.{hpp,_body.inc} + src/kernels/{cpu,cuda}/glimmer_linear.*, the frozen family-local reference + the bitwise parity pin, the family's switch to the INTERFACE target, C1's null-weight guard, the registry's five portable variants |
| 8 | q1-gl0-5-head | f8909c523 (+ fix e01a04f81) | the output head (head.*), the two GEMV dots + the epilogue moved into the body, glimmer_head_test + glimmer_head_fixture_test |
| 9 | q1-gl0-6-tp | 7835ce0b3 | the TP library (glm_tp.* + glm_tp_comm.hpp + glm_tp_sum.inc), the three TP tests, and the two manager-ruled fixes this lineage carried: the scale floor corrected to 2^-24 exactly (glimmer_attn.hpp, glm_kv_fmt.hpp + the format test + the attn parity) and C1's sandwich guard |

Fix e01a04f81: the CPU build caught the merge-8 bridge's one missing entry - head_test.cpp's composition check
(head_q == gemv_q + epilogue) calls gemv_q unqualified, so head.hpp's bridge carries it too. One using-declaration;
the call site stays as the job wrote it. The tested tree and the committed tree are the same tree (the fix predates
every build/test run below).

## Each conflict call (the plan asks for these)

1. **1b-real-goldens** - BLOCKED.md and REVIEW-RESULT.md (the gl0-1b review's FIX-FIRST papers) hit modify/delete
   against the base's int-14l drops, and REPORT-gl0-1b-real-goldens.md arrived: all three git rm --cached in the
   merge commit per the plan's task-papers rule (the content stays in git history; copies of the dropped papers are
   under scratch/papers/, untracked). MANAGER-NOTE.md: the branch did not modify it past the merge base, so the
   base's int-14l drop stands and the merge kept it out (see Open questions 1).
2. **1b-bar** - BLOCKED.md (the job's push-blocked note) modify/delete and REPORT-gl0-1b-bar.md: rm --cached, same
   rule. goldens.py/test_grade.py applied cleanly (the branch contains 1b-real-goldens, so the merge was near-linear).
3. **3a-attn-decode** - models/glimmer/CMakeLists.txt: union - the base's GL0.2 describe block and the incoming
   glimmer_kernels (GLIMMER_KERNELS_SRC) library both stand; inside the python3 block both jobs' tests register and
   the no-python3 warning names all five. Neither side replaced the other's work, so nothing was overridden.
   REPORT-gl0-3a-attn-decode.md: rm --cached.
4. **4-linear** - models/glimmer/CMakeLists.txt: the documented 49059a080 / 7382689d9 pattern - the base's
   glimmer_describe + glimmer_kernels blocks stand, the incoming glimmer_linear block renames its source variable
   to GLIMMER_LINEAR_SRC so the two no longer collide, both jobs' tests register, the warning names all six.
   REPORT-gl0-4-linear.md: rm --cached.
5. **4-shared** - three calls:
   - CMakeLists.txt (root): _maya_cpu_sources takes the union (glimmer_attn.cpp from the base's 3a merge and
     glimmer_linear.cpp from this job - both belong in maya_kernels_cpu).
   - models/glimmer/CMakeLists.txt: the later job's GL0.4-shared INTERFACE block replaces the family-local linear
     library (that is the job's own work - the whole point of gl0-4-shared), while the base's loader + 3a blocks
     and tests stand (the 7382689d9 pattern); the warning names all six.
   - The file-location conflict on the six family attn files (glm_attn.cu/hpp, glm_attn_cpu.cpp, glm_kv_fmt/rope/
     store.hpp): a rename-detection artifact - git saw 4-shared's move of linear.* out of models/glimmer/kernels/
     as "the directory was renamed to include/maya/kernels/" and proposed moving the 3a files along. The 4-shared
     branch predates 3a and never held them; the family attn kernels are family-local per Q15 (their shared pieces
     already live in include/maya/kernels/glimmer_attn.hpp + src/kernels), so they were restored to
     models/glimmer/kernels/ and the suggested include/maya/kernels/ copies dropped.
   REVIEW-RESULT.md (the job's MERGE verdict paper) + REPORT-gl0-4-shared.md: rm --cached.
6. **5-head** - the hard one: this job and gl0-4-shared are siblings. The head was written against the family-local
   linear (glimmer::kernels, GL_DEVICE); the shared job had moved that linear to maya::kernels under
   GLM_LINEAR_DEVICE. Resolution - the shared lane's layout stands (taking the head's files wholesale would undo
   gl0-4-shared's move, the parity pin and the registry), the head's own work goes in whole, and the two layouts
   are bridged so every call site of the head's code stays as the job wrote it:
   - include/maya/kernels/glimmer_linear_body.inc: the conflict was the header comment only; it records both jobs'
     backends, and the incoming dots + epilogue (dot_f32_act, dot_q81_act, head_epilogue) take the shared lane's
     GLM_LINEAR_DEVICE macro. The body is now the single source for the linear AND the head's dots, on every backend.
   - head.hpp: includes maya/kernels/glimmer_linear.hpp and bridges the public linear names the head's backends
     and tests call unqualified (gemv_q [the fix], min_n_in, q8_1_bytes, q8_1_row_bytes, quantize_q8_1, supported,
     weight_bytes) into glimmer::kernels.
   - head_cpu.cpp / head.cu / head_test.cpp: include the shared body and bridge the detail names they call
     (dot_f32_act, dot_q81_act, head_epilogue / block_elems, block_bytes, Q81Block, q81_expand) into
     glimmer::kernels::detail via using-declarations; head_fixture_test.cpp needed nothing (no detail references).
   - src/kernels/cuda/glimmer_linear.cu: loses the dots to the body exactly as the job moved them (the call sites
     resolve to the body's); one stale comment name updated.
   - models/glimmer/CMakeLists.txt: both sides' blocks kept - the GL0.4-shared INTERFACE library and the GL0.5
     glimmer_head library; the no-python3 warning names all seven fixture-dependent tests.
   REVIEW-RESULT.md (the job's MERGE-WITH-NITS paper) + REPORT-gl0-5-head.md: rm --cached.
7. **6-tp** - this lineage merged 4-linear family-local (pre-move) and never saw gl0-4-shared, so:
   - models/glimmer/CMakeLists.txt: the tree's evolution stands (the GL0.4-shared INTERFACE linear, the loader,
     the 3a / 4-shared / 5-head blocks and tests) and the job's own additions go in whole - the GLIMMER_TP_SRC
     library block and the three TP test blocks. Its family-local GL0.4 linear block is superseded by the shared
     lane it never saw (the plan's "unless the later job only inherited": its linear content is inherited 4-linear,
     which the tree holds in evolved form).
   - include/maya/kernels/glimmer_linear.hpp + src/kernels/cuda/glimmer_linear.cu: the C1 note and the C1 guard
     arrive a second time from this lineage in a different wording; the tree's forms stand (the review's C1 note
     naming the parity test; the wrapped guard lines) - the code is identical, nothing was lost.
   - models/glimmer/tests/glm_tp_layer_test.cpp: written against the family-local linear, so its
     glimmer/kernels/linear.hpp include becomes maya/kernels/glimmer_linear.hpp and gemv / kF32 / swiglu get
     using-declaration bridges; the call sites stay as the job wrote it. The TP kernels themselves needed nothing
     (glm_tp_sum.inc is the job's own body; the Comm headers are the runtime's exec::Comm, present in the base).
   REPORT-gl0-6-tp.md + REVIEW-RESULT.md (the job's MERGE-WITH-NITS paper): rm --cached.

## Task papers

Per the plan's rule, every merge commit git rm --cached'd the root papers it carried: REPORT-gl0-1b-real-goldens.md,
REPORT-gl0-1b-bar.md, REPORT-gl0-3a-attn-decode.md, REPORT-gl0-4-linear.md, REPORT-gl0-4-shared.md,
REPORT-gl0-5-head.md, REPORT-gl0-6-tp.md, REVIEW-RESULT.md (x3: the 1b, 4-shared, 5-head, 6-tp papers - four),
BLOCKED.md (x2: the 1b review's and the 1b-bar job's). No REPORT-*/REVIEW-*/PLAN-*/BLOCKED* file is tracked
anywhere in the tree (tools/test_repo_tidy.py's pattern holds); the dropped copies are under scratch/papers/
(untracked) and git history keeps them all. PLAN-int-gl0a.md and this report are covered by the shared
info/exclude patterns and stay out of the tree except this report, committed with add -f as the harness names.

## Layout (Q15, ref/DECISIONS-ken-glimmer.md)

Verified: the family code stays under models/glimmer/ (kernels/glm_attn.*, glm_kv_fmt/rope/store.hpp, glm_tp.*,
head.*, loader/, ref/, tests/, CMakeLists.txt); the shared kernels are in src/kernels/ (cpu/glimmer_attn.cpp,
cpu/glimmer_linear.cpp, cuda/glimmer_attn.cu, cuda/glimmer_linear.cu, glimmer_attn_parity.cpp,
glimmer_linear_parity.cpp, glimmer_linear_local_ref.hpp) with the shared headers in include/maya/kernels/
(glimmer_attn.hpp, glimmer_decode_body.cuh, glimmer_splitk.hpp, glimmer_linear.hpp, glimmer_linear_body.inc) and
the registry generated (include/saguaro/config/kernel_registry_generated.hpp, generator-consistent -
gen_kernel_registry.py --check rc 0, no hand edits; it auto-merged cleanly across 3a + 4-shared). The head and the
TP library stay family-local - the manager's accepted gl0-4 pattern (the 5-head review flagged the head for the
shared-lane follow-up; the 6-tp review noted the TP placement is the ruled Q7 pattern). serve/families/glimmer.py
and serve/glimmer_encoding.py are base GL1-wiring content (gl1-4, 8fb981217), untouched by these merges.

Diff vs base: 49 files, +9955/-18.

## Checks run (all CPU-only; nice; -j 16 where the check names it; no GPU binary, engine or nvidia-smi run)

- **CPU build** (scratch/build-cpu, cmake 3.31 + Ninja, g++ 14.2, MAYA_BUILD_TESTS=ON): every glimmer target and
  test built, rc 0, zero errors.
- **CPU ctest, all glimmer tests, one module at a time** (16 glimmer-labeled + the 2 parity tests, which carry no
  label - run explicitly): ALL PASS. The figures the jobs' reviews recorded, reproduced:
  - glimmer_fixtures: passed (the tiny GGUFs + slice + goldens regenerate).
  - glimmer_ref_test: 246 checks 0 failed (68 seams; head 1.18e-07, embd 7.05e-08, q 1.34e-07).
  - glimmer_loader_test: passed; glimmer_loader_py: passed (14 tests, no skips, the CLI driven end to end).
  - glm_attn_ref_test: 23 checks 0 failed; worst rel fused 4.41e-07 (bar 1e-05).
  - glimmer_linear_test: passed; glimmer_linear_parity: passed; glimmer_linear_fixture_test: 94 checks 0 failed
    (worst rel 4.55e-07 trunk / 3.29e-07 slice at 1e-5; q8_1 2.96e-02 at 0.1).
  - glimmer_head_test: passed; glimmer_head_fixture_test: 102 checks 0 failed (worst rel 1.51e-07 at 1e-5;
    q8_1 5.4e-03 at 0.1).
  - glm_kv_fmt_test 7717 checks 0 failed; glm_ring_test 1049114 checks 0 failed; glm_rows_test, glm_fake_host_test:
    passed; glm_attn_parity: passed.
  - glm_tp_split_test, glm_tp_comm_test, glm_tp_layer_test: passed (the layer test 0.43 s - the 16980-check suite).
- **CUDA sm_75 ninja build** (scratch/build-cuda, nvcc 13.1 at the plan's path, CMAKE_CUDA_ARCHITECTURES=75 ->
  --generate-code=arch=compute_75,code=[compute_75,sm_75], -j 16): 123/123 targets, rc 0, zero errors, compile +
  link only (no binary run). All five glimmer .cu sources compiled: src/kernels/cuda/glimmer_attn.cu,
  src/kernels/cuda/glimmer_linear.cu, models/glimmer/kernels/glm_attn.cu, head.cu, glm_tp.cu. The log's 9 warnings
  are all pre-existing src/core/weights.cpp format warnings (the same 9 the gl0-4-shared review recorded); zero
  from any file the merges touched.
- **HIP syntax check** - the plan's exact command (tools/hip_syntax_check.py --rocm the 7.1-syntax toolchain
  --ggml the 3cf03257 checkout --arch gfx1201 -j 16): rc 0 - src/ 106 of 106 and engines/qfn 82 of 82 HIP
  compiles clean for gfx1201. (Known gap, every job's review noted it: the tool's glob covers src/ + engines/qfn,
  not models/glimmer - the family .cu files are nvcc-verified here, their hipcc syntax is the follow-up's.)
- **check_non_linux** (--ggml-dir the toolchain checkout): rc 0 - 642 kernel entry points declared, 564 called,
  all defined in every backend (CUDA, HIP, Metal); the tool's designed named skips (pool.cpp in the non-Linux
  stub world; generate.cpp for the Mac-only SDK header).
- **check_env_ban**: rc 0 - 3132 SAGUARO_* reads, all in the allowlist; the merges add no env read (CFG-2 clean,
  as every job's review held).
- **gen_* --check** (all five): gen_env_switch_table, gen_kernel_registry, gen_region_map, gen_settings_doc,
  gen_tuning_table - all rc 0; the generated files are generator-consistent after the merges.
- **tools suite (tools/glimmer tests), one module at a time**:
  - test_grade: 12 tests OK (the 1b-bar ruling's both arms, the boundaries, the error paths).
  - test_fixtures: 12 OK, 2 skipped by design ("no CPU llama.cpp in scratch/" - the two-run reproducibility
    checks; the manager's llama.cpp batch, the equality enforced in code at goldens.py:277).
  - test_loader: 14 OK no skips with --describe-bin (the ctest condition, which passes); the bare unittest run
    skips the 32 CLI-dependent tests by design.
  - test_q4k_dequant: 1 skipped by design - it needs the real 5-layer slice GGUF and a CPU llama.cpp build, both
    outside this worktree (the plan-named mangonel paths); the 1b reviewer verified q4_k_decode's bit-equality to
    llama.cpp first-hand by other means. The manager's real-slice batch runs it.

## GPU / card work owed to the manager (not run here - GL0 is CPU/correctness, no card time)

1. On-card parity, the jobs' REPORT batches: the attn kernels (GL0.3a), the linear kernels incl. C1's guard and
   the head's dots (GL0.4/4-shared), the head incl. q8_1 bit-exactness (GL0.5), the TP sums + Comm on real pairs
   (GL0.6) - the CUDA/HIP test binaries built here are the manager's to run.
2. The real-slice end-to-end: check-real + grade() against the /opt/llm goldens at the ruled 4.5e-2 + 1.2x bar,
   test_q4k_dequant on the real slice, and the two-run reproducibility (needs the CPU llama.cpp build).
3. The family .cu HIP syntax (models/glimmer under the tool's glob) - the gl0-4/gl0-6 reviews' standing follow-up.
4. The engine build's registry test + the read/MMQ benchmark batch (the 4-shared report's items).

## Open questions / notes for the manager

1. **MANAGER-NOTE.md** is not in the plan's drop list (REPORT-*, REVIEW-RESULT, BLOCKED*, PLAN-*), and no merged
   branch modified it past its merge base, so the base's int-14l drop stood and the merges kept it out - the tree
   has no MANAGER-NOTE.md. The 12-20 rulings it recorded live on in ref/DECISIONS-ken-glimmer.md (untracked here)
   and in the merge messages. Say the word if you want it restored at the root.
2. **.gitignore:36** (/models/*) does not re-include models/glimmer - the family's files are tracked only because
   the jobs added them with -f (and the merges stage without consulting ignore). New files under models/glimmer/
   need git add -f, or a !/models/glimmer/ re-inclusion. Left as the base has it; your call.
3. The head stays family-local although DESIGN-glimmer-shared.md:37 marks it shared - the manager's accepted
   gl0-4 pattern, flagged by the 5-head review "so the head joins that follow-up". The shared-lane follow-up for
   the head (and the head's registry variants, which gl0-5 did not add) remains open.
4. The local q1-int-14n is four commits ahead of its remote-tracking ref (the manager's unpushed telemetry/
   test_priority work); this branch descends from the local tip, per the plan's "newest tip".
5. The two vacuous merges (fixtures, loader) produced no commits - git refuses to merge an ancestor tip even with
   --no-ff. Their content is in the tree from the base; if you want empty merge commits as landmarks, they can be
   added, but none was forced here.
6. tools/test_repo_tidy.py was not run as a gate (the plan names the checks above, not it) - but its pattern was
   verified by hand: no REPORT-*/REVIEW-*/PLAN-*/FIX-REPORT/CARD-* file is tracked anywhere. This report itself
   matches the pattern at the root and is committed with add -f as the harness requires; that is the one
   intentional exception, same as PLAN-int-gl0a.md's.