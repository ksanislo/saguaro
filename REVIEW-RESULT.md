# REVIEW-RESULT.md - gl0-5-head-fixes review: MERGE-WITH-NITS

VERDICT: MERGE-WITH-NITS

Read-only review of `git diff 5705a5edb..HEAD` (7 commits: 95ad2bc90 step 1, b0b99a5cb step 2, fa11dca71
step 3, b008ce2a5 step 4, f46193d25 step 5, a750baae6 step 6, 9783a88d9 REPORT) against
PLAN-gl0-5-head-fixes.md, REPORT-gl0-5-head-fixes.md and the binding input they fix,
ref/mac-review-gl0-5-head.md (APPROVE-WITH-FIXES: 1 BLOCKER, 4 SHOULD-FIX, nits 6-11). 8 files:
head.cu, head.hpp, head_cpu.cpp, linear.cu, linear_body.inc, head_test.cpp, head_fixture_test.cpp,
REPORT. No correctness bug found; every plan item done and verified first-hand below; the findings
are nits, all outside the plan's named scope and three of them already documented by the REPORT.

## What I ran myself (CPU-only; one module at a time; no GPU, no engine, no card time)

- `glimmer_head_test` (scratch/build-cpu, current with HEAD - make rebuilt nothing): **542 checks,
  0 failed**, matching REPORT:105. The +7 over the base's 535 are exactly the two step-4 cases: 4
  checks in the saturation block (head_test.cpp:344,345,347,352) and 3 in the padded-vocab case
  (head_test.cpp:429,430,448).
- `glimmer_head_fixture_test` (same build, committed fixtures in scratch/build-cpu/glimmer-fixtures):
  **105 checks, 0 failed** - trunk and slice worst rel **1.51e-07** at the 1e-5 bar (unchanged from
  the base), **float accumulator 3.77e-07** at the 1e-5 bar (the new step-2 case, real: it
  instantiates `detail::dot_f32_act<float>` / `detail::head_epilogue<float>`,
  head_fixture_test.cpp:196-201), q8_1 5.4e-03 at the 0.1 bar (unchanged). The +3 over the base's
  102 are the float case's shape check + two seams (head_fixture_test.cpp:184,204,205).
- **CUDA sm_75 build** (the harness-named check, compile-only): scratch/build-cuda is configured
  exactly as the harness names (`-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON`) and is current with HEAD - make rebuilt nothing and all four test binaries
  plus both libraries link clean. I re-ran the exact per-file nvcc 13.1 command
  (`--generate-code=arch=compute_75,code=[compute_75,sm_75]`, -O3 -std=c++20) on head.cu and
  linear.cu myself: **0 warnings, 0 errors**. The CUDA-built test binaries are built and NOT run
  (no card time - they are the manager's).
- **HIP syntax check** (the harness-named command): `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16` passes **91 of 91**, and **2 of 2** with head.cu + linear.cu named - matching REPORT:119-122.
  Step-6 fire check first-hand: `--arch gfx906` with linear.cu named **fails 0 of 1, rc=1, with the
  static_assert's message** (linear.cu:35-37) - the wave64 build fails loudly as the assert exists to
  make it; gfx1201 (both runs above) and CUDA sm_75 are silent, so no false fire.
- Not re-run: the linear regression modules (glimmer_linear_test 1247/0, glimmer_linear_fixture_test
  94/0, REPORT:109-111) and glimmer_fixtures - not test modules the plan names; the coder's runs are
  recorded and the shared body's default instantiation is proven bit-identical below, so I took them
  on record. Nothing was BLOCKED: every step the plan binds (the two toolchain checks, both head test
  modules) is reachable here and was run; no BLOCKED.md.

## Correctness / the brief's checks

- **Feature-OFF behaviour unchanged (the default double path is the OFF path):** there is no runtime
  knob (no getenv, no SAGUARO_* in the kernels - checked). `GLIMMER_ACC` defaults to `double`
  (linear_body.inc:42-44) and every default instantiation is the base's arithmetic text for text:
  the dots' `s += (Acc) sc[j] * (Acc) x[..]` with Acc=double is the base's `(double) sc[j] *
  (double) x[..]` (linear_body.inc:389,396,413,422), and `head_epilogue`'s
  `(float) gl_tanh((Acc)(scaled * inv_cap))` with Acc=double resolves to `gl_tanh(double)` =
  `std::tanh(double)` - the base's exact expression (linear_body.inc:459,447). All shipped call
  sites keep the default (head.cu:75,88, head_cpu.cpp:52-56 via `detail::GL_ACC`; linear.cu:92,103
  via `const double`), and the only `<float>` instantiation in the tree is the new test
  (head_fixture_test.cpp:196-201). The unchanged golden figures above (1.51e-07 / 5.4e-03) and the
  bitwise split/memcmp checks in head_test (test_split, test_q81, test_sampler - all passing) are
  the byte-identical-paths proof.
- **Step 5's throw-instead-of-exit** (head.cu:31-43, linear.cu:47-59): error paths only, the entry
  named plus the CUDA error string; `<cstdio>`/`<cstdlib>` leave both files with the last fprintf /
  exit gone. Compile-only coverage is inherent (the CPU backends carry no check()/sync() and a GPU
  error cannot be injected without a card) - the plan's own verification bar for this item is the
  CUDA/HIP compile checks, which pass.
- **Step 6's static_assert** (linear.cu:32-38): preprocessor-guarded on the HIP device pass, so it
  is inert on every CUDA and wave32-HIP build (verified: 91/91 + 2/2 clean); it keys off the same
  `__gfxN__` macros the tree's hip_compat uses and exempts `SAGUARO_HIP_GFX906`, the established
  engines/qfn gfx906 shim convention (include/maya/hip_compat/intrinsics.hpp:9, and the same macro
  across engines/qfn's kernels) - consistent with the codebase. The coder's reasoning for choosing
  the assert over a warpSize-driven tree (a 32-thread launch on wave64 reads inactive lanes either
  way) is sound: the reduction AND the launch would both have to follow the wavefront, which is a
  rewrite, not a fix - the plan offered both options and names the assert.
- **Step 4's cases really exercise the change:** the saturation case drives softcap 20 through the
  library's own `head()` entry (head_test.cpp:343) - the review's "real path, not only synthetic" -
  with the huge weight and activation positions aligned per row (the report's noted first-draft
  conflation is fixed in the shipped case): row 0 lands at exactly +20.0f, row 1 at exactly -20.0f
  (1e19 * 1e19 = 1e38 stays finite in double accumulation and in f32 after the cast), the moderate
  output stays strictly inside, and a sweep holds every written logit within the cap. The padded
  case covers both shapes the review asked for: a vocab span padded past the written logits
  (stride 8, vocab_len 5 - padding untouched, values bitwise equal to the tight run) and rows past
  the vocab (10 rows over 5 entries), plus a TP shard of the padded vocab (weight rows [2,5) into
  the span's [2,5), outside untouched) - head_test.cpp:402-449.
- **Tests pure additions:** the test-file diff removes only comment lines (the header rewrite and
  the section renumbering 5-7 -> 6-8); no assertion weakened, no test changed answered->refused;
  the float case skips with a note on a non-F32 head (head_fixture_test.cpp:178-182), which is the
  quantised-head golden's absence (GL0.1 F1), not a weakening - the tiny model is F32 so the case
  runs (3.77e-07 verified above).
- **Locks / threads / stdout:** none added - no locks, no threads, single-threaded test mains; the
  check()/sync() change touches no interleaving surface.
- **Generated files / scope:** serve/qfn_engine.py, engines/, runtime/, src/, include/ untouched
  (not in the diff); no generated file involved. No out-of-repo absolute path in any code hunk and
  no secret (the only absolute paths in the diff are the REPORT's documentation of the harness's own
  toolchain-check command - the pattern the base review accepted). The head chain's `GL_ACC` seam
  reaches linear.cu's gemv only as the default double instantiation - linear.cu:92,103's `const
  double s` is unchanged behaviour.

## Findings (nits / observations - none blocks; three are the REPORT's own flagged items)

1. **linear_body.inc:5-6 still carries the strong claim** - "A block's decode, a GEMV row's dot, the
   head's epilogue and an element's op order are therefore the same on every backend" - while step 3
   softened the same wording in the two head files. The plan's item 3 named head.cu's header and
   head.hpp only, so this is plan-conformant, and REPORT:57-59,152-153 flags it for the manager
   (gl0-4's file; the softening applies verbatim when wanted). Observation, not a defect.
2. **linear_cpu.cpp:21-26 uses `std::to_string` without `#include <string>`** - the same latent
   libc++ gap step 1 fixed in the head files. The plan's item 1 named head_cpu.cpp, head.cu and the
   two tests only, and REPORT:18-22 records that linear_cpu.cpp builds on libc++ through `<vector>`
   (linear_cpu.cpp:14) - proven by the mac review's own libc++ run. Out of the plan's named files;
   flagged for the manager (a one-line include whenever it wants it).
3. **linear.cu:92,103 hard-code `const double s`** rather than `detail::GL_ACC` in gemv_kernel /
   gemv_q_kernel. Out of the plan's head-chain scope (item 2 names the head chain; linear.cu is the
   gl0-4 base, "untouched here" per REPORT:139). Harmless for a future `GLIMMER_ACC=float` build -
   the dot would return float and widen into the double receiver - but the linear kernels want the
   same typedef treatment when a Metal build covers them. Observation.
4. **REPORT:18-19 cites the tests' `<string>` includes at "lines 22 and 20"** - the base's line
   numbers; later steps shifted them to head_test.cpp:23 and head_fixture_test.cpp:24. The substance
   (both tests already carried it, confirmed, no change) is correct. Trivial.

## Plan conformance

Every numbered item the PLAN requires (PLAN-gl0-5-head-fixes.md; its binding input is
ref/mac-review-gl0-5-head.md, which the plan fixes item by item), each done or not:

| # | PLAN requirement | Status |
|---|------------------|--------|
| 1 | BLOCKER: `#include <string>` in head_cpu.cpp, head.cu and both tests (review BLOCKER 1) | done - 95ad2bc90; head_cpu.cpp:15 and head.cu:22 added; both tests confirmed already carrying it (head_test.cpp:23, head_fixture_test.cpp:24; base lines 22/20 per REPORT:18-19) |
| 2 | GL_ACC accumulator typedef + epilogue hook in linear_body.inc, double stays the default on CPU/CUDA/HIP (no output change), so Metal can choose float/Kahan later; one test that the float path stays within the 1e-5 golden bar on the tiny goldens (review SHOULD-FIX 2) | done - b0b99a5cb; linear_body.inc:42-50 (GLIMMER_ACC / GL_ACC), :447-448 (gl_tanh double/float hooks), :378,:401,:455 (the three templates); default double proven bit-identical (unchanged golden figures, bitwise checks passing); the float test head_fixture_test.cpp:171-206 runs at 3.77e-07 against the 1e-5 bar (verified first-hand) |
| 3 | Soften "same bits on every backend" (head.cu header, head.hpp:36-38) to "within the golden bar; the on-card parity check decides"; fix the head.hpp:8-12 comment (code uses * inv_cap) (review SHOULD-FIX 4 + nit 7) | done - fa11dca71; head.cu:4-7 and head.hpp:36-39 now say one body, the 1e-5 bar, the on-card parity decides; head.hpp:9 reads `tanh(scaled * inv_cap) * softcap` with inv_cap named as head_inv_cap's f32 reciprocal (head.hpp:11-14) |
| 4 | Tests: a large-logit case that saturates the softcap 20 (real path, not only synthetic) and a padded-vocab case (rows > vocab_size) (review SHOULD-FIX 5) | done - b008ce2a5; head_test.cpp:320-353 (saturation through head(): exactly +/- cap, moderate inside, none past the cap) and :402-449 (padded span + rows 10 > vocab 5 + a TP shard of the padded vocab); 542 checks 0 failed (verified) |
| 5 | Library code throws instead of std::exit(1) (check()/sync() in head.cu and linear.cu) (review nit 8) | done - f46193d25; head.cu:31-43 and linear.cu:47-59 throw std::runtime_error naming the entry + the CUDA error string; fprintf/exit and their includes gone from both files; linear.cu gains `<string>` for the messages |
| 6 | linear.cu:105,129,140 `__shfl_down_sync` offset 16: warpSize or static_assert wave32 with a clear message (review item 10, gl0-4 base in this plan's scope) | done - a750baae6; linear.cu:25-38 static_asserts wave32 on the HIP device pass naming the gfx9/CDNA targets, exempting the engines/qfn gfx906 shim convention, message says a wave64 build needs a wavefront-sized reduction and launch; verified to fire on gfx906 (rc=1, its message) and silent on gfx1201 + CUDA sm_75 |
| - | Review item 3 (warp-per-row head perf) is a GL1 perf job: write it in REPORT as owed | done - REPORT:126-133 (the owed rewrite, and the GL_ACC seam + softened claim as its enablers) |
| - | Commits on the local branch (the manager pushes); plain messages, no attribution lines | done - 95ad2bc90..9783a88d9 on saguaro/q1-gl0-5-head-fixes; no Co-Authored-By / Assisted-by / Claude-Session trailers (git log checked); nothing pushed (the manager's job per the brief) |
| - | Toolchain checks the plan binds (CUDA sm_75 build, HIP syntax check) - compile-only, no GPU run | done - verified first-hand above (CUDA: 0 warnings/errors, links; HIP: 91/91 + 2/2 on gfx1201, gfx906 fires) |

No required item is absent, and none was left to the coder's judgement: the two items the REPORT
raises as open questions (the Metal contract's final float-vs-Kahan form, REPORT:148-151; whether
linear_body.inc's header gets step 3's softening, REPORT:152-153) are both outside the plan's
named scope by the plan's own wording ("a Metal build can choose float/Kahan later"; item 3 names
the two head files) - they are manager decisions, not plan gaps.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent - no
plans/ dir; the job is a family-local kernel library + tests + comments with no runtime/engine/spec
surface, the same ruling the base review recorded; the plan's own rules - CPU-only verification, no
GPU/card time, named-path commits, no attribution lines, no push - verified directly above).

## GPU / card work owed to the manager (not run here - no card time; listed per the brief)

From REPORT:134-141, all standing unchanged from gl0-5-head's list: on-card parity against the
goldens at 1e-5 (glimmer_head_fixture_test takes `[model.gguf] [golden.gld]` and runs unchanged),
q8_1 bit-exactness on the card, the real 6656 x 202,048 shape and the real slice once its goldens
exist (GL0.1 F1 - then the head's Q4_K golden the review's item 5 asks for; the float-accumulator
case stays skipped on a non-F32 head by design), the TP split across cards with the family's Comm
(GL0.6), gl0-4's C1 (the sandwich_kernel null deref - still gl0-4's, untouched here) before the
linear kernels' first card check, and the read path + the eventual MMQ. The CUDA-built test binaries
in scratch/build-cuda are built, not run.

## Review hygiene

REVIEW-RESULT.md the only file written and committed (named-path add past the tracked file; nothing
else edited or committed); no code/plan/config/test/fixture touched; the tree was clean before and
after (my build output and logs are under the gitignored scratch/); relative paths only, no cd, no
git stash, no pkill/pgrep; no sub-agents; no GPU/engine/nvidia-smi run; test modules run one at a
time and only the two the plan names; tools/review_lint.py OK (rc 0).