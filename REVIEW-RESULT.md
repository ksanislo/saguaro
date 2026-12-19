VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-6 first review: the MQA-256 library over the DSA picks is correct, tested and plan-conformant; two documentation-only nits and one INFO for N1's glue

First review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (HEAD `3d7aafe9e`, branch
saguaro/q1-nc-n0-6) against PLAN-nc-n0-6.md, REPORT-nc-n0-6.md and ref/PLAN-nemochonk.md's N0.6 row (:317),
section 4's MQA row (:192) and D-043 (ref/DECISIONS.md:57). The range carries the already-reviewed N0.1 +
N0.5 history plus N0.6's five commits: the dependency merge `7285440db` (parents `16db01c3a` + `fc02c4ed8`,
the reviewed MERGE-WITH-NITS tip of N0.5 - re-verified clean: empty diff vs `fc02c4ed8`, the family seat in
whole, nothing re-litigated), the library `92c3f785f` (9 files +1071/-4), the test fix `df2cc1546` (a
strengthening: the split-tile contract check had passed `split_range` a null `hi` pointer, and
`split_range` writes both ends - mqa.hpp:106-109 - so the original check was UB; the fix passes a real `hi`
and reads the pair it is told about, mqa_test.cpp:223-227), the trailing-newline fold `ad38790e1` (verified:
all seven new files now end with a newline) and the report `3d7aafe9e`. N0.6's delta is 10 files
+1222/-4, all under models/nemochonk plus the report. Authorship and committership Ken Sanislo over all five
commits, trailers empty (verified per commit), no upstream (`git branch -vv`: no tracking), working tree
clean at review time.

## Verdict

MERGE-WITH-NITS. No correctness bug found. The library's arithmetic is the family's own pinned core
transcribed faithfully: head_partial's three f64 phases in ref.py's dsa() order (mqa.hpp:54-87), head_merge's
log-sum-exp combine (mqa.hpp:91-102), the split formula shared host and device (mqa.hpp:106-109), the int8
token row over dsa.hpp's quant_kv per vector at the plan's section 3 arithmetic (528 B at dim 256
re-derived: kv_bytes(256) = 2*256 + 2*2*4, dsa.hpp:169-170). The device kernels run the same inline code
(mqa.cu), and mqa_attn_kernel's block reductions are deterministic: the red[0] reuse for the sum is guarded
by the barrier at mqa.cu:86 after every thread has copied m to a register at :85, the combines run in fixed
thread order (:79-83, :94-100), the empty-split path is block-uniform (:55-59), and the V loop reads the
exps after the barrier at :89. The host entries carry the rows dimension and zero np <= 0 rows
(mqa.cpp:44-50); prefill re-enters the per-row path with splits = 1 (mqa.cpp:62-73). Every report figure
reproduced to the digit (below). The two nits are documentation-only; the INFO is for N1's glue, not this
library.

## Findings by severity

**N1 (nit, CMake, documentation):** models/nemochonk/CMakeLists.txt:47's else-branch WARNING lists
"nemochonk_fixtures, nemochonk_ref_test and nemochonk_dsa_test are NOT registered", but nemochonk_mqa_test
now sits inside the same if(MAYA_PYTHON3) block (:44-48) - on a box without python3 the MQA gate would
vanish behind a message that does not name it. One-line message fix at the next touch; the N1 review of
nc-n0-1 (bec076246) added this WARNING for exactly the silent-vanish class.

**N2 (nit, report, documentation):** REPORT-nc-n0-6.md:83-84 gives the nvcc command as
`-std=c++20 -arch=sm_75 -Xcompiler -Wall -Wextra`. Run literally that fails - nvcc rejects a bare `-Wextra`
("nvcc fatal : Unknown option '-Wextra'", reproduced in scratch/rv-nvcc/mqa.log) - because each host flag
needs its own -Xcompiler. The corrected form (`-Xcompiler -Wall -Xcompiler -Wextra`) gives the claimed
rc 0 / zero output, verified first-hand; only the command string in the report is wrong.

**I1 (INFO, for the manager / N1's glue):** the device entries have no np <= 0 row guard -
mqa_merge_kernel divides by l, which is 0 when every partial of a row is empty, so an np <= 0 row run
through mqa_attn_device + mqa_merge_device would land NaN (mqa.cu:120-126); the host entries zero-fill such
rows (mqa.cpp:47-49) and the device test only exercises np >= 1 (mqa_device_test.cpp:146,153). Not a
library defect at N0 (the public entries cover the case and the device half is a caller-composed primitive),
but the N1 runtime glue that composes the device entries must skip or zero np <= 0 rows, or grow the guard
there.

**I2 (INFO, no action):** the synthetic store-fidelity worst is 1.34e-02 against the 1.5e-2 bar
(mqa_test.cpp:304-305, reproduced) - inside the bar but not by 10x, at np = 1 (a concentrated row), as the
report itself discloses (REPORT:105-106); the real-weight runs (card item 3 below) say whether it holds at
nano scale.

## Tests re-run at this HEAD (CPU only, plan-named modules one at a time; CUDA_VISIBLE_DEVICES=, TMPDIR under scratch/, logs scratch/rv-*)

- ctest nemochonk_mqa_test (with its nemochonk_fixtures dependency): 2/2; the binary **905 checks, 0
  failed**, every report figure to the digit: f32 core vs ref.py's kqv **0.00e+00** on both layouts and both
  blocks, vs llama.cpp 3ea58b12's kqv_out **2.86e-07 / 5.27e-07** (f32) and **1.14e-07 / 1.32e-07** (mx);
  int8 store path vs both references **5.16e-03 .. 6.31e-03** (NC BAR 1.5e-2); splits on the fixtures
  **0.00e+00**; synthetic f64 reference **0.00e+00**, splits **0.00e+00**, store worst **1.34e-02**; scale
  pin **3.35**, max-subtraction pin rel **0.00e+00** at a top score of **804**; ubatch rows 64/65/129/512
  and 65x2048x8 **bitwise** alone and batched; prefill 6 tiles of 130 rows **bitwise** the sequential path
  (scratch/rv-mqa-test.log).
- nemochonk_mqa_device_test: ctest 1/1, the binary **7 checks, 0 failed** - both geometries' gather and
  decode bitwise the host entries' (scratch/rv-mqa-dev.log).
- Forced rebuild of the five nemochonk targets (all mqa sources and both test TUs touched): rc 0, **zero
  warnings** (scratch/rv-rebuild.log).
- The plan's compile rule, CUDA half, re-run first-hand (building GPU code; no GPU program executed):
  nvcc 13.1 (`/usr/local/cuda-13.1/bin/nvcc`, off PATH - the N0.5 review's disclosed category; `command -v
  nvcc` rc 1) `-std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra -I models`: mqa.cu and
  mqa_launch.cu **rc 0, zero output**; with `-Xptxas -warn-spills,-v`: **0 spills** everywhere, mqa_attn_kernel
  64 registers + 2048 B smem, mqa_merge_kernel 58, mqa_gather_kernel 41 - the report's figures to the digit.
  The CMake CUDA build (scratch/build-cuda, MAYA_ENABLE_CUDA=ON, the nvcc above, arch 75) of
  nemochonk_kernels + the four test targets: rc 0, zero warnings, the three kernels and their device stubs
  in the archive (nm). The full-tree CUDA build was not re-run to completion (the report claims only the
  nemochonk targets); my first full-build attempt's failures were a relative-TMPDIR artifact of my own
  environment, not the code - with an absolute TMPDIR the nemochonk targets build clean.
- The HIP half's "where you can" clause verified void on this box: `command -v hipcc / clang / clang++` all
  rc 1, no /opt/rocm; tools/hip_syntax_check.py needs a ROCm install (its --rocm default and the N0.5
  mangonel record's toolchain both sit outside this worktree) - routed to the manager per the report
  (REPORT:88-89) and the N0.3-N0.5 precedent, listed first below.
- Not run (the plan names neither; disclosed, matching the report): nemochonk_dsa_test, nemochonk_ref_test,
  nemochonk_dsa_device_test and the full ctest - all built clean in both build dirs.

## Checks with no finding

- **Feature OFF unchanged by construction:** the N0.6 delta touches only models/nemochonk (plus the report);
  serve/ include/ src/ engines/ are 0-line diffs over the whole range (re-verified); the generated
  serve/qfn_engine.py is untouched, no generator run owed; the root CMakeLists is untouched in the delta.
- **Locks / threads / stdout interleaving:** no std::thread / mutex / async / pthread / atomic in any new
  file (grep clean); the code is single-threaded, tests print sequentially - no interleaving surface.
- **Generated file rule:** trivially satisfied (serve/qfn_engine.py 0-line diff).
- **Tests really exercise the change:** the fixtures' leg compares against both ref.py's and llama.cpp's own
  kqv seams on the tiny model's DSA blocks 2 and 5; the device test pins the kernels bitwise to the host
  entries on two geometries including the empty-partials path; the ubatch cases pin the #35129 row-
  independence class; the scale / max-subtraction / dense-vs-sparse / np=0 pins prove the checks can see
  wrong readings (a wrong scale moves the answer 3.35, a top score of 804 survives the subtraction). No test
  weakened or inverted: both test files are pure additions, and df2cc1546 fixes a UB in the original check
  (a strengthening, above).
- **CFG-2:** SAGUARO_* grep over the seven new files clean (0 hits).
- **D-043:** the forbidden Maya paths (src/nemochonk, tests/nemochonk, tools/nemochonk-theirs, src/qwen4moe)
  are absent from the tree; tools/nemochonk is the repo's own, from N0.1; the math is through the family's
  ref.py / llama.cpp-seam fixtures (N0.1's, MIT lineage) and our own dsa.hpp store - no new outside code.
- **Paths / secrets:** no absolute paths or secrets in the new code (grep clean); the only absolute path in
  the range's documents is the system nvcc, the N0.5 review's disclosed compiler category.
- **The plan's section 4 row's "one K/V head = a 16-row Q tile per K row" (tensor-core friendly):** the TC/
  WMMA tiles are N0.11's tuning pass (ref/PLAN-nemochonk.md:322 owns MQA-256's tile shapes; the N0.5 TC/WMMA
  precedent, F4 there accepted on the same grounds; N0 is no-GPU) - accepted, recorded in the report's open
  questions 1-3.

## Plan conformance

| # | Item (source) | Status |
|---|---|---|
| 1 | Base int-p3d; build from the plan's refs (PLAN:3-4; ref/PLAN-nemochonk.md:317) | done - base `16db01c3a`; the dependency merge `7285440db` at the reviewed N0.5 tip `fc02c4ed8`, clean (empty diff vs the tip, re-verified) |
| 2 | LICENCE D-043: MIT sources only, never the Maya paths (PLAN:7-9; ref/DECISIONS.md:57) | done - forbidden paths absent from tree and range history (re-verified); tools/nemochonk is the repo's own; provenance ref.py / llama.cpp-seam fixtures + our own dsa.hpp |
| 3 | No Saguaro-made quants; published GGUFs as offered; no requantizing (PLAN:10-11) | done - N/A to weights (an N0 job loads no GGUF); the library reads the int8 K/V store shape the plan's own section 3 rule defines (528 B at dim 256 re-derived); nothing requantized |
| 4 | N0 = libraries + CPU parity tests + the fake backend; no runtime dep, no GPU, no card time (PLAN:12) | done - the delta is additive under models/nemochonk; serve/ include/ src/ engines/ 0-line diffs; qfn_engine.py untouched, no generator owed; the stub device test is the fake-backend run; every box activity is compile-only, disclosed |
| 5 | CUDA/HIP sources must compile (nvcc sm_75 for CUDA; HIP -fsyntax-only gfx1201 where you can) (PLAN:13) | done as scoped - the CUDA leg reproduced first-hand at this HEAD (both .cu rc 0 zero output under nvcc 13.1 sm_75 -std=c++20 -Wall -Wextra; 0 spills, the register/smem figures to the digit; the CMake CUDA build of the five nemochonk targets rc 0 zero warnings, kernels in the archive); the HIP leg's "where you can" clause is void on this box (no hipcc/clang/ROCm, re-verified), disclosed and routed to the manager with the in-tree tool tools/hip_syntax_check.py per the N0.3-N0.5 precedent - card item 1 below must carry its run record before any runtime merge, as the final N0.5 review's pattern requires |
| 6 | Code under the family's library location, one CMake target, tests in ctest (PLAN:14-15) | done - kernels/mqa.{hpp,cpp,cu,_launch.cu,_device.hpp}; nemochonk_kernels carries mqa.cpp and the .cu pair only with a backend on (LANGUAGE HIP wired as N0.5's, models/nemochonk/CMakeLists.txt:11-18); ctest nemochonk_mqa_test (FIXTURES_REQUIRED nemochonk_fixtures) + nemochonk_mqa_device_test under the nemochonk label, both run via ctest here |
| 7 | No SAGUARO_* env knobs (CFG-2); minimal comments (PLAN:15) | done - grep clean (0 hits, re-run); the family's header-comment style, short and load-bearing |
| 8 | The N0.6 row: decode split-K + merge, prefill tiles, from VRAM or a host-tier gather, ubatch > 64 cases in the parity set (#35129) (ref/PLAN-nemochonk.md:317) | done - split_range / head_partial / head_merge + mqa_decode (splits) + mqa_prefill (tiles); the gather reads the store as one pointer (VRAM window vs host-tier mapped pointer is addressing, N1.4's); ubatch rows 64/65/129/512 and 65x2048x8 bitwise alone and batched (re-run green). Section 4's TC/WMMA tile shape is N0.11's (ref/PLAN-nemochonk.md:322; the N0.5 precedent) - accepted |
| 9 | NC BAR: seams rel <= ~1.5e-2, near-tie rule, q8_0_act SIMD rounding (PLAN:24-27) | done on the in-git tiny fixtures - every figure reproduced above (int8 store path 5.16e-03..6.31e-03 vs both references; splits 0.00e+00); I2's thin synthetic margin is the report's own disclosure; the real-weight seams are card item 3 (the goldens sit outside the worktree per the plan's own "not in git", :28) |
| 10 | MANAGER NOTE: Q8_0 dense is the primary real-weight path (PLAN:19-22) | done - acknowledged; N/A to N0.6 (no weights touched; REPORT open question 5), binds N0.7 / N1.7 |
| 11 | REPORT: what was built, tests run with results, what the card checks later must prove (PLAN:16) | done - REPORT-nc-n0-6.md carries all three; every figure I re-ran reproduces to the digit (N2 is its one wording error) |
| 12 | Commit named paths only, plain message, no attribution, no push (PLAN:17) | done - 5 commits over the delta, named-path adds, author and committer Ken Sanislo throughout, trailers empty, no upstream, no push |

The plan names no PLAN-UPDATE / RCA as binding (none exists in the tree - carried verification), so the
table above is the plan's own rules plus the ref/PLAN-nemochonk.md N0.6 row it points at. All 12 rows are
done as scoped; the two nits and the INFO need no verdict change.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; the job adds no
runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules verified directly by grep and path checks).

## GPU work owed to the manager (listed, none run here - no GPU program executed, no engine, no nvidia-smi)

1. The HIP half: `tools/hip_syntax_check.py --rocm <install> --arch gfx1201` (with -I models) over
   kernels/mqa.cu + kernels/mqa_launch.cu, then the real CMake HIP build - the plan's "where you can"
   clause, void on this box; close with the run record before any runtime merge, per the final N0.5
   review's pattern (its HIP leg was accepted on mangonel's record, not on a routing alone).
2. Device execution past blockDim 1: the kernels' block sums reduce in a different order than the CPU core's
   (f64, ~1e-15 expected) - the per-tier parity on device memory, behind the device-memory harness first
   (the N0.3/N0.4/N0.5 sequence), with the ubatch > 64 cases (rows 65..512) and the NR4 chunk/ubatch sweep
   32..4096 in the set - #35129 is a gfx1201 ROCm hazard class and this library pins row-independence on
   the CPU only (REPORT's item 2).
3. The real-weight NC BAR: the kqv seams against llama.cpp 3ea58b12 on the real model (the goldens live
   outside git, /opt/llm/models/NemoChonk-.../goldens/nano-b0-6-*.ncg), rel <= ~1.5e-2 per seam,
   activations rounded the ggml-cpu SIMD way, the pick seams on the near-tie rule (goldens.pick_flips;
   unexplained flips 0) - and with it I2's thin synthetic margin settled (REPORT's item 3).
4. The host-tier gather (N1.4): the store arriving as a mapped host pointer, the gather kernel's read path
   over PCIe at the plan's 8.6 MB-a-token figure (REPORT's item 4).
5. The launch configuration's occupancy and spills on the real card, and the TC/WMMA tile work - N0.11's,
   against PolyStrata #872's rows (REPORT's item 5).
6. The family's inherited ones from N0.5 (the DSA device execution past blockDim 1, the 1M-key device
   radix), unchanged by this job.
7. Carried for N1's glue: I1 - the device entries have no np <= 0 row guard (the host entries zero-fill;
   the device merge would emit NaN there).

## Process declaration

REVIEW-RESULT.md the only file written and committed (named-path replace of the nc-n0-5 review's copy, per
the house pattern); no code edited; no GPU program, engine or nvidia-smi (the nvcc and CMake CUDA activity
is compile-only); worktree rule observed - every command path relative, one disclosed probe outside it:
`ls /opt/rocm` (the hip_syntax_check tool's default ROCm path, probed to verify the report's "no ROCm on
this box" claim) returned "No such file or directory", nothing read from it; one cd exception, disclosed: the nemochonk_mqa_test ctest re-run was issued as
`cd scratch/build && ctest ...` - inside the worktree, no path outside it touched, and no later command
used cd; no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked;
no Co-Authored-By / Claude-Session / Assisted-by lines; no push. tools/review_lint.py: OK.