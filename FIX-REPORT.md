# FIX-REPORT nc-n0-5 - disposition of every finding of the tenth review's REVIEW-RESULT.md (written 12-19, unattended fix run)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST, at `1c366b227`) against PLAN-nc-n0-5.md, REPORT-nc-n0-5.md and the
previous run's FIX-REPORT.md (`4bc204cea`, whose copy this file replaces per the house pattern). The tenth review's
findings: the one binding-clause item no in-worktree change can close (F2, the plan's required nvcc/HIP compile -
re-verified here from scratch and handed back with the commands re-checked), one new nit this run FIXED (N4, the
report header's per-file stat for dsa.cu), one correctness finding the review confirms FIXED (F1), one nit the
review confirms FIXED (N1), one INFO the review closes (N2), one nit the review confirms FIXED (N3), two
follow-ups needing no coder action (F3, F4), and one considered-and-declined INFO the review accepts again (I1).
Two commits this run: the N4 report-header fix (`55a4e468f`, REPORT-nc-n0-5.md only, 1+/1-) and this report. No
code edited - the review states no in-worktree change closes the open row (REVIEW-RESULT.md:19-33, :54-56), and I
re-verified that conclusion first-hand rather than taking it on faith. Every re-verification below is CPU-only: no
GPU test binary, no engine, no nvidia-smi; nvcc/hipcc/clang re-verified absent (`command -v` all fail, rc 1); the
two plan-named modules were run one at a time under CUDA_VISIBLE_DEVICES= and TMPDIR under scratch/; logs under
scratch/ only (r12-*).

## F2 (the binding compile, conformance row 8) - re-verified as NOT closeable in-worktree; handed back to the manager

The plan's required item "CUDA/HIP sources must compile (nvcc sm_75 for CUDA; HIP -fsyntax-only for gfx1201 where
you can)" (PLAN-nc-n0-5.md:13, conformance row 8 at REVIEW-RESULT.md:198) is the sole FIX-FIRST driver - the review
records it as the ninth consecutive FIX-FIRST on this single row, with "no in-worktree action left for the coder"
(REVIEW-RESULT.md:19-33) - and every angle available on this box re-confirms the review's conclusion from scratch
this run:

- No toolkit on PATH: `command -v nvcc`, `command -v hipcc`, `command -v clang` and `command -v clang++` all fail,
  rc 1 - re-run this run; PATH lookups only, nothing read or listed outside the worktree. The only compiler is
  g++ 14.2.0 (Debian), which cannot parse the `<<<...>>>` launch syntax.
- The blocker is not only the front end: dsa_launch.cu includes <cuda_runtime.h> (dsa_launch.cu:7) and
  dsa_device.hpp:9 the same (git grep, re-run this run) - toolkit headers that exist nowhere in the worktree except
  as stubs (src/gpu/fake/compat, tools/mem_route_mini/stub, models/nemochonk/tests/device, include/maya/hip_compat,
  engines/qfn/metal's metal_compat), which let g++ parse the kernels as C++ but cannot see the `<<<...>>>` brackets,
  so no compiler present here could process either file even in syntax-only mode.
- No toolkit in the build either: scratch/build/CMakeCache.txt carries MAYA_ENABLE_CUDA:BOOL=OFF (:218) and
  MAYA_ENABLE_HIP:BOOL=OFF (:221) - re-grepped this run; no CUDA/HIP compiler has ever been found at configure time
  on this box.
- The repo's own reference plan records the box's limitation: ref/PLAN-nemochonk.md:229 ("this box has no CUDA 12")
  and :430 ("no CUDA 12 on this box") - cited by the review, re-read in prior runs.
- The plan file is orchestrator-provided and git-excluded, left untouched, and no PLAN-UPDATE / RCA file exists or
  is named binding by the plan (`git ls-files | grep -icE "PLAN-UPDATE|RCA"`: 0, re-verified this run) - so I
  wrote none.

No in-worktree code change closes the row (REVIEW-RESULT.md:54-56): the row requires the compile to actually
succeed under nvcc sm_75 / HIP -fsyntax-only gfx1201, and there is no front end and no toolkit header on this box;
stubbing cuda_runtime.h or faking a compile would not be the compile the row names, and a stub header committed
into the tree could shadow the real one on the card box. The disposition is the manager's, exactly as all ten
reviews say: run the compile on the card box, or have Ken amend the plan.

The compile is owed AT THE CURRENT HEAD: `git diff f6b575cd0..HEAD -- models CMakeLists.txt .gitignore serve
include src engines tools tests` is empty (re-verified this run after this run's only code-adjacent commit,
`55a4e468f`, which touches REPORT-nc-n0-5.md, a root document; this report touches FIX-REPORT.md, also a root
document) and `ninja -C scratch/build` reports "no work to do" - no code has changed since the F1 fix, so the card
box compiles exactly the sources the CPU runs below tested.

Commands for the manager (card box, repo root):

- CUDA: `nvcc -std=c++17 -arch=sm_75 -I models -c models/nemochonk/kernels/dsa.cu -o scratch/dsa_sm75.o`
  and the same for kernels/dsa_launch.cu.
- HIP: `hipcc -fsyntax-only --offload-arch=gfx1201 -I models models/nemochonk/kernels/dsa.cu` and the same for
  kernels/dsa_launch.cu.

On the launch syntax specifically: it is the part no check in this worktree covers (REVIEW-RESULT.md:54-56) - the
four launch sites at dsa_launch.cu:15, :21, :28, :34 (re-grepped this run, each passing only scalar
grid/block/shared-memory expressions and the stream) first meet a real front end in the card-box compile. The
CMake wiring covers both files under either toolkit: models/nemochonk/CMakeLists.txt:11-15 (re-read this run: set
at :11, the conditional at :12-14 appends both .cu files to nemochonk_kernels under MAYA_ENABLE_CUDA /
MAYA_ENABLE_HIP, the target at :15).

## N4 (the report header's per-file stat for dsa.cu) - FIXED this run at 55a4e468f

The review's one new nit (REVIEW-RESULT.md:91-100): the N3-fixed REPORT-nc-n0-5.md header says the F1 fix
`f6b575cd0` touched "dsa.cu +13/-6, tests/device/dsa_device_test.cpp +13/-0", but that commit's numstat gives
dsa.cu +7/-6 - 13 is the `--stat` total of changed lines (7+6), not the insertion count; the error was inherited
from the ninth review's own N3 wording and copied faithfully. Fixed this run (commit `55a4e468f`,
REPORT-nc-n0-5.md only, 1+/1-): the header now says +7/-6, verified `git show --numstat f6b575cd0`:
REPORT-nc-n0-5.md 8/4, models/nemochonk/kernels/dsa.cu 7/6,
models/nemochonk/tests/device/dsa_device_test.cpp 13/0. The test file's +13/-0 and the totals the same sentences
quote are right and unchanged (two files 20+/6-; the range 10 files +1440/-1 against the merge). The same wrong
figure sat in the previous run's FIX-REPORT.md N3 section; this replacement copy carries +7/-6. Documentation
only, no code impact, and it changes no verdict - as the review states.

## F1 (the first review's correctness finding) - FIXED at f6b575cd0; the review re-verifies it; re-checked against source this run; no action

The review re-verifies the fix line by line (REVIEW-RESULT.md:59-72). I re-confirmed the key lines against the
current source this run: the margin assignment is dsa.cu:201 (`a + b > k ? 0.0f : un_ord_key(thr) - un_ord_key(mx ?
mx : thr)`, re-read), the per-thread tie budget at :190 and the placement budget at :204 are the same `clamp_i`
(dsa.cu:39-42, hi < lo returns lo), and the CPU core's (k+1)-th-largest definition is what the device now
reproduces (dsa.hpp's select_picks: `nth_element` for the k-th at :229, `fmax` over the tail for the (k+1)-th at
:231-233; the dense path's HUGE_VALF margin at dsa.cu:131). dsa.hpp / dsa.cpp are untouched since the fix (last
changed ec31c9c5e, step 1; dsa.cu last changed f6b575cd0, the fix - the empty diff over the code paths above proves
byte-identity), so the 1289-check parity run below still pins the same CPU arithmetic, and the core-relative
{5,5,5,3} topk-2 device case (dsa_device_test.cpp:161-173) plus the all-tied row (:128-142) are green at this HEAD
(31/0, re-run this run). Nothing left to do.

## N1 (the "one barrier fewer" claim) - FIXED at 16712baae; the review confirms the correction; re-verified against source this run; no action

The review verifies the correction (REVIEW-RESULT.md:74-79), and I re-checked the count first-hand against the
current source before relying on it: `git grep -n __syncthreads` over dsa.cu gives :89 (index_score_i8_kernel, a
different kernel), then :142, :147, :161 (three per radix pass, x 4 passes = 12 at runtime) plus :182 and :203 -
so topk_kernel runs 14 runtime barriers, unchanged before and after the F1 fix. No action; the manager's GPU
checklist item 2 below cites no barrier removal.

## N2 (the second run's out-of-bounds `ls /opt/llm`) - closed by the review; this run stayed strictly inside the worktree

The review closes it (REVIEW-RESULT.md:81-83). This run's only commands that leave the worktree are `command -v`
PATH lookups; no path outside the worktree was read, listed or written. Nothing to fix in the tree.

## N3 (the ninth review's nit, the report header's stale stat) - FIXED at 03ef72298; the review verifies it; no action

The review verifies the fix (REVIEW-RESULT.md:85-89): the header names 6d8bffe60 and f6b575cd0 and gives the
current range 10 files +1440/-1, verified to the digit. Its one residual - the per-file dsa.cu stat inside that
fixed text - was the tenth review's N4, fixed this run at `55a4e468f` (see above). Nothing further.

## F3 (the real-weight NC BAR) - no action: card-box action, as the review states

The plan's goldens are "not in git" and sit at /opt/llm/models/... (PLAN-nc-n0-5.md:28), outside this worktree,
which this run's brief bars me from reading (REVIEW-RESULT.md:102-104). The in-git leg of the BAR stays green -
re-run first-hand this run: nemochonk_dsa_test 1289 checks 0 failed, with every report figure reproducing to the
digit (below), and the int8 unexplained-flip check is enforced by the test itself (dsa_index_test.cpp:143), not by
print.

## F4 (the int8 TC / WMMA paths) - no action: N0.11's, as the review accepts

The scoping stands, recorded at the point of use (dsa.cu:17-20: "This tree has no nvcc and no hipcc, so what lands
is the one path whose arithmetic the CPU test pins"); the dp4a path remains the bit-for-bit-pinned arithmetic
reference the TC/WMMA variants will be tuned against. The review re-argues the scoping against PLAN-nc-n0-5.md:12
and ref/PLAN-nemochonk.md:322 (REVIEW-RESULT.md:102-110); nothing disturbs it.

## I1 (ord_key orders -0.0 below +0.0; the CPU core treats them equal) - declined, the review accepts the decline again; no change

The review accepts the standing decline and re-verifies the asymmetry against source (REVIEW-RESULT.md:112-120,
ending "No change"), so I did not re-litigate it: ord_key (dsa.cu:28-32) maps -0.0 (bits 0x80000000) to ~b =
0x7FFFFFFF and +0.0 (bits 0) to b | 0x80000000 = 0x80000000, a divergence reachable only if a -0.0 sits exactly at
a top-k cut against a +0.0 neighbor - measure-zero for the parity path, which neither the fixtures nor the
synthetic rows carry. The one-line option stays recorded for the manager; folding it into the next card-box touch
(which must re-run the compile anyway) is the review-endorsed call. It is a cheap one-liner, and I still did not
land it, for three reasons: (a) landing it now would change dsa.cu after the point the card-box compile is pinned
to, breaking the property - verified this run (empty diff over the code paths, ninja no work to do) - that the
card-box compile covers exactly the sources these CPU runs tested; (b) the tenth review explicitly endorses the
standing decline ("No change", REVIEW-RESULT.md:120), so a code change now would re-open the documentation cycle
the review keeps clean; (c) the fix would be unverifiable on this box anyway - the parity path never reaches the
asymmetry, so the only test that could witness it is the card-box execution that must re-run the compile
regardless. No change this run.

## GPU work owed to the manager (listed, not run here)

This run touched no GPU binary, the engine or nvidia-smi; everything above was CPU-only. Per the run brief, the
GPU checks are the manager's - listed here, not run (REVIEW-RESULT.md:215-232 carries the same list):

1. Compile kernels/dsa.cu and kernels/dsa_launch.cu AT THE CURRENT HEAD (no code has changed since f6b575cd0, so
   the compile covers exactly what the CPU runs tested) under nvcc sm_75 and under HIP -fsyntax-only gfx1201, and
   check the `<<<...>>>` launch syntax at dsa_launch.cu:15, :21, :28, :34 - the plan's required compile (F2), the
   sole FIX-FIRST driver. Commands above.
2. Real device execution past blockDim 1: the radix histogram's atomicAdd across threads, the kTopkBlock = 1024
   shared scan (dsa_device.hpp), the __syncthreads placement (the F1 fix removed no barrier - the count is
   unchanged at 14 runtime barriers in topk_kernel, N1), the dynamic shared-memory size index_scores_i8_device
   requests (dsa_launch.cu:27-28), and the launch configurations.
3. The NC BAR on real weights, against the goldens the plan places at /opt/llm/models/... (F3).
4. top-2048 over 1,048,576 keys on the device (the CPU core does it; the kernel's radix is exercised in-worktree
   only to 262144).
5. The int8 tensor-core / WMMA score paths, if N0.11 wants them (F4).

## Tests re-run first-hand this run (plan-named modules, one at a time, CPU only)

- `ninja -C scratch/build`: "no work to do" - the binaries match the current sources (no code has changed since
  the F1 fix).
- ctest --test-dir scratch/build -R "^nemochonk_dsa_test$" (scratch/r12-dsa-ctest.log): nemochonk_fixtures +
  nemochonk_dsa_test, 2 of 2 Passed, with its FIXTURES_REQUIRED dependency.
- The binary's own stdout (scratch/r12-dsa-test-bin.log): "nemochonk_dsa_test: 1289 checks, 0 failed", every report
  figure reproducing to the digit - score rel 0.00e+00 vs ref.py; 2.89e-07 / 3.19e-07 (f32 blk.2/blk.5) and
  2.57e-07 / 8.82e-07 (mx) vs llama.cpp 3ea58b12's own seams; int8 4.29e-03 / 3.80e-03 / 4.75e-03 / 4.25e-03 and
  0.0116 of the largest score over 64 rows; 0 unexplained flips on all four seams (the 2/4/2/3 raw int8 flips all
  explained by the near-tie rule); topk 2048 of n = 2047..1048576 in position order.
- ctest -R "^nemochonk_dsa_device_test$" (scratch/r12-device-ctest.log): 1 of 1 Passed; the binary directly
  (scratch/r12-device-test-bin.log): "31 checks, 0 failed" - including the {5,5,5,3} topk-2 F1 case
  (dsa_device_test.cpp:161-173) and the all-tied row (:128-142).
- All test runs under CUDA_VISIBLE_DEVICES= and TMPDIR under scratch/; no other test module run (the full ctest
  suite and the base tests are not plan-named for N0.5, as every prior run records).
- tools/review_lint.py over REVIEW-RESULT.md: OK (rc 0, re-run this run) - the review's own gate.

## Process

Two commits, named-path only: `55a4e468f` (the N4 report-header fix, REPORT-nc-n0-5.md) and this report (a
named-path replace of the previous run's copy per the house pattern). No code edited - dsa.hpp, dsa.cpp, dsa.cu,
dsa_launch.cu, the CMake files, serve/, include/, src/ and engines/ are untouched by this run (`git diff
f6b575cd0..HEAD` over models/CMakeLists.txt/.gitignore/serve/include/src/engines/tools/tests empty, re-verified;
serve/qfn_engine.py untouched and no generator run owed). No GPU: no CUDA/HIP test binary, no engine, no
nvidia-smi; nvcc/hipcc/clang verified absent by `command -v` PATH lookups only. Relative paths only; nothing
outside the worktree read, listed or written. No cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no
questions asked. The plan-named modules ran one at a time under CUDA_VISIBLE_DEVICES= and TMPDIR under scratch/;
scratch files and logs under scratch/ only (r12-dsa-ctest.log, r12-dsa-test-bin.log, r12-device-ctest.log,
r12-device-test-bin.log). Plain commit message, authorship and committership Ken Sanislo (verified per commit), no
Co-Authored-By / Claude-Session / Assisted-by / Signed-off-by trailers; no push.