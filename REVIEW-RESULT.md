VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-5 eleventh review (after the tenth review's disposition run): the plan's required CUDA/HIP compile (row 8) is DONE - the nvcc sm_75 leg reproduced first-hand at this HEAD, the fix verified necessary and effective - the job is mergeable; two documentation-only nits remain

Eleventh review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (HEAD `4b269e7c3`, 40 commits)
against PLAN-nc-n0-5.md, REPORT-nc-n0-5.md, FIX-REPORT.md and ref/PLAN-nemochonk.md's N0.5 row (:316),
superseding the tenth review at `1c366b227` (VERDICT: FIX-FIRST, row 8 the sole driver of the nine
FIX-FIRST rounds from the re-review `81cbca5f5` through it). The delta since that review is four commits:
`55a4e468f` (the tenth review's N4 nit - the REPORT header's dsa.cu stat corrected to +7/-6, verified),
`bbf852b9b` (the FIX-REPORT's disposition, written while the row was still open and handing it back with
commands), `43cc6772e` (the device-compile fix: dsa.hpp's inline core marked NEMOCHONK_HD, the HIP CMake
wiring, hip_syntax_check.py's models/ include), and `4b269e7c3` (the REPORT's row-8 section: the compile
DONE on mangonel, with commands and figures). Authorship and committership Ken Sanislo over all 40 range
commits, trailers empty (verified per commit), no upstream (`git rev-parse @{u}`: none), working tree clean
at review time.

The row the prior rounds held FIX-FIRST - "CUDA/HIP sources must compile (nvcc sm_75 for CUDA; HIP
-fsyntax-only for gfx1201 where you can)" (PLAN-nc-n0-5.md:13) - was blocked because every check looked only
at PATH: nvcc/hipcc/clang are all absent from PATH, which is what made ten consecutive `command -v` checks
conclude "no toolkit on this box". The toolchains are on this box, off PATH: `/usr/local/cuda-13.1/bin/nvcc`
and the ROCm syntax toolchain the report names. This review re-ran the CUDA leg first-hand (building GPU
code; no GPU program executed) and reproduces the report's figures to the digit.

## Verdict

MERGE-WITH-NITS. Row 8 is done: the CUDA leg verified first-hand at this HEAD (below), the HIP leg reported
done with its in-tree tool change verified here - the ROCm toolchain the check needs sits outside this
review's permitted paths, so that leg is accepted on the report's record rather than re-run (the point is
disclosed under N5). The fix the compile forced (43cc6772e) is verified necessary and effective: the pre-fix
dsa.hpp fails nvcc with exactly the 6 errors the report records, and the current source compiles both files
clean under -Wall -Wextra with 0 spills and the report's register figures. No correctness finding is open: F1
fixed at f6b575cd0 and re-verified (31/0, dsa.cu untouched since), and the two plan-named CPU modules are
green at this HEAD with every report figure reproducing. The two new nits are documentation-only - a stale
process line in the report header (N5) and a stale factual claim in a dsa.cu comment (N6); neither touches
code behaviour, and N6 specifically must NOT be acted on in this round: dsa.cu is frozen at the point the
compile ran, and editing it would re-open that pin. Nothing stands between this job and the manager's
card-box list below.

## Findings by severity

**F2 (the compile row, conformance row 8): DONE at `43cc6772e` + `4b269e7c3` - the former sole FIX-FIRST
driver, closed this round.** The plan row is PLAN-nc-n0-5.md:13; N0.5 adds exactly such sources (models/
nemochonk/kernels/dsa.cu, kernels/dsa_launch.cu). The coder closed it rather than handing it back a
sixth time: the first compile run FAILED (nvcc refused dsa.cu with 6 errors; ROCm's clang the same three
calls - REPORT:94-96), the fix landed (43cc6772e), and the re-run is recorded DONE with exact commands and
figures (REPORT:93-122). I verified the CUDA leg first-hand this round (below) and the fix's necessity by
compiling the pre-fix header myself: it fails nvcc with exactly the 6 recorded errors. The HIP leg I could
not re-run - tools/hip_syntax_check.py needs a ROCm toolchain outside the worktree, barred by this review's
brief (N5) - so it rests on the report's record; its in-tree parts (the tool's models/ variant and sweep, the
macro's __HIPCC__ branch, the in-tree hip_compat cuda_runtime.h the tool force-includes) are verified
sound here, and the mechanism is the one I did verify under nvcc. The CMake CUDA build is current at this
HEAD (built, not run, as the report states); the CMake HIP path is disclosed as not configure-tested
(REPORT:99-101) and is listed for the manager as an optional item.

**F1 (the first review's correctness finding): FIXED at `f6b575cd0`, unchanged since, re-verified.** The
device topk_kernel's margin (dsa.cu:201) is the CPU core's (k+1)-th-largest definition (dsa.hpp's
select_picks: nth_element for the k-th, fmax over the tail for the (k+1)-th); the {5,5,5,3} topk-2 case
(dsa_device_test.cpp:161-173) and the all-tied row (:128-142) are green at this HEAD (31/0 below), and
dsa.cu / dsa_device_test.cpp are byte-unchanged since the fix (empty diff, re-verified). The 1289-check
parity run still pins the same CPU arithmetic.

**N5 (new, nit - documentation): the REPORT header's process line is stale.** REPORT-nc-n0-5.md:13-14 says
"the only path outside the worktree is the run brief's own venv python (/opt/llm/saguaro/.venv/bin/python)",
but item 1's compile commands (REPORT:102-118) cite `/usr/local/cuda-13.1/bin/nvcc` and the ROCm/ggml
toolchains under /data/llm/toolchains - paths outside the worktree. The header line was written for the
original steps 0-2 run; the compile section did not update it. No technical effect on the tree; the next
report touch should carry the accurate line. For the record: this review's own re-run used the same system
nvcc path (a compiler, not a data path - building GPU code is within this review's brief) and did NOT touch
the /data/llm toolchain paths; whether the compile run itself was authorised for those paths is the
manager's to confirm - the plan's row 13 is the requirement it closes, and the plan assigns card-box work to
the manager.

**N6 (new, INFO - documentation): dsa.cu:17-20's factual premise is stale.** The comment says "This tree has
no nvcc and no hipcc" - nvcc is on this box (off PATH, at /usr/local/cuda-13.1), which is exactly what this
review compiled with. The scoping decision the comment records (the int8 TC/WMMA score paths are N0.11's,
the dp4a path is the one the CPU test pins bit for bit) stands on the plan's own N0 rule (PLAN-nc-n0-5.md:12
- no GPU, no card time in this job) and on the tree's rule that a kernel checked against another copy of
itself proves nothing; it does not depend on the toolkit's absence, so the decision is unchanged. No action
this round: dsa.cu is unchanged since f6b575cd0 and is the exact source the compile and the CPU runs tested;
a comment edit there would break that pin for no gain. Fold the wording into the next card-box touch.

**N1, N3, N4: fixed and verified** (`16712baae` the barrier count - 14 runtime barriers in topk_kernel, the
F1 fix removed none; `03ef72298` the header refresh; `55a4e468f` the +7/-6 stat - verified this round: the
header now reads +7/-6 and `git show --numstat f6b575cd0` confirms it). **N2: closed** (the third review's;
nothing in the tree).

**F3 (the real-weight NC BAR): no coder action** - the plan's goldens are "not in git" (PLAN-nc-n0-5.md:28)
and sit outside the worktree; the in-git leg is green (1289/0 below, the unexplained-flip check enforced at
dsa_index_test.cpp:143, not printed). Card-box item 2.

**F4 (the int8 TC / WMMA paths): scoping accepted again** - N0.11's per ref/PLAN-nemochonk.md:322 and
PLAN-nc-n0-5.md:12; recorded at the point of decision (dsa.cu:17-20, now N6's subject); all eleven reviews
accept it.

**I1 (ord_key orders -0.0 strictly below +0.0, dsa.cu:28-32): declined by the coder, accepted again.** The
asymmetry is real against source and measure-zero for the parity path (neither the fixtures nor the
synthetic rows carry -0.0). The prior reason for not landing it - keep dsa.cu pinned to the compile point -
now has a second leg: the compile is done, so the manager can fold the one-liner into the next card-box
touch (item 1's run would witness it on real hardware either way). No change.

No test was changed from answered to refused and no assertion weakened across the whole range: every test
file in the range is an addition (the range's M entries are .gitignore and root CMakeLists.txt - both N0.1's
- plus the review/FIX-REPORT markdown), and the fix cycle added a check case and turned a divergent output
green.

## Verified first-hand at this HEAD

- The compile (the round's substance), CPU-box only, CUDA_VISIBLE_DEVICES= set, objects under scratch/r13/:
  `/usr/local/cuda-13.1/bin/nvcc -std=c++17 -arch=sm_75 -Imodels -Iengines/qfn/include -c` on
  models/nemochonk/kernels/dsa.cu and dsa_launch.cu: rc 0 / rc 0, no output (scratch/r13/nvcc-dsa.log,
  nvcc-launch.log). With -Xcompiler -Wall,-Wextra -Xptxas -warn-spills,-v: rc 0, 0 warnings, 0 spills, and
  the report's exact figures - topk_kernel 42 registers + 21504 B smem, i8 score 63, f32 score 64,
  layer_norm 48 (scratch/r13/nvcc-dsa-verbose.log); the report's -warn-double-usage note about the f64 sums
  in layer_norm / score_f32 matches the source (the CPU core's order, by design).
- The fix is necessary and effective: the pre-fix dsa.hpp (`43cc6772e~1`, compiled via
  -Iscratch/r13/oldhpp ahead of -Imodels) fails nvcc with exactly the 6 errors the report records -
  layer_norm (dsa.cu:49), score_f32 (:62), f16_round (:85) called from __global__ functions, each doubled by
  the device-visibility error (scratch/r13/nvcc-oldhpp3.log) - and the current source compiles clean. The
  marking is complete: all 17 function definitions in dsa.hpp carry NEMOCHONK_HD (grep-verified);
  select_picks (dsa.hpp:226) is the only unmarked function, host-only by design, called only from dsa.cpp:63
  and never from a kernel (the device pick is topk_kernel). The std::min replacements in quant_kv /
  dequant_kv are the same comparison; the score_i8 reflow is signature-only.
- CMake: the CUDA build (scratch/build-cuda - MAYA_ENABLE_CUDA=ON, CMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75, all read from the cache) is current at this
  HEAD - ninja "no work to do", the nemochonk_kernels objects (dsa.cpp.o, dsa.cu.o, dsa_launch.cu.o) newer
  than their sources, built not run, as the report states. The HIP wiring is verified against source:
  cmake/hip_backend.cmake's .cu->HIP glob covers src/ bench/ tests/ only (:147-151), so
  models/nemochonk/CMakeLists.txt:15-17's LANGUAGE HIP marking is necessary and correctly placed; :21-23's
  PRIVATE link names ${_maya_gpu_runtime_target}, set at root CMakeLists.txt:237-244 (CUDA::cudart_static /
  CUDA::cudart / maya_hip_runtime - the target exists at cmake/hip_backend.cmake:122-127) and in scope at
  add_subdirectory (:2910).
- The HIP leg's in-tree parts: tools/hip_syntax_check.py's models/ variant (:44-45, -I models) and the
  default sweep's models/ inclusion (:71) are sound - the only models/ .cu files are nemochonk's two, both
  resolving their includes under -I models plus the tool's forced -include of the in-tree
  include/maya/hip_compat/cuda_runtime.h (the tool's command, :86-88), and NEMOCHONK_HD expands
  __host__ __device__ under __HIPCC__ exactly as under __CUDACC__. The report's HIP run itself (2 of 2
  clean, the 93/93 sweep, the old-header failure, the tools/test_hip_compat.py 10 OK) is accepted on its
  record: the check's --rocm toolchain sits outside this review's permitted paths, so I did not re-run it
  (N5 records the point).
- Tests re-run, one at a time, CPU only (CUDA_VISIBLE_DEVICES=, TMPDIR=$PWD/scratch, logs under
  scratch/r13/): ninja in scratch/build "no work to do" (the binaries match the sources - dsa.hpp's macro is
  empty in a plain C++ build and the std::min rewrite is the same comparison, so the CPU output cannot
  move); ctest ^nemochonk_dsa_test$ 2 of 2 Passed with its FIXTURES_REQUIRED nemochonk_fixtures dependency;
  the binary directly 1289 checks, 0 failed, every report figure reproducing to the digit - score rel
  0.00e+00 vs ref.py and 2.89e-07 / 3.19e-07 (f32 blk.2/blk.5, bar 1e-5), 2.57e-07 / 8.82e-07 (mx, bar
  1e-2) vs llama.cpp 3ea58b12's seams; int8 4.29e-03 / 3.80e-03 / 4.75e-03 / 4.25e-03 (bar 1.5e-2); 2/4/2/3
  raw int8 pick flips, 0 unexplained on all four seams (enforced at dsa_index_test.cpp:143); top-2048 of n
  = 2047..1048576 in position order; the int8 path over 64 rows at 0.0116 of the largest score. ctest
  ^nemochonk_dsa_device_test$ 1 of 1 Passed; the binary 31 checks, 0 failed, including the {5,5,5,3} topk-2
  F1 case (dsa_device_test.cpp:161-173) and the all-tied row (:128-142). dsa.cu / dsa_launch.cu / dsa.cpp /
  dsa_device.hpp / tests are byte-unchanged since f6b575cd0 (empty diff over those paths, re-verified), so
  the CPU arithmetic pinned above is exactly the arithmetic the compile saw.
- The step-0 merge's cleanliness re-verified: `git diff 02cc38626 526864621` empty - the merge took nc-n0-1's
  tip verbatim (that branch was reviewed to MERGE-WITH-NITS in its own job; its content is not re-reviewed
  here).
- Feature OFF unchanged by construction: serve/ include/ src/ engines/ are 0-line diffs over the whole range
  (re-verified by `git diff --name-only`); the generated serve/qfn_engine.py is untouched and no generator
  run is owed; the only shared files are N0.1's .gitignore +1 and root CMakeLists.txt +5. No
  locks/threads/async in the new code (single-threaded kernels and tests - no nested acquire of a
  non-reentrant lock, no stdout-interleaving surface; each test binary prints its summary at exit). No
  SAGUARO_* env knobs (CFG-2 grep over models/nemochonk + tools/nemochonk: 0 hits, re-run). No absolute
  paths outside the repo and no secrets in the code (the token* hits are tensor names; the /opt/llm mentions
  in the markdown are the plan's own golden-location citation, quoted, not a path the code reads).
- D-043 re-checked: every forbidden path absent from the tree (src/nemochonk, tests/nemochonk, src/qwen4moe,
  tests/qwen4moe, tools/qwen4moe, docs/qwen4moe, tools/qwen4moe_*, cmake/qwen4moe.cmake - all absent,
  re-verified) and from the range's history (0 commits touch them); tools/nemochonk is the repo's own (added
  by the N0.1 merge); provenance remains llama.cpp 3ea58b12 (MIT, via ref.py's transcription) + the repo's
  own DS4 / gguf_reader.
- Not re-run (not plan-named for N0.5, carried from the first review's I3 and every prior round): the full
  ctest suite and the base tests; the report's "ctest 103/103" and the coder's scratch hipcheck / synchk
  runs are taken on their records - Feature OFF is unchanged by construction rather than by a base-suite run.

## Plan conformance

| # | Item (source) | Status |
|---|---|---|
| 1 | Build from N0.1 - the branch carries the tiny fixtures + llama.cpp seams the parity check reads (PLAN-nc-n0-5.md:3-4; ref/PLAN-nemochonk.md:316) | done - merge `526864621`, clean (empty diff vs the nc-n0-1 tip `02cc38626`, re-verified this round) |
| 2 | DSA indexer: scores over the causal end, the int8 (dp4a) path (ref/PLAN-nemochonk.md:316) | done - score_f32 / score_i8 (dsa.hpp), vs ref.py exact and vs llama.cpp at the bar (dsa_index_test.cpp); 1289/0 re-run green at this HEAD |
| 3 | top-2048 to 1M + dense below 2048 keys (same row) | done - select_picks + topk_kernel; CPU tested to n = 1048576 (re-run green); the device radix is card-box item 3 below |
| 4 | int8 K/V + key store (same row) | done - quant/dequant key + kv (dsa.hpp); byte arithmetic tested (dsa_index_test.cpp:233-239: 132 B key, 528 B K/V, 6.23 GB at 1M) |
| 5 | LICENCE D-043: MIT sources only, never the Maya paths (PLAN-nc-n0-5.md:7-9; ref/DECISIONS.md:57) | done - every forbidden path absent from tree and range history (re-verified); tools/nemochonk is the repo's own; provenance llama.cpp MIT + repo DS4/gguf_reader |
| 6 | No Saguaro-made quants; published GGUFs as offered, no requantizing (PLAN-nc-n0-5.md:10-11) | done - the library quantizes activations/keys to int8 per the plan's own store rule, not a requantize of model weights; no GGUF load in this job |
| 7 | N0 = library + CPU parity tests + the fake backend; no runtime dep, no GPU, no card time (PLAN-nc-n0-5.md:12) | done - nemochonk_kernels, nemochonk_dsa_test (CPU parity), the stub device test as the fake backend; no runtime wiring; the compile row closed without running any GPU program |
| 8 | CUDA/HIP sources must compile (nvcc sm_75 / HIP -fsyntax-only gfx1201) (PLAN-nc-n0-5.md:13) | done - the nvcc sm_75 compile of both .cu files reproduced first-hand at this HEAD (rc 0, 0 warnings under -Wall -Wextra, 0 spills, the report's register/smem figures to the digit); the pre-fix dsa.hpp fails nvcc with exactly the 6 errors recorded (scratch/r13/nvcc-oldhpp3.log), so `43cc6772e` is necessary and effective; the CMake CUDA build is current (built, not run); the HIP gfx1201 leg is reported done (REPORT:113-118) with its in-tree tool change verified here - the ROCm toolchain sits outside this review's permitted paths, so that leg is accepted on the report's record (N5). This was the sole blocker of the prior nine FIX-FIRST rounds; it is closed |
| 9 | Code under the family's library location, one CMake target, tests in ctest (PLAN-nc-n0-5.md:14-15) | done - models/nemochonk/kernels/, target nemochonk_kernels (models/nemochonk/CMakeLists.txt:18), ctest nemochonk_dsa_test + nemochonk_dsa_device_test (both run via ctest this round) |
| 10 | No SAGUARO_* env knobs (CFG-2); minimal comments (PLAN-nc-n0-5.md:15) | done - grep clean (0 hits, re-run); comments short and load-bearing (N6 is a stale factual claim in one, not a volume issue) |
| 11 | REPORT: what was built, tests run with results, what the card checks later must prove (PLAN-nc-n0-5.md:16) | done - REPORT-nc-n0-5.md covers all three; the header is current except the stale process line (N5, documentation only); FIX-REPORT.md dispositions every prior finding |
| 12 | Commit named paths only, plain message, no attribution, no push (PLAN-nc-n0-5.md:17) | done - 40 commits over the range, named-path, authorship and committership Ken Sanislo throughout, trailers empty, no upstream (all re-verified) |
| 13 | MANAGER NOTE: Q8_0 dense is the primary real-weight path (PLAN-nc-n0-5.md:19-22) | done - acknowledged; N/A to a kernel library (no GGUF load), relevant only to the real-weight NC BAR (card-box item 2) |
| 14 | NC BAR: seams on llama.cpp's picks, rel <= ~1.5e-2, near-tie rule, 0 unexplained flips, q8_0_act SIMD rounding (PLAN-nc-n0-5.md:24-28) | done on the in-git tiny fixtures (every figure reproduced above); the plan's real-weight goldens are outside the worktree ("not in git", :28), so the real-weight run is card-box item 2 |

The plan names no PLAN-UPDATE / RCA as binding (none exists in the tree - carried verification), so the
table above is the plan's own rules plus the ref/PLAN-nemochonk.md N0.5 row it points at. All 14 rows are
done; row 8 - the nine-round blocker - is closed this round with the CUDA leg reproduced first-hand and the
HIP leg accepted on the report's record. No test was changed from answered to refused and no assertion
weakened.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree - verified by ls;
the job adds no runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules were verified directly by
grep and tree inspection).

## GPU work owed to the manager

Listed, not run here (this review executed no GPU program, no engine, no nvidia-smi; the only compiles it
ran were the report's own nvcc -c invocations - building GPU code, CUDA_VISIBLE_DEVICES= set, objects under
scratch/r13/):

1. Real device execution past blockDim 1: the radix histogram's atomicAdd across threads, the kTopkBlock =
   1024 shared scan (dsa_device.hpp), the __syncthreads placement (14 runtime barriers in topk_kernel - the
   F1 fix removed none), the dynamic shared-memory size index_scores_i8_device requests (dsa_launch.cu:27-28),
   and the launch configurations at dsa_launch.cu:15, :21, :28, :34 (the <<<...>>> syntax is now compiled by
   nvcc and reported by ROCm's clang; it is not yet executed).
2. The NC BAR on real weights, against the goldens the plan places at /opt/llm/models/... (F3 - outside the
   worktree, the manager's box).
3. top-2048 over 1,048,576 keys on the device (the CPU core does it; the kernel's radix is exercised
   in-worktree only to 262144).
4. The int8 tensor-core / WMMA score paths, if N0.11 wants them (F4).
5. Optional, when a full ROCm CMake configure is available: configure the family's HIP build to exercise
   models/nemochonk/CMakeLists.txt:15-23 (the LANGUAGE HIP marking + runtime link - disclosed as not
   configure-tested, REPORT:99-101). The HIP syntax leg itself can be re-run first-hand there in seconds
   with the FIX-REPORT's hip_syntax_check.py command.
6. Optional: the I1 one-liner (ord_key's signed-zero ordering) can ride the next device touch - the compile
   pin it was held for no longer binds, the compile being done.

## Proportionality

The code is mergeable. Every prior round's correctness finding is fixed and re-verified, the ten-round
blocker is closed with the fix's necessity and effect demonstrated first-hand under nvcc, and the two new
nits are documentation-only - N5 for the next report touch, N6 explicitly not to be touched this round
(dsa.cu is pinned to the compile point). The HIP leg rests on the report's record only because this review's
brief bars the toolchain paths; the in-tree mechanism is the one verified under nvcc, and the manager can
re-run the HIP check on the card box directly. This is the first merge verdict on this job in eleven
reviews.

## Process

REVIEW-RESULT.md is the only file written and committed (named-path replace per the house pattern); no code
edited; no GPU program run, no engine, no nvidia-smi - the compiles were the report's own nvcc -c
invocations (building GPU code, CUDA_VISIBLE_DEVICES= set); relative paths only, the one absolute path being
/usr/local/cuda-13.1/bin/nvcc (a compiler, not a data path - building GPU code is within this review's
brief); the /data/llm toolchain paths the report names were NOT touched (N5); no cd, no git stash, no pkill
- f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines.
Temp files and logs under scratch/ only (scratch/r13/: nvcc-dsa.log, nvcc-launch.log,
nvcc-dsa-verbose.log, nvcc-oldhpp3.log, dsa_sm75.o, dsa_launch_sm75.o, dsa-ctest.log, dsa-test-bin.log,
device-ctest.log, device-test-bin.log; scratch/r13/oldhpp/ the pre-fix header from git).
tools/review_lint.py: OK.