VERDICT: MERGE

# REVIEW-RESULT - nc-n0-3 re-review 2 (NemoChonk N0.3: the GDP kernel library, after the F1 fix round)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` at f01fef691 against
PLAN-nc-n0-3.md, REPORT-nc-n0-3.md, FIX-REPORT.md and the refs the plan names (ref/PLAN-nemochonk.md
section 7 row N0.3 at :314, the NR2 guard at :418; ref/DECISIONS-ken-nemochonk.md). The range is 22 commits:
the N0.1 dependency merge 1052a7ea0 (verified empty against the N0.1 tip 02cc38626 at the previous review,
its content reviewed MERGE-WITH-NITS and not re-litigated), the library cd37c298e, the floor->lo nit
d106cdf95, the report 0c3f487c6, review 1 ef8e0ab4e (FIX-FIRST), fix round 7cce15ea0/a3303ba69/da6b95f3f,
fix report 537afd587, review 2 038681aab (FIX-FIRST on F1), and this round's three commits: the F1 code fix
5e0a1bfc5, the claims fix 29d663ea7, the fix report f01fef691. Chain, authorship Ken Sanislo throughout,
`%(trailers)` empty on every commit, no upstream configured (no push), clean tree.

## The FIX-FIRST driver (review 2's F1) - FIXED and verified first-hand

- The code (5e0a1bfc5, gdp.cu only, 2 lines): gdp_step_kernel's value buffer parameter renamed `v` -> `vbuf`
  (declaration gdp.cu:85, its single use gdp.cu:96), resolving the duplicate parameter name against the head
  dimension `int64_t v` (gdp.cu:87). The diff is exactly the reviewer's verified two-token shape, and the
  fixed file is byte-identical to scratch/review-gdp-fixdiag.cu (`diff` empty - the FIX-REPORT's claim
  re-verified). No other use of the buffer parameter survives under the old name (any straggler would have
  been an int64_t-as-pointer error and the compile would fail - it does not).
- The compile (the plan's rule, PLAN-nc-n0-3.md:13, CUDA half): re-run by this review at HEAD, not just
  taken on trust: `/usr/local/cuda/bin/nvcc -std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra
  -I models -c models/nemochonk/kernels/gdp.cu` -> rc 0, zero output (nvcc 13.1, V13.1.115;
  scratch/review-nvcc-head.log empty, scratch/review-nvcc-head.o produced). Compile only - nothing was run
  on a card. The coder's recorded run (scratch/fix-nvcc-sm75.log) is likewise empty.
- The claims (29d663ea7, REPORT-nc-n0-3.md:117-132): the false "this box has no nvcc" paragraph is gone;
  the section now records the off-PATH toolkit, the done compile, the duplicate-parameter bug and the vbuf
  rename, and card check #1 is re-pointed to the HIP half only (hipcc -fsyntax-only gfx1201 + a real HIP
  build of nemochonk_kernels, toolkits only). FIX-REPORT.md (f01fef691) retracts the previous copy's :12
  claim and adopts the I4 probe practice (default root + CMake CUDAToolkit finder, not `which` alone).
  hipcc/clang++ re-probed here: `command -v hipcc clang++ nvcc` finds none on PATH - the HIP half's
  "where you can" clause (PLAN-nc-n0-3.md:13) leaves it to the manager's box, as review 2 accepted, with
  the fix that had to land first now landed.

## Previous findings - re-verified

- N1 (7cce15ea0): the d_conv guard is `d_conv < 2` in both backends (gdp_cpu.cpp:16, gdp.cu:137) and the
  header states the contract (gdp.hpp:40-41) - the latent OOB write at d_conv == 1 (gdp_body.inc's
  `st[(d_conv-2)*istride]`) is closed.
- N2 (da6b95f3f): the pointer-space convention is stated in gdp.hpp:20-21 (host pointers for gdp_cpu.cpp,
  device pointers for gdp.cu, the API copies nothing itself); REPORT card check #2 carries the
  device-memory-harness prerequisite.
- N3 (a3303ba69): the fixture test's local `floor` is renamed `lo` (gdp_fixture_test.cpp:92-95,154);
  grep finds no `floor` identifier in any library or test file (the gdp.hpp:63 "floor" is prose inside the
  clip formula, and `has_floor` is a different, intentional name).
- I1 (the silent whole-step no-op on ckpt != null && slot0 < 0, gdp_cpu.cpp:65 / gdp.cu:184): unchanged,
  accepted as info at review 2 (documented caller-error contract, no caller yet, the failure-mode decision
  belongs to N0.9/N1.1's wiring). I2/I3: no action, as routed.

## Tests re-run at this HEAD (CPU only, one module at a time, CUDA_VISIBLE_DEVICES= + TMPDIR=scratch/tmp)

- Build: `ninja -C scratch/build nemochonk_gdp_test nemochonk_gdp_fixture_test` -> no work to do (the fix
  commits touch gdp.cu - not built with MAYA_ENABLE_CUDA/HIP OFF - and two text files; the CPU binaries
  cannot have moved).
- nemochonk_gdp_test: **28 checks, 0 failed, worst f32-vs-f64 rel 6.27e-07** (scratch/review2b-gdp-test.log)
  - conv 8.15e-08 + bitwise slide, step core 6.27e-07, rows grouped == per-row bitwise, NR2 draft/no-draft
  bitwise with slots 0..18 == the u-update states (worst 1.23e-07), edges no-op.
- nemochonk_gdp_fixture_test: **212 checks, 0 failed, worst rel 6.63e-07**
  (scratch/review2b-gdpf-test.log) - per-seam figures identical to the review's and the report's to the
  digit: f32 conv 1.6e-07 / qkv 1.8e-07 / step 3.7e-07 / state 1.2e-07 / vs-llama 6.6e-07 / norm+wo
  8.3e-08; mx 1.8e-07 / 1.7e-07 / 6.1e-07 / 1.2e-07 / 2.2e-07 / 0 (bitwise).
- The tests really exercise the change (re-checked at review 2 line by line: the f64 references transcribe
  ref.py's gdp() - decay-before-update fused at u==0, l2 eps on the squared norm, out_norm's double-sum-then-
  f32 order, the conv tap order + slide pinned bitwise against the golden; the NR2 test is ref/PLAN-nemochonk.md:418's
  guard in full incl. the mid-token remainder; the vs-llama new_state comparison is the NC BAR's shape at the
  tiny level). This round's code delta is a pure two-token rename in a file the CPU tests do not build; the
  rename's only observable proof is the nvcc compile, which passes.

## Standing checks

- Feature OFF unchanged by construction: 0-line diff in serve/ include/ src/ engines/ over the range;
  additive except .gitignore +1 and root CMakeLists.txt +5 (the add_subdirectory split of the
  MAYA_BUILD_TESTS block, reviewed at review 1 and 2); no runtime/engine/spec surface.
- Generated file: serve/qfn_engine.py untouched (empty diff), no generator run owed - gdp.cu is not a
  generator input.
- Locks/threads/async/stdout interleaving: no surface in the new code (single-threaded library and tests;
  the `stream` parameter is passed through to the backend launch, none created here).
- Tests weakened or inverted: none - the two test files are pure additions over the base; this round's
  range adds no test change at all.
- D-043: the forbidden Maya paths (src/nemochonk, tests/nemochonk, tools/nemochonk-theirs, src/qwen4moe)
  are absent from the tree; every tools/nemochonk/ file in the range is an A entry (the repo's own, from
  N0.1); provenance is llama.cpp 3ea58b12 MIT math transcribed in tools/nemochonk/ref.py + the repo's own
  QFN/DS4 precedent.
- CFG-2: no SAGUARO_* env knob in any code file (the four diff hits are REPORT/review prose).
- No requantizing: N/A (FP32 state math only).
- Paths/secrets: no absolute path outside the repo and no secret-like string in any added code line
  (grep over the diff's + lines: only prose matches on the word "token").
- Commit hygiene per commit in the range: named-path adds only (the three new commits: gdp.cu / REPORT /
  FIX-REPORT), plain messages, no Co-Authored-By / Claude-Session / Assisted-by trailers (verified via
  `%(trailers:only=true)` - empty), no push (no upstream).

## Findings

None new. No correctness bug, no conformance gap, no nit open. Carried info: I1 (the bad-slot silent
no-op, accepted, routed to N0.9/N1.1's wiring); the report's open questions stay routed (decay_min/N0.2,
r = 3/N0.2, the conv-state MTP rebuild/N0.10-N1, the tap-major conv layout/N1.1, the real-weight seam/
N0.2).

GPU work owed to the manager (none run here - CPU only, no engine, no nvidia-smi; the F1 item is removed,
done in-repo): (1) the HIP half of the compile rule - hipcc -fsyntax-only gfx1201 + a real HIP build of
the nemochonk_kernels target (the CMake sets LANGUAGE HIP and links maya_hip_runtime by hand; the root's
GLOB does not cover models/); toolkits only, no card time. (2) The device-memory harness before any GPU
parity run (REPORT card check #2's prerequisite: both test binaries pass host std::vector pointers and
would abort under the gdp.cu backend; gdp.hpp:20-21 states the convention). (3) Then the GPU-vs-CPU
parity, NR2 and rows runs on card (REPORT card checks #2-#4; expect tolerance, not bitwise, on the l2/
out_norm warp trees and the rows/NR2 checks). (4) The real-weight new_state seam with N0.2's slice
goldens (REPORT card check #5). N0.11 (gfx1201 tuning) is separate work.

## Plan conformance

Every item PLAN-nc-n0-3.md binds (plus the ref/PLAN-nemochonk.md:314 N0.3 row the plan points at):

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | LICENCE D-043: build only from MIT sources + the model's params/safetensors + our own DS4/QFN code; never read/copy/port the Maya paths (PLAN:7-9) | done: provenance llama.cpp MIT (ref.py) + repo's own code; forbidden paths absent from tree and this range's history; tools/nemochonk all A entries (the repo's own) |
| 2 | No Saguaro-made quants, no requantizing (PLAN:10-11) | done (N/A: no quantization code; FP32 state math) |
| 3 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done: the library + 2 CPU test modules in ctest; 0-line diff in serve/ include/ src/ engines/; every run here CPU-only |
| 4 | CUDA/HIP sources must compile - nvcc sm_75; HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done: the CUDA half compiled at this HEAD (nvcc 13.1 sm_75 rc 0 zero warnings, re-run by this review, scratch/review-nvcc-head.log); the HIP half's "where you can" clause is void on this box (hipcc/clang++ absent: command -v empty, no /opt/rocm) and is routed to the manager as card check #1, toolkits only - the fix it was waiting on (5e0a1bfc5) landed |
| 5 | Code under the family's library location, one CMake target, tests in ctest (PLAN:14-15) | done: models/nemochonk/kernels/ (gdp.hpp, gdp_body.inc, gdp_cpu.cpp, gdp.cu), one target nemochonk_kernels (models/nemochonk/CMakeLists.txt), two ctest seats labelled nemochonk |
| 6 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done: grep clean over all code in the range |
| 7 | Minimal comments (PLAN:15) | done: the comments are the layout/contract documentation the repo's style demands |
| 8 | REPORT-nc-n0-3.md: what was built, tests run with results, what the card checks must prove (PLAN:16) | done: 0c3f487c6, claims corrected by 29d663ea7 (the no-nvcc paragraph retracted and replaced with the recorded compile + the re-pointed card check #1); this review re-verified every figure |
| 9 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done: verified per commit (`%(trailers)` empty, named-path adds, no upstream) |
| 10 | MANAGER NOTE: Q8_0 dense is the primary real-weight path (PLAN:19-22) | done (N/A for this job: the kernel library consumes activations, no weight loading; the note is recorded and the real-weight seam routed to N0.2 with the goldens) |
| 11 | NC BAR: parity vs llama.cpp 3ea58b12's seams, rel <= ~1.5e-2, near-tie pick rule (PLAN:24-27) | done at the tiny level: the fixture test's vs-llama new_state comparison is 6.6e-07 f32 / 2.2e-07 mx, far inside the bar; GDP has no picks (the near-tie rule does not apply, as the report states); the real-weight run needs the goldens outside git, routed to N0.2 per the plan's own citation |
| 12 | ref/PLAN-nemochonk.md:314 row N0.3: GDP conv4 + 3-update step + gated norm, rows dimension, FP32 state in QFN's (S, H_v, S) layout; MTP rollback by update count; CUDA/HIP one source | done: conv4 + silu (gdp_conv_step), the 3 sequential rank-1 delta updates with decay once before update 0 (gdp_body.inc/gdp_step), gated RMS norm over the v = 64 group (gdp_out_norm), the rows dimension (grouped == per-row bitwise, tested), state (d, h, v) v-fastest (gdp.hpp:29-35), per-update checkpoint slots + gdp_rollback by update count (the #35025 bug class, NR2-tested), one source for both toolkits (gdp.cu) |

No item is open. The two words this lint forbids on a merge verdict do not appear in any row above.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - glob confirms; the
job adds no runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules verified directly, above).

tools/review_lint.py: run on this file before committing - OK.

## Process disclosure

Stayed inside the worktree; relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no
sub-agents; no questions asked. No GPU/engine/nvidia-smi: the only toolkit activity was the nvcc sm_75
compile of gdp.cu (a compile, not a run; the plan's "build GPU code" mandate and compile rule at
PLAN-nc-n0-3.md:13); the nvcc binary itself (/usr/local/cuda/bin/nvcc) and the PATH probes
(command -v hipcc clang++ nvcc) are the same worktree-rule extension review 2 disclosed and justified -
no data outside the worktree read, listed or written. Scratch logs under scratch/ (review-nvcc-head.log,
review-nvcc-head.o, review2b-gdp-test.log, review2b-gdpf-test.log). The two test modules ran one at a
time under CUDA_VISIBLE_DEVICES= and TMPDIR=scratch/tmp. REVIEW-RESULT.md is the only file written and
committed (named-path add, replacing review 2's copy per the house pattern); no code edited; no Co-
Authored-By / Claude-Session / Assisted-by lines; no push.