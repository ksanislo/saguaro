# FIX-REPORT - nc-n0-3 re-review responses (REVIEW-RESULT.md at 038681aab, verdict FIX-FIRST)

Fix role, run after 038681aab (the re-review commit). This file replaces the previous round's FIX-REPORT
(537afd587) per the house pattern; that copy's F1 section ("no nvcc/hipcc/clang++ on this box", its :12)
was false as to nvcc and is retracted here and corrected in REPORT-nc-n0-3.md (see F1 below). Two fix
commits, each named-path add only, plain messages, no attribution lines, no push. Tests re-run at final
HEAD: ninja no-work over the nemochonk TUs, `nemochonk_gdp_test` 28 checks 0 failed worst 6.27e-07,
`nemochonk_gdp_fixture_test` 212 checks 0 failed worst 6.63e-07 - every figure identical to the review's
I2 reproductions. CPU only: CUDA_VISIBLE_DEVICES= and TMPDIR=scratch/tmp on every run, one test module at
a time, logs under scratch/ (fix2-rebuild.log, fix2-gdp-test.log, fix2-gdpf-test.log). The only toolkit
activity was compiling gdp.cu with nvcc - a compile, not a run; no card, no engine, no nvidia-smi.

## F1 - the compile rule deferred on a false premise, and gdp.cu failing it - FIXED (5e0a1bfc5, 29d663ea7)

- The code fix (5e0a1bfc5): gdp_step_kernel's value buffer parameter renamed `v` -> `vbuf` (gdp.cu:85 and
  its single use at gdp.cu:96) - the reviewer's verified two-token shape, resolving the duplicate
  parameter name against the head dimension `int64_t v` (gdp.cu:87). The dimension side is untouched, so
  the kernel's reads of `v` (gdp.cu:92-94,96,102,105-106) keep their meaning. The file is now
  byte-identical to the review's scratch/review-gdp-fixdiag.cu.
- The compile, recorded (the plan's rule, PLAN-nc-n0-3.md:13, CUDA half):
  `/usr/local/cuda/bin/nvcc -std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra -I models
  -c models/nemochonk/kernels/gdp.cu` -> rc 0, zero warnings (scratch/fix-nvcc-sm75.log, empty; nvcc
  13.1, V13.1.115). Before the rename the same invocation failed with the review's 11 errors
  (scratch/review-nvcc-sm75.log). Compile only - nothing was run on a card.
- The claims (29d663ea7): REPORT-nc-n0-3.md's card-checks section no longer claims "this box has no
  nvcc" - it now records the off-PATH toolkit (/usr/local/cuda/bin/nvcc; `which` alone was the probe,
  three times over), the CMake CUDAToolkit-finder corroboration, the done compile, the duplicate-parameter
  bug it caught, and why grep-level name coverage could not catch it. The previous FIX-REPORT's repeat of
  the claim (its :12) is retracted by this replacement.
- Card check #1 re-pointed (REPORT-nc-n0-3.md): the nvcc sm_75 half is recorded as done in-repo; what is
  owed to the manager is only the HIP half - hipcc -fsyntax-only at gfx1201 and a real HIP build of the
  nemochonk_kernels target (toolkits only, no card time). The F1 fix had to land first: the duplicate
  name fails hipcc identically.
- The false premise's root cause (the review's I4): "no toolkit" was probed with `which` alone in the
  report, the first review and the last fix report. Corrected practice, adopted here: probe the
  /usr/local/cuda default root and CMake's find_package(CUDAToolkit) as well before claiming absence.

## Previous N1 / N2 / N3 - already fixed last round, re-verified by this review - no new change

The re-review verified all three fixed (N1 the d_conv < 2 guard in both backends + the header contract,
7cce15ea0; N2 the pointer-space convention in gdp.hpp:20-21 + REPORT card check #2's rewording,
da6b95f3f; N3 the fixture test's `floor` -> `lo`, a3303ba69). Nothing further was owed; this round's
test re-runs are green on top of them.

## I1 - gdp_step's silent whole-step no-op on a bad slot - unchanged (info; the review accepted the routing)

The review accepted the last round's reasons (documented caller-error contract at gdp.hpp, no caller yet,
the failure-mode decision belongs to N0.9/N1.1's wiring). Still info; flagged for the wiring job.

## I2 / I3 - informational - no action

I2's claims were re-verified first-hand by the review at the previous HEAD and are unchanged here except
for the two commits above; the test re-runs at this HEAD reproduce every figure (28/0 worst 6.27e-07;
212/0 worst 6.63e-07; per-seam figures to the digit). I3's open questions stay routed (decay_min/N0.2,
r=3/N0.2, the conv-state MTP rebuild/N0.10-N1, tap-major/N1.1, the real-weight seam/N0.2).

## GPU work owed to the manager (none run here - CPU only, no engine, no nvidia-smi)

1. ~~The F1 rename + nvcc sm_75 compile~~ - DONE in-repo (5e0a1bfc5; the compile is recorded above and
   in REPORT). Removed from the owed list.
2. The HIP half of the compile rule: hipcc -fsyntax-only at gfx1201 + a real HIP build of the
   nemochonk_kernels target (the CMake names its own LANGUAGE HIP and links maya_hip_runtime by hand; the
   root's GLOB does not cover models/). hipcc/clang++ genuinely absent here (PATH; no /opt/rocm); the
   rule's "where you can" puts this on the card box. Toolkits only - no card time.
3. The GPU-vs-CPU parity runs (REPORT card checks #2-#4) need the device-memory harness first: both test
   binaries pass host std::vector pointers; on a GPU build they abort at the first launch (gdp.hpp:20-21
   states the convention). Device allocations + copies (or managed memory) are new code; expect
   tolerance (not bitwise) on the l2/out_norm warp trees and the rows/NR2 bitwise checks.
4. The real-weight new_state seam (REPORT card check #5) with N0.2's slice goldens - later job, not this one.

## Process disclosure

Stayed inside the worktree; relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no
sub-agents; no questions asked. No GPU/engine/nvidia-smi: the only toolkit activity was the nvcc sm_75
compile of gdp.cu (a compile; the plan's "build GPU code" mandate; logs under scratch/). serve/qfn_engine.py
untouched (no generator surface involved; gdp.cu is not a generator input). Scratch files and logs only
under scratch/; the two test modules run one at a time under CUDA_VISIBLE_DEVICES= and TMPDIR=scratch/tmp;
two fix commits (5e0a1bfc5 gdp.cu, 29d663ea7 REPORT-nc-n0-3.md) each a named-path add, then this report
committed by named path; no Co-Authored-By / Claude-Session / Assisted-by lines; no push.