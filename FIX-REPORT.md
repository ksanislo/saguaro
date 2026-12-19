# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, fourth re-review)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST; the review of git diff 16db01c3af..c6c992311, committed as
74beadef2) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md. Findings: one FIX-FIRST driver (F1, the IQ2_M
expert variant), three nits (N1, N2, N3 - all FIXED and re-verified by the review at 803e99274 / 743ab25d2 /
fe4303858), five INFO items (I1-I5, no action). This run changed no code: the review's own verdict text
states "No coder code change is possible in-worktree today; the fix is a manager action"
(REVIEW-RESULT.md:94), and this run re-verifies every evidence leg first-hand at this HEAD (all legs below,
all worktree-contained), re-runs both plan-named test modules green with the review's exact figures (parity
11476/0, fake 73/0, one at a time, CPU-only), and hands F1 back to the manager exactly as the review scopes
it. No GPU was touched: no CUDA/HIP test binary, no engine, no nvidia-smi; no source changed at all, so the
nvcc sm_75 0/0 record stands (the review verified it, I4).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; not fixable in-worktree; manager action

What the review found (REVIEW-RESULT.md:41-94): PLAN-nc-n0-7.md:10 binds "support the published GGUFs
(ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M
variants" (ref/PLAN-nemochonk.md:318), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the supported set ("never
refused"), and the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never drops IQ2_M - yet the coder
deferred it (REPORT:92-109), which the brief's binding clause makes FIX-FIRST whatever the reason. The
review re-verified every leg of the deferral first-hand at this HEAD, including the two new legs the prior
fix-run added; this run re-ran every one of those legs again, first-hand, and each holds:

- No IQ2_M storage type or grid in the tree: `grep -ci "iq2m\|IQ2_M"` = 0 in third_party/ggml/ggml-common.h
  and 0 in include/maya/artifact/gguf_reader.hpp (re-run this run); tools/nemochonk/gguf.py's TYPE_IDS table
  (:14-15, re-read) stops at IQ2_S 22 / IQ1_M 29 - no IQ2_M; and ggml-common.h is byte-identical to the
  pinned copy (diff -q rc=0, re-run this run, via the FetchContent checkout under
  scratch/build-n0-7/_deps/maya_llamacpp-src).
- The pinned checkout's full history defines no GGML_TYPE_IQ2_M in any commit (re-run this run):
  `git log --all -S "GGML_TYPE_IQ2_M"` in scratch/build-n0-7/_deps/maya_llamacpp-src returns ZERO commits;
  `git log --all -G "[iI][qQ]2_[mM]" -- ggml/` returns only 6e9007ae6, the ggml-webgpu i-quant performance
  commit whose "iq2_m" is the create_iq2_m4 WGSL dequant-helper's name, not a storage type. So the review's
  fix option "a pinned llama.cpp ... source defining the type + grid" cannot be satisfied from anything in
  the worktree - at the pin or at any commit it has ever held.
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe - every citation re-read
  in full this run: include/llama.h:147 "= 29, // except 1d tensors"; src/llama-quant.cpp:879
  `case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;`; src/llama-model-loader.cpp:64 "IQ2_M - 2.7
  bpw"; tools/quantize/quantize.cpp:45 " 2.7  bpw quantization"; gguf-py/gguf/constants.py:5757
  MOSTLY_IQ2_M = 29; and the pinned ggml.h's storage enum stops at GGML_TYPE_IQ2_S = 22 (:412, re-read). A
  ftype recipe, not a storage type.
- PRs #35025 / #35052 cannot define the type (the review's leg 2, accepted as recorded): ref/PLAN-nemochonk.md:61
  records #35052 = MTP at merge 3ea58b12 and #35025 = the open GDP recurrent replay PR; neither is a
  quant-type PR.
- bad7d784f (the strata-llama vendor) is NOT an ancestor of HEAD (`git merge-base --is-ancestor` re-run this
  run: NOT-ANCESTOR).
- `git log --all -S "GGML_TYPE_IQ2_M"` over this repo's full history (re-run this run) returns only document
  commits - the seven prior reviews/reports plus this run's review 74beadef2 - no code commit on any branch
  defines the type.
- No published GGUF file exists in the worktree (find over models/ re-run: none); the plan places the
  model's files under /opt/llm/models/... - a path this run never leaves, per the brief.

Why not fixed: the format facts - the block layout, size, scale format and grid of whatever IQ2_M actually
is - do not exist anywhere in the worktree or its git history (the legs above). The two resources that could
carry them are both outside this run's reach: a header read of whichever published file actually carries
IQ2_M (the box action), or a source defining the type that is not in the tree (the pinned checkout's full
history provably has none). The only in-worktree shortcut - coding the variant against the IQ2_M-ftype
recipe's own answer (a file quantized with this toolchain's IQ2_M ftype stores experts as GGML_TYPE_IQ2_S,
src/llama-quant.cpp:879) - is exactly the unverified guess the parity mandate forbids: asserting the
published file's tensor types without reading its header. The review endorses refusing to code against it
today (REVIEW-RESULT.md:90-94), and this run agrees. Settling the plan's own tension (ref/PLAN-nemochonk.md:115
calls IQ2_M a "standard GGUF tensor type"; no such type exists in this tree's ggml or the pin's full history)
is the manager's call, not the coder's.

The hook stays open and refuses loudly on both paths, unchanged and re-checked this run: type_supported
rejects IQ2_M (moe_types.hpp:27-29), moe_forward's guards throw "nemochonk moe: empty or invalid geometry"
on the degenerate k >= ne geometry and "nemochonk moe: unsupported weight type" on IQ2_M (moe.hpp:387-396,
re-read), and moe_gpu_run's up_ok/down_ok refuse it on the device (moe_gpu.cu:424-428). The add-path is
scoped at REPORT:106-108 (one grid + one decode + one case each in row_bytes / wdot32, CPU and device) and
needs no further facts once the header read names an in-tree expert type.

Hand-back to the manager, as the review scopes it (REVIEW-RESULT.md:224-230, bucket 3): (i) a header read of
whichever published file actually carries IQ2_M - the ggml-org file, 37.04 GB per ref/PLAN-nemochonk.md:145
is the named candidate; if its experts are an in-tree type such as IQ2_S, the coder implements that variant
along the scoped add-path with no further facts needed; or (ii) a Ken amendment dropping IQ2_M from N0.7 and
PLAN:10's list. Until one lands, the verdict stays FIX-FIRST.

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED at 803e99274, re-verified by the review; no action this run

The review confirms the fix and re-verifies it (REVIEW-RESULT.md:96-101): the comment (moe.hpp:95-100) names
llama.cpp's x86 path as the goldens' rule (id = 127/amax, ties to even, f16 scale - arch/x86/quants.c:331-346,
which q8_0_quant matches exactly) and states the ARM NEON divergence (id = 1.0f/(amax/127), a 1-ulp tie-flip
risk on ARM hosts). Comment-only; no change this run.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED at 743ab25d2, re-verified by the review; no action this run

The review confirms the fix (REVIEW-RESULT.md:103-108): moe_forward carries moe_gpu_run's geometry guards as
throws (moe.hpp:387-396 vs moe_gpu.cu:416-428) - degenerate geometry, contractions % 32, type_supported over
the weight types, IQ3_S % 256 - minus the two the CPU core does not share (k <= 16 is the kernel's picks[16]
limit; F32/BF16 experts are the CPU core's own), with the comment saying so. Re-read this run; no change.

## N3 (nit) - the guards let k == ne through and the margin seam overran: FIXED at fe4303858, re-verified first-hand by the review; no action this run

The review re-verified the fix under ASan/UBSan at this HEAD (REVIEW-RESULT.md:110-123): the guard rejects
`k >= ne` (moe.hpp:387, re-read this run) with the comment explaining the device asymmetry (the margin seam
reads an unselected k+1-th expert, so k < ne is required; the device computes no margin and deliberately
keeps `k > ne`, moe_gpu.cu:416), and the review's own k == ne repro now terminates on the guard's throw with
zero sanitizer reports. No supported geometry is affected (nano top-10 of 512, tiny top-4 of 16). No change
this run.

## INFO items I1-I5 - no action owed

- I1 (the device router skips the margin seam, zero-filled on download, moe_buffers.cpp:141): fine for N0;
  documented; the N3 guard comment records why the CPU is stricter.
- I2 (the group kernel's work-list atomicAdd order is nondeterministic): harmless by construction (distinct
  (t,j) slots, j-order sum).
- I3 (the full ctest 110 not re-run by the review): only the plan-named modules per instruction; this run
  followed the same rule (below). The range is additive; nothing outside the family links nemochonk_moe.
- I4 (HIP -fsyntax-only gfx1201 impossible on this machine): stands - no ROCm/hipcc/clang; the real hipcc is
  owed to a ROCm host. No source changed this run, so the nvcc sm_75 0/0 record and the 658,432 B object
  (scratch/n0-7/moe_gpu_sm75_w.o) are untouched.
- I5 (IQ3_S has no golden on this machine): the decode was hand-verified against both authorities in the
  first review; the card-validation obligation stands (REPORT:124-127).

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

No code changed this run - the diff since the review 74beadef2 is documentation only - so the binaries in
scratch/build-n0-7 (built by the review's incremental rebuild after the last code change, fe4303858) are
current; the runs below confirm the tree is green at this HEAD:

- Fixture setup: `python3 tools/nemochonk/goldens.py check --out scratch/build-n0-7/nemochonk-fixtures`
  rc=0, sha256-pinned (scratch/n0-7-fixrun4/fixtures.log).
- nemochonk_moe_parity_test: 11476 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun4/parity.log, rc=0).
- nemochonk_moe_fake_test: 73 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun4/fake.log, rc=0).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132: real-weight parity of the CPU core vs the
   nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie rule, unexplained flips 0)
   on the ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity
   of moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community
   file carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - I4).
3. F1's manager action, as the review scopes it: the IQ2_M format facts - a header read of whichever
   published file actually carries IQ2_M (the box action), or a Ken amendment dropping IQ2_M from N0.7. The
   in-worktree source options are closed (the pinned checkout's full history has no commit defining
   GGML_TYPE_IQ2_M; #35025/#35052 are the GDP-replay / MTP PRs). If the header read shows the experts are an
   in-tree type (IQ2_S is the recipe's own answer, llama-quant.cpp:879), the coder implements that variant
   along the scoped add-path with no further facts needed.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden and
model paths are the plan's, the review's and the reports' own citations, never touched; the pinned llama.cpp
reads and its history searches went through the existing FetchContent checkout under
scratch/build-n0-7/_deps, inside the worktree). No GPU test, engine or nvidia-smi run; no cd / cd .., no git
stash, no pkill -f / pgrep -f, no sub-agents, no questions asked - every step decided and carried through.
Scratch: all logs under scratch/n0-7-fixrun4/. Commits: named-path add of this report only (the prior
FIX-REPORT's content is preserved in git at c6c992311, the house pattern); plain message, no Co-Authored-By /
Claude-Session / Assisted-by lines, no push. tools/review_lint.py lints the review file (REVIEW-RESULT.md,
OK at the review), not this report - per the n0-1 and prior fix-run precedent it does not apply here.