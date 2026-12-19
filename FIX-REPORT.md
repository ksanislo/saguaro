# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, third re-review)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST; the review of git diff 16db01c3af..e2e0424d8, committed as
01c0949e8) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md. Findings: one FIX-FIRST driver (F1, the IQ2_M
expert variant), three nits (N1, N2, N3 - all FIXED and verified by the review at 803e99274 / 743ab25d2 /
fe4303858), five INFO items (I1-I5, no action). This run changed no code: F1's fix remains a manager action -
the review's own scope ("no coder code change is possible in-worktree today", REVIEW-RESULT.md:63-64) - and
this run narrows the manager's options with two new evidence legs (below: the pinned checkout's full history
defines no GGML_TYPE_IQ2_M in any commit, and PRs #35025/#35052 are the GDP-replay / MTP PRs, not quant-type
PRs), re-verifies every other leg first-hand at this HEAD, and re-runs both plan-named test modules green
with the review's exact figures (parity 11476/0, fake 73/0, one at a time, CPU-only). No GPU was touched: no
CUDA/HIP test binary, no engine, no nvidia-smi; no source changed at all, so the nvcc sm_75 0/0 record stands
(the review verified it, I4).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; manager action, with the worktree's remaining source options now closed off

What the review found (REVIEW-RESULT.md:32-64): PLAN-nc-n0-7.md:10 binds "support the published GGUFs (ggml-org
MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M variants"
(ref/PLAN-nemochonk.md:318), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the supported set ("never refused"), and
the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never drops IQ2_M - yet the coder deferred it
(REPORT:92-109), which the brief's binding clause makes FIX-FIRST whatever the reason. The deferral's evidence
was re-verified by three reviews; this run re-ran every leg first-hand at this HEAD and added the two legs
below. The verdict stays FIX-FIRST until the manager supplies the format facts or Ken amends the row - and
after this run, the worktree's own sources provably cannot.

Every prior leg, re-verified first-hand this run (worktree-contained, relative paths):

- No IQ2_M storage type or grid in the tree: third_party/ggml/ggml-common.h has zero "iq2m" hits and is
  byte-identical to the pinned llama.cpp's copy (diff -q rc=0, via the FetchContent checkout under
  scratch/build-n0-7/_deps/maya_llamacpp-src, the same one CMakeLists.txt:2543 pins); include/maya/artifact/
  gguf_reader.hpp's type-name list stops at case 42; tools/nemochonk/gguf.py's type table (its :14-15) stops
  with the same set (IQ2_S 22, IQ1_M 29 - no IQ2_M).
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe - re-read in full this
  run: include/llama.h:147 "= 29, // except 1d tensors"; src/llama-quant.cpp:879 maps it to GGML_TYPE_IQ2_S
  on the general tensor path, :499-530 route token-embd / attn-output / every-eighth-FFN-down tensors to
  IQ3_S and 1-D tensors to Q5_K/Q4_K; src/llama-model-loader.cpp:64 names it "IQ2_M - 2.7 bpw";
  tools/quantize/quantize.cpp:45 " 2.7  bpw quantization"; gguf-py/gguf/constants.py:5757 MOSTLY_IQ2_M = 29.
  The pinned ggml.h's storage enum stops at IQ2_S = 22 - a ftype recipe, not a storage type.
- bad7d784f (the strata-llama vendor) is NOT an ancestor of HEAD (git merge-base --is-ancestor re-run:
  NOT-ANCESTOR), and its vendored tree adds nothing: its strata-llama's ggml.h stops at IQ2_S = 22
  (git grep re-run), and its metal engine mentions "UD-IQ2_M" once in a comment
  (engine/metal/src/poly/quantized.cpp:407).
- `git log --all -S "GGML_TYPE_IQ2_M"` over this repo's full history returns only document commits (the
  five reviews/reports plus this one) - no code commit on any branch defines the type; the broader
  `git log --all -G "[iI][qQ]2_[mM]"` returns only prose commits, including the N0.2 loader's own treatment
  of IQ2_M as "the plan's 2.75-bit sizing estimate" (869c169ed).
- The only trace in the tree is the sizing comment include/maya/kernels/glmd_batch.hpp:95 ("IQ2_M ~ 2.75
  bits", bytes_per_weight = 0.34375) and this job's deferral comments (moe.hpp:12, moe_types.hpp:4).

NEW leg 1 - the pinned checkout's full history defines no GGML_TYPE_IQ2_M in any commit. CMakeLists.txt:2543
pins GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d with GIT_SHALLOW FALSE, so the FetchContent checkout
under scratch/build-n0-7/_deps carries the upstream history (its refs reach commits newer than both PRs -
e.g. #35193). In it: `git log --all -S "GGML_TYPE_IQ2_M"` returns ZERO commits, and
`git log --all -G "[iI][qQ]2_[mM]" -- ggml/` returns only 6e9007ae6, a ggml-webgpu i-quant performance
commit whose "iq2_m" is the create_iq2_m4 dequant helper's name (a 4-values-at-a-time routine for the
existing IQ2 types, not a storage type). So the review's fix option "a pinned llama.cpp ... source defining
the type + grid" (REVIEW-RESULT.md:61) cannot be satisfied from anything in the worktree: the pinned
llama.cpp - at its pin or at any commit it has ever held - has no IQ2_M storage type, only the recipe above.

NEW leg 2 - PRs #35025 / #35052 cannot define the type. The tree's own references identify both:
ref/PLAN-nemochonk.md:61 records "merged ... #35052 (MTP, 12-18), at merge 3ea58b12; open #35025 (GDP
recurrent replay)", and the pinned checkout's history confirms it - 3ea58b123 = "model : support built-in
MTP for NemoChonk (#35052)" - while :188/:198/:388 place #35025 in the GDP rollback design. Neither is a
quant-type PR. Together with leg 1, no in-worktree MIT source from PLAN:7-8's allowed list (llama.cpp
3ea58b12 + #35025/#35052, basalt, Strata #10138, PolyStrata #872) can supply the IQ2_M grid.

Why not fixed: the format facts - the block layout, size, scale format and grid of whatever IQ2_M actually
is - do not exist anywhere in the worktree or its git history (the five legs above plus the two new ones).
The two resources that could carry them are both outside this run's reach: a header read of whichever
published file actually carries IQ2_M (the ggml-org file, 37.04 GB per ref/PLAN-nemochonk.md:145 - the plan
places the model's files under /opt/llm/models/..., a path this run never leaves), or a source defining the
type that is not in the tree (leg 1 closes the in-tree half of that option). The review is explicit that
"guessing the block layout would violate the parity mandate" (REVIEW-RESULT.md:64-65), and the plan's own
text compounds the problem: ref/PLAN-nemochonk.md:115 calls IQ2_M one of the files' "standard GGUF tensor
types", yet no such type exists in this tree's ggml or the pinned llama.cpp's full history - either the type
comes from a source neither review nor this run can reach, or the plan's assertion is wrong. Settling which
is the manager's call, not the coder's.

One observation the evidence now supports, for whoever does the header read: a file quantized with this
toolchain's IQ2_M ftype stores its experts as GGML_TYPE_IQ2_S (src/llama-quant.cpp:879 - the recipe's own
answer for the general tensor path), an existing type this tree's ggml defines (block_q2_S, in
ggml-common.h) and the library's add-path would take with the same one-grid + one-decode + one-case shape
scoped at REPORT:106-108. That is NOT a basis to code today: asserting the published file's tensor types
without reading its header is exactly the unverified guess the parity mandate forbids, and the plan's
"standard tensor type" claim may mean the file carries a true IQ2_M type from a newer source. The header
read settles it either way - if the experts are IQ2_S (or any in-tree type), the fix needs no format facts
beyond the read; if they are a true IQ2_M, its grid must come from outside.

The hook stays open and refuses loudly on both paths, unchanged: type_supported refuses IQ2_M (or any
unknown type) at the seat (moe_types.hpp:27-29), moe_forward throws "nemochonk moe: unsupported weight
type" on the CPU path (the N2 guards, moe.hpp:391-394), moe_gpu_run's up_ok/down_ok refuse it on the device
(moe_gpu.cu:424-428), and the N3 guard rejects the degenerate k == ne geometry a malformed/corrupt GGUF
could present at the loader's backstop. The moe_types.hpp:4 comment ("IQ2_M is deferred - no storage type
or grid for it exists in this tree") remains accurate - this run's legs make it more so.

Hand-back to the manager, narrowed to what the evidence leaves (REVIEW-RESULT.md:192-195's bucket 3):
(i) a header read of whichever published file actually carries IQ2_M - the box action; the file's expert
tensor type is then either an in-tree type (code the variant along the scoped add-path, no further facts
needed) or a true IQ2_M whose grid must come from a source outside the worktree; or (ii) a Ken amendment
dropping IQ2_M from N0.7 and PLAN:10's list. Until one lands, the verdict stays FIX-FIRST.

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED at 803e99274, verified by the review; no action this run

The review confirms the fix and re-verifies it (REVIEW-RESULT.md:66-70): the comment (moe.hpp:95-100) names
llama.cpp's x86 path as the goldens' rule (id = 127/amax, ties to even, f16 scale - arch/x86/quants.c:331-346,
which q8_0_quant matches exactly) and states the ARM NEON divergence (id = 1.0f/(amax/127), a 1-ulp tie-flip
risk on ARM hosts, arch/arm/quants.c:63-64). Comment-only; no change this run.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED at 743ab25d2, verified by the review; no action this run

The review confirms the fix (REVIEW-RESULT.md:72-78): moe_forward carries moe_gpu_run's geometry guards as
throws (moe.hpp:387-396 vs moe_gpu.cu:416-428) - degenerate geometry, contractions % 32, type_supported over
the weight types, IQ3_S % 256 - minus the two the CPU core does not share (k <= 16 is the kernel's picks[16]
limit; F32/BF16 experts are the CPU core's own), with the comment saying so. No change this run.

## N3 (nit) - the guards let k == ne through and the margin seam overran: FIXED at fe4303858, verified by the review first-hand; no action this run

The review re-verified the fix under ASan/UBSan at this HEAD (REVIEW-RESULT.md:81-96): the guard now rejects
`k >= ne` (moe.hpp:387) with the comment explaining the device asymmetry (the margin seam reads an unselected
k+1-th expert, so k < ne is required; the device computes no margin and deliberately keeps `k > ne`,
moe_gpu.cu:416), the review's own k == ne repro now terminates on the guard's throw with zero sanitizer
reports, and with k >= ne rejected both the partial_sort range and the srt[k] read are in bounds for every
admitted geometry. No supported geometry is affected (nano top-10 of 512, tiny top-4 of 16). No change this run.

## INFO items I1-I5 - no action owed

- I1 (the device router skips the margin seam, zero-filled on download): fine for N0; documented; the N3
  comment records why the CPU is stricter.
- I2 (the group kernel's work-list atomicAdd order is nondeterministic): harmless by construction (distinct
  (t,j) slots, j-order sum).
- I3 (the full ctest 110 not re-run by the review): only the plan-named modules per instruction; this run
  followed the same rule (below). The range is additive; nothing outside the family links nemochonk_moe.
- I4 (HIP -fsyntax-only gfx1201 impossible on this machine): stands - no ROCm/hipcc/clang; the real hipcc is
  owed to a ROCm host. No source changed this run, so the nvcc sm_75 0/0 record and the 658,432 B object are
  untouched.
- I5 (IQ3_S has no golden on this machine): the decode was hand-verified against both authorities in the
  first review; the card-validation obligation stands (REPORT:124-127).

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

No code changed this run - `git diff --stat e2e0424d8..HEAD` is REVIEW-RESULT.md only (the review's own
commit) - so the binaries in scratch/build-n0-7 (built by the review's incremental rebuild after the last
code change, fe4303858) are current; the runs below confirm the tree is green at this HEAD:

- nemochonk_moe_parity_test: 11476 checks, 0 failed - the review's and the report's exact figure
  (scratch/n0-7-fixrun3/parity.log, rc=0).
- nemochonk_moe_fake_test: 73 checks, 0 failed - the review's and the report's exact figure
  (scratch/n0-7-fixrun3/fake.log, rc=0).
- Fixture setup: `python3 tools/nemochonk/goldens.py check --out scratch/build-n0-7/nemochonk-fixtures`
  rc=0, sha256-pinned (scratch/n0-7-fixrun3/fixtures.log).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132: real-weight parity of the CPU core vs the
   nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie rule, unexplained flips 0)
   on the ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity
   of moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community
   file carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - I4).
3. F1's manager action, narrowed by this run: the IQ2_M format facts - a header read of whichever published
   file actually carries IQ2_M (the box action), or a Ken amendment dropping IQ2_M from N0.7. The
   in-worktree source options are now closed off (leg 1: the pinned checkout's full history has no commit
   defining GGML_TYPE_IQ2_M; leg 2: #35025/#35052 are the GDP-replay / MTP PRs). If the header read shows
   the experts are an in-tree type (IQ2_S is the recipe's own answer, llama-quant.cpp:879), the coder
   implements that variant along the scoped add-path with no further facts needed.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden and
model paths are the plan's, the review's and the prior reports' own citations, never touched; the pinned
llama.cpp reads and its history searches went through the existing FetchContent checkout under
scratch/build-n0-7/_deps, inside the worktree). No GPU test, engine or nvidia-smi run; no cd / cd .., no git
stash, no pkill -f / pgrep -f, no sub-agents, no questions asked - every step decided and carried through.
Scratch: all logs under scratch/n0-7-fixrun3/. Commits: named-path adds only - this report (the prior
FIX-REPORT's content is preserved in git at e2e0424d8, the house pattern); plain message, no Co-Authored-By /
Claude-Session / Assisted-by lines, no push. tools/review_lint.py lints the review file (REVIEW-RESULT.md,
OK at the review), not this report - per the n0-1 and prior fix-run precedent it does not apply here.