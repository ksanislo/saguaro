# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, ninth re-review)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST; the eighth review of git diff 16db01c3af..HEAD, committed as
ff62cbbd5 at cc09ee04e) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md. Findings: one FIX-FIRST driver (F1,
the IQ2_M expert variant), three nits (N1, N2, N3 - all FIXED and re-verified by the review at 803e99274 /
743ab25d2 / fe4303858), five INFO items (I1-I5, no action). This run changed no code - there is no code fix
to make: the review's own verdict text states the sole blocker is "a manager action outside the coder's reach"
(REVIEW-RESULT.md:41-44) and "No coder code change is possible in-worktree today; the fix is a manager action"
(REVIEW-RESULT.md:107-108), and the plan-conformance table agrees the fix "needs no coder code today (a header
read of the published file, or a plan amendment)" (REVIEW-RESULT.md:233-236). This run re-verifies every
evidence leg first-hand at this HEAD (all worktree-contained), re-runs both plan-named test modules green with
the review's exact figures (parity 11476/0, fake 73/0, one at a time, CPU-only), and hands F1 back to the
manager exactly as the review scopes it (REVIEW-RESULT.md:253-259, bucket 3). No GPU was touched: no CUDA/HIP
test binary, no engine, no nvidia-smi; no source changed at all, so the nvcc sm_75 0/0 record stands (the
review verified it, REVIEW-RESULT.md:172-175; the delta since the last code change fe4303858 is documentation
only - `git diff --name-only fe4303858..HEAD` re-run: FIX-REPORT.md and REVIEW-RESULT.md only; the 658,432 B
object re-checked at scratch/n0-7/moe_gpu_sm75_w.o).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; not fixable in-worktree; manager action

What the review found (REVIEW-RESULT.md:48-108): PLAN-nc-n0-7.md:10 binds "support the published GGUFs
(ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M
variants" (ref/PLAN-nemochonk.md:318, re-read this run), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the supported
set ("setup primary = ggml-org MXFP4, IQ2_M" :21, "never refused" :29, "32 GB = IQ2_M only, supported with a
warning" :33 - all re-read this run), and the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never
drops IQ2_M - yet the coder deferred it (REPORT:92-109), which the brief's binding clause makes FIX-FIRST
whatever the reason. Every leg of the deferral's evidence was re-verified first-hand again this run:

- No IQ2_M storage type or grid in the tree (re-run): `grep -ci "iq2m"` = 0 in third_party/ggml/ggml-common.h
  and 0 in include/maya/artifact/gguf_reader.hpp; and ggml-common.h is byte-identical to the pinned copy
  (`diff -q` rc=0, re-run), so the tables the library reads are the goldens'.
- The pinned checkout's full history defines no GGML_TYPE_IQ2_M in any commit (re-run):
  scratch/build-n0-7/_deps/maya_llamacpp-src is at 3cf03257f219afbe7334045ff7c6a06ac68c627d - the pin
  CMakeLists.txt names - the tree is clean (`git status --short` = 0 lines, re-run), and
  `git log --all -S "GGML_TYPE_IQ2_M"` returns ZERO commits (re-run). So the "pinned llama.cpp source defining
  the type + grid" option cannot be satisfied from anything in the worktree.
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe (re-read this run):
  include/llama.h:147 "= 29, // except 1d tensors"; src/llama-quant.cpp:879
  `case LLAMA_FTYPE_MOSTLY_IQ2_M:   return GGML_TYPE_IQ2_S;`. A ftype recipe, not a storage type. The
  hypothesis that a file quantized with this toolchain's IQ2_M ftype stores experts as IQ2_S stands for the
  header read only - the review endorses refusing to code against it today ("this review agrees with that
  call: a wrong guess would embed a silent mis-decode of real weights, worse than the loud refusal",
  REVIEW-RESULT.md:72-73), and this run agrees: asserting the published file's tensor types without reading
  its header is the unverified guess the parity mandate forbids.
- PRs #35025 / #35052 cannot define the type (accepted as recorded from the prior reviews): ref's
  :61 re-read this run records #35052 = MTP at merge 3ea58b12 and #35025 = the open GDP recurrent replay PR;
  neither is a quant-type PR.
- bad7d784f (the strata-llama vendor) is NOT an ancestor of HEAD (`git merge-base --is-ancestor` rc=1, re-run).
- `git log --all -S "GGML_TYPE_IQ2_M"` over this repo's full history (re-run this run) returns the eleven
  document commits the review lists (REVIEW-RESULT.md:79-81) and no code commit on any branch - the eighth
  review's own commit ff62cbbd5 does not appear because the pickaxe net change is zero for its
  report-replacing commit, exactly as the review predicted (:77-80). All eleven are prose; the self-reference
  class noted since the third review, immaterial.
- No published NemoChonk GGUF file exists in the worktree: `find models data -name "*.gguf"` re-run this run
  returns only the unrelated data/glm5-synth.gguf. The plan's files live under /opt/llm/models/... - outside
  this worktree, which this run never leaves, per the brief.
- The tree-wide catalog (REVIEW-RESULT.md:86-96, accepted as recorded and completed by the prior fix-run):
  the family's deferral comments (moe.hpp:12-13, moe_types.hpp:4), glmd_batch.hpp:95's sizing comment (a size
  figure, not a layout), the Qwen4 family's download-manifest names (a different model), the prose documents,
  and the two untracked refs - prose only (sizes, "IQ2_M-class experts" descriptors, the job row, the
  decisions), no block layout, size, scale format or grid anywhere.

Why not fixed: the format facts - the type id, block layout, size, scale format and grid of whatever IQ2_M
actually is - do not exist anywhere in the worktree, in any commit of this repo, in any commit of the pinned
checkout, or in the refs (the legs above, all re-verified first-hand). The two resources that could carry them
are both outside this run's reach: a header read of whichever published file actually carries IQ2_M (the box
action; the file is not in the worktree, and /opt/llm is off-limits to this run per the brief), or a source
defining the type that is not in the tree (the pinned checkout's full history provably has none). The only
in-worktree shortcut - coding the variant against the IQ2_M-ftype recipe's own answer (GGML_TYPE_IQ2_S,
src/llama-quant.cpp:879) - is exactly the unverified guess the parity mandate forbids, and the review endorses
refusing it. Settling the plan's own tension (ref/PLAN-nemochonk.md:115, re-read: "standard GGUF tensor types
(MXFP4, BF16, IQ3_S, IQ2_M, Q8_0)"; no such type exists in this tree's ggml or the pin's full history) is the
manager's call, not the coder's (REVIEW-RESULT.md:104-108).

The hook stays open and refuses loudly on both paths, unchanged and re-checked this run: type_supported
rejects IQ2_M (moe_types.hpp:27-29, re-read), moe_forward's guards throw "nemochonk moe: unsupported weight
type" on IQ2_M and "nemochonk moe: empty or invalid geometry" on the degenerate k >= ne geometry
(moe.hpp:387-396, re-read), and moe_gpu_run's up_ok/down_ok admit only MXFP4 / IQ3_S / Q8_0 experts on the
device (moe_gpu.cu:423-426, re-read). The add-path is scoped at REPORT:106-108 and needs no further facts once
the header read names an in-tree expert type.

Hand-back to the manager, exactly as the review scopes it (REVIEW-RESULT.md:253-259, bucket 3): (i) a header
read of whichever published file actually carries IQ2_M - the ggml-org file, 37.04 GB per ref/PLAN-nemochonk.md
:145 (re-read this run: "IQ2_M-class experts, Q8_0-class dense | ggml-org IQ2_M (37.04 GB); community Maya-S
(38.6 GB, KL 0.0444 per its notes)") - is the named candidate; if its experts are an in-tree type such as IQ2_S,
the coder implements that variant along the scoped add-path with no further facts needed (the recipe's IQ2_S
answer stands as a hypothesis for the read only, not a basis to code); or (ii) a Ken amendment dropping IQ2_M
from N0.7 and PLAN:10's list. Until one lands, the verdict stays FIX-FIRST (REVIEW-RESULT.md:35-38). This is
the eighth consecutive review whose sole blocker is F1; the review records that plainly "so the manager can
disposition it (header read or amendment) without another coder round-trip" (REVIEW-RESULT.md:41-44), and this
run adds no work the review did not already establish.

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED at 803e99274, re-verified by the review; no action this run

The review confirms the fix and re-verifies it (REVIEW-RESULT.md:110-116): the comment (moe.hpp:95-100) names
llama.cpp's x86 path as the goldens' rule (id = 127/amax, ties to even, f16 scale - arch/x86/quants.c:331-346,
which q8_0_quant matches exactly) and states the ARM NEON divergence (id = 1.0f/(amax/127), a 1-ulp tie-flip
risk on ARM hosts). Comment-only; code unchanged since (the delta since fe4303858 is documentation only,
re-verified); no change this run.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED at 743ab25d2, re-verified by the review; no action this run

The review confirms the fix (REVIEW-RESULT.md:118-125): moe_forward carries moe_gpu_run's geometry guards as
throws (moe.hpp:387-396 vs moe_gpu.cu:416-428, both re-read this run) - degenerate geometry, contractions
% 32, type_supported over the weight types, IQ3_S % 256 - minus the two the CPU core does not share (k <= 16
is the kernel's picks[16] limit; F32/BF16 experts are the CPU core's own), with the comment saying so
(moe.hpp:383-386). No change this run.

## N3 (nit) - the guards let k == ne through and the margin seam overran: FIXED at fe4303858, re-verified by the review; no action this run

The review re-verified the fix (REVIEW-RESULT.md:127-135; the guard is unchanged since - the delta since
fe4303858 is documentation only, re-verified this run): the guard rejects `k >= ne` (moe.hpp:387, re-read)
with the comment explaining the asymmetry (moe.hpp:383-386: the margin seam reads an unselected k+1-th expert,
so k < ne is required; the device computes no margin - zero-filled on download, moe_buffers.cpp:141, re-read,
INFO I1 - and deliberately keeps `k > ne`, moe_gpu.cu:416). With k >= ne rejected, k+1 <= ne keeps both the
partial_sort range (moe.hpp:419) and the srt[k] read (moe.hpp:420) in bounds for every admitted geometry. No
supported geometry is affected (nano top-10 of 512, tiny top-4 of 16). The device-side asymmetry remains
accepted: documented, justified, and the plan defines no stand-in margin semantics to mirror. No change this run.

## INFO items I1-I5 - no action owed

- I1 (the device router skips the margin seam, zero-filled on download, moe_buffers.cpp:141): fine for N0;
  documented; the N3 guard comment records why the CPU is stricter.
- I2 (the group kernel's work-list atomicAdd order is nondeterministic): harmless by construction (distinct
  (t,j) slots, j-order sum).
- I3 (the full ctest 110 not re-run by the review): only the plan-named modules per instruction; this run
  followed the same rule (below). The coder's ctest-final.log ("100% tests passed, 0 tests failed out of 110",
  scratch/n0-7/ctest-final.log, cited by the review at REVIEW-RESULT.md:142-146) stands; the range is
  additive; nothing outside the family links nemochonk_moe.
- I4 (HIP -fsyntax-only gfx1201 impossible on this machine): stands - no ROCm/hipcc/clang; the real hipcc is
  owed to a ROCm host. No source changed this run, so the nvcc sm_75 0/0 record and the 658,432 B object
  (scratch/n0-7/moe_gpu_sm75_w.o, stat re-run this run) are untouched.
- I5 (IQ3_S has no golden on this machine): the decode was hand-verified against both authorities in the
  first review; the card-validation obligation stands (REPORT:124-127).

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

No code changed this run - the delta since the review ff62cbbd5 is this report only - so the binaries in
scratch/build-n0-7 are current with this HEAD's code (the last code change is fe4303858, and the delta since
it is documentation only, re-verified this run); the runs below re-confirm the tree is green at this HEAD:

- Incremental build of both test targets: "ninja: no work to do", rc=0, 0 warnings
  (scratch/n0-7-fixrun9/build.log).
- Fixture setup: `/opt/llm/saguaro/.venv/bin/python tools/nemochonk/goldens.py check --out
  scratch/build-n0-7/nemochonk-fixtures` rc=0, sha256-pinned, silent on success
  (scratch/n0-7-fixrun9/fixtures.log).
- nemochonk_moe_parity_test: 11476 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun9/parity.log, rc=0; both layouts, trunk blocks 2/3/5 + MTP block 7, picks exact vs
  llama - the log's tail line re-read this run).
- nemochonk_moe_fake_test: 73 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun9/fake.log, rc=0).

The two modules above are the plan's named test surface (PLAN:12 - "libraries with CPU parity tests and the
fake backend"; PLAN:15 - "tests in ctest"): nemochonk_moe_parity_test and nemochonk_moe_fake_test, the two
the review itself re-ran at this HEAD (REVIEW-RESULT.md:165-171). The full ctest suite was not run, per the
standing instruction to run only the plan-named modules (I3).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132: real-weight parity of the CPU core vs the
   nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie rule, unexplained flips 0)
   on the ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity
   of moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community
   file carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - I4).
3. F1's manager action, as the review scopes it (REVIEW-RESULT.md:253-259): the IQ2_M format facts - a
   header read of whichever published file actually carries IQ2_M (the box action; the ggml-org file,
   37.04 GB per ref/PLAN-nemochonk.md:145 is the named candidate), or a Ken amendment dropping IQ2_M from
   N0.7 and PLAN:10's list. The in-worktree source options are closed (the legs above: the pinned checkout's
   full history defines no GGML_TYPE_IQ2_M in any commit; #35025/#35052 are the GDP-replay / MTP PRs; the
   refs carry prose only). If the header read shows the experts are an in-tree type (IQ2_S is the recipe's
   own answer, llama-quant.cpp:879 - a hypothesis for the read only), the coder implements that variant along
   the scoped add-path with no further facts needed.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden
and model paths are the plan's, the review's and the reports' own citations, never touched; the pinned
llama.cpp reads and the history searches went through the existing FetchContent checkout under
scratch/build-n0-7/_deps, inside the worktree). No GPU test, engine or nvidia-smi run; no cd / cd .., no git
stash, no pkill -f / pgrep -f, no sub-agents, no questions asked - every step decided and carried through.
Scratch: all logs under scratch/n0-7-fixrun9/. Commits: named-path add of this report only (the prior
FIX-REPORT's content is preserved in git at cc09ee04e, the house pattern); plain message, no Co-Authored-By /
Claude-Session / Assisted-by lines, no push. tools/review_lint.py lints the review file (REVIEW-RESULT.md,
OK at the review), not this report - per the n0-1 and prior fix-run precedent it does not apply here.