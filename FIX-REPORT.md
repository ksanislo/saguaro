# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, second re-review)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST, at 5e331e9fb) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md.
Findings: one FIX-FIRST driver (F1, the IQ2_M expert variant), three nits (N1, N2 - both already FIXED and
verified by the review at 803e99274 / 743ab25d2; N3, new in that review), five INFO items (I1-I5). This run
fixed N3 (fe4303858) and re-verified every leg of F1's evidence first-hand; F1 carries the review's own
disposition - the fix is a manager action, "no code change is possible in-worktree today" - and is argued below.
Both plan-named test modules re-run green at this HEAD with the review's exact figures (parity 11476/0, fake
73/0, one at a time, CPU-only). No GPU was touched: no CUDA/HIP test binary, no engine, no nvidia-smi; no
device source changed (the N3 fix is CPU-only by the review's own scoping - the device computes no margin), so
the nvcc sm_75 0/0 record stands; this machine has no nvcc/hipcc/clang (the review verified, I4).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; manager action, as the review scopes it

What the review found (REVIEW-RESULT.md:40-78): PLAN-nc-n0-7.md:10 binds "support the published GGUFs (ggml-org
MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M variants"
(ref/PLAN-nemochonk.md:318), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the supported set ("never refused"), and
the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never drops IQ2_M - yet the coder deferred it
(REPORT:92-109), which the brief's binding clause makes FIX-FIRST whatever the reason. The review re-verified
every leg of the deferral's evidence first-hand and found the deferral honest; I re-ran each leg again at this
HEAD (worktree-contained, relative paths):

- No IQ2_M storage type or grid in the tree: third_party/ggml/ggml-common.h contains zero "iq2m" hits (grep -c
  0) and is byte-identical to the pinned llama.cpp's copy (diff -q: IDENTICAL, via the review's FetchContent
  checkout under scratch/build-review-n07/_deps/maya_llamacpp-src). include/maya/artifact/gguf_reader.hpp's
  type-name list stops at case 42 (Q2_0) with no IQ2_M (re-read).
- The pinned llama.cpp has LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe - src/llama-quant.cpp:879
  `case LLAMA_FTYPE_MOSTLY_IQ2_M:   return GGML_TYPE_IQ2_S;` (re-read this run). Citation correction the review
  noted: the file is src/llama-quant.cpp, NOT "ggml/src/llama-quant.cpp" as the prior FIX-REPORT (f444f7398)
  wrote; the content was right, the directory prefix was wrong. This report cites it correctly.
- bad7d784f (the strata-llama vendor REPORT:101-103 names) is NOT an ancestor of HEAD (git merge-base
  --is-ancestor, re-run: NOT-ANCESTOR).
- `git log --all -S "GGML_TYPE_IQ2_M"` over the full history returns only documentation commits - 5e331e9fb
  (this review), f444f7398 (the prior FIX-REPORT), af32ea678 (the prior review), dcc98f38d (the REPORT) - and
  this report will add a fifth prose mention; no code commit on any branch defines the type. The prior
  FIX-REPORT's own enumeration (its :38-40) listed the first two and omitted f444f7398, as the review noted -
  immaterial to the conclusion, noted here so this report's enumeration is complete.
- No PR #35025/#35052 source in the tree (grep over third_party/, include/, src/, models/: clean, re-verified
  by the review; the tree-wide IQ2_M grep finds only the Qwen4 quant name - a different model's unsloth quant
  folder - the sizing comment at include/maya/kernels/glmd_batch.hpp:95, and this job's own deferral comments
  at moe.hpp:12 and moe_types.hpp:4).

Why not fixed: both of the review's fix options need resources outside this worktree, and guessing the format
is worse than the disclosed gap. Option (i) - implement the variant - needs the format facts: a header read of
whichever published file actually carries IQ2_M (the 37.04 GB ggml-org file per ref/PLAN-nemochonk.md:145 -
no published NemoChonk GGUF is in the worktree, and the plan places the model's files under /opt/llm/models/...,
a path this run never leaves) or a pinned llama.cpp / PR #35025 or #35052 source defining GGML_TYPE_IQ2_M plus
its grid (allowed MIT sources per PLAN:7-8, but not in the tree and not fetchable from here). Without those,
the block layout - size, grid, scale format - is unknowable in-worktree, and the review is explicit that
"guessing it would violate the parity mandate" (REVIEW-RESULT.md:64-65). Option (ii) - a Ken amendment dropping
IQ2_M from N0.7 and from PLAN:10's list - amends the plan and the decisions documents, which are Ken's and the
manager's to amend, not the coder's. The review itself scopes the disposition: "Fix options, all manager
actions" (REVIEW-RESULT.md:74) and the verdict stays FIX-FIRST "until one lands" (:77-78). Fabricating a
stand-in layout would put an unverified encoding into a library whose whole contract is bit-parity with the
goldens.

Hand-back to the manager (the review's list, REVIEW-RESULT.md:235-238): supply the IQ2_M format facts - a
header read of whichever published file actually carries IQ2_M, or a pinned llama.cpp / PR #35025 / #35052
source defining GGML_TYPE_IQ2_M + its grid - and the coder then implements the variant along the add-path
REPORT:106-108 already scoped (one grid + one decode + one case each in row_bytes / wdot32 on both paths); or
Ken amends the N0.7 row and PLAN:10. The tension flagged for whoever settles it stands: ref/PLAN-nemochonk.md:115
calls IQ2_M one of the files' "standard GGUF tensor types", but no IQ2_M storage type exists in this tree's ggml
or the pinned llama.cpp - either the type comes from those PRs or the plan's assertion is wrong.

The hook stays open and is now hardened on both ends: type_supported refuses IQ2_M (or any unknown type) at the
seat (moe_types.hpp:27-29), and moe_forward throws "nemochonk moe: unsupported weight type" on the CPU path
too (the N2 guards; proven by the guard-check's unsupported-expert-type case, which uses the id a future IQ2_M
would take). The N3 fix (below) additionally rejects the degenerate k == ne geometry a malformed/corrupt GGUF
could present at the loader's backstop.

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED at 803e99274, verified by the review; no action this run

The review confirms the fix: the comment (moe.hpp:95-100) now names llama.cpp's x86 path as the rule this core
implements (id = 127/amax, ties to even - the goldens' path) and states the ARM NEON divergence
(id = 1.0f/(amax/127), a 1-ulp difference that can flip a tie on an ARM host); both pinned quants.c paths
re-read line-for-line at the review. Comment-only; the code was untouched. No change this run.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED at 743ab25d2, verified by the review; no action this run

The review confirms the fix: moe_forward carries moe_gpu_run's four geometry guards (moe_gpu.cu:416-428) as
throws - empty/invalid geometry, contractions % 32, type_supported over all seven weight types, IQ3_S
contraction % 256 - with the two non-shared device checks (k <= 16, the F32/BF16-expert refusal) deliberately
omitted and commented (moe.hpp:383-384), and every silent-misread door each guard closes checked against the
code. 14/14 guard cases threw at the fix run. No change this run beyond the N3 extension of the same guard
block (the k == ne hole the review's N3 found in it).

## N3 (NEW nit) - the guards let k == ne through and the margin seam overruns: FIXED - fe4303858

What the review found (REVIEW-RESULT.md:115-127): moe.hpp:385 rejected only k > ne, so a Layer with
experts == top_k passed - but the margin computation assumes ne > k: the partial_sort's middle
(srt.begin() + k + 1) is then greater than last (UB per the standard) and the srt[k] read is srt[ne] on a
size-ne vector (out-of-bounds). ASan/UBSan-confirmed heap-buffer-overflow READ of size 4 in partial_sort via
moe_forward (the review's scratch/moe_k_eq_ne_check.cpp repro: F32 layer, 4 experts / top_k 4 / T 2).
Pre-existing from step 1 (2e63010e2), but the N2 commit codified the geometry contract and left this hole in
it; the N0.2 loader - the guards' reason to exist - would meet a malformed/corrupt GGUF with n_expert == top_k
exactly here. No supported geometry is affected (nano top-10 of 512, tiny top-4 of 16) and the device path is
unaffected (it computes no margin - I1).

What I changed (fe4303858, models/nemochonk/moe/moe.hpp:383-388): the geometry guard now rejects `k >= ne`
instead of `k > ne`, throwing the same "nemochonk moe: empty or invalid geometry" runtime_error, and the guard
comment now says the check is stricter here than on the device and why: the margin seam below reads an
unselected k+1-th expert, while the device computes no margin and admits k == ne. The device guard is
deliberately unchanged - the review scoped the fix to the CPU guards ("the device path is unaffected"), the
device's k == ne behaviour is harmless by construction (margin zero-filled on download, I1), and editing
moe_gpu.cu would owe a device rebuild this machine cannot run (no nvcc). If contract symmetry is ever wanted
on the device side, that is a one-line change owed to a build host, not to this run.

Why reject rather than guard the seam (the review offered both, "coder's choice"): rejecting keeps one clear
loud failure for degenerate geometry - the loader-backstop case the guards exist for - and avoids inventing a
margin value for a seam that is undefined when every expert is selected. The review's suggested stand-ins
(+inf / 0) are defined nowhere in the plan, the goldens or the decisions documents, and the device's zero-fill
is a documented "not computed" (I1), not a semantic value the CPU could mirror; picking one would be exactly
the kind of unverified guess the parity mandate forbids. The rejection also matches the family's existing
posture: k == ne appears in no supported config (nano 10/512, tiny 4/16) and in no test.

Verified first-hand (CPU only, logs scratch/n0-7-fixrun2-*):

- scratch/moe_guard_check.cpp extended to 15 cases - the 14 prior plus k == ne (4 experts / top_k 4): all 15
  throw, the new case with "nemochonk moe: empty or invalid geometry" (scratch/n0-7-fixrun2-guard.log;
  0-warning build, -Wall -Wextra; scratch/n0-7-fixrun2-guard-build.log; throwaway binary removed).
- The review's own repro (scratch/moe_k_eq_ne_check.cpp, real weights, k == ne) now terminates on the guard's
  throw - "nemochonk moe: empty or invalid geometry" - instead of the ASan-confirmed heap-buffer-overflow
  (scratch/n0-7-fixrun2-kne.log; throwaway binary removed).
- Both plan-named test modules re-run one at a time at this HEAD with the review's exact figures (below): the
  guard rejects nothing the goldens or the synthetic F32 check (4 experts, top_k 2) use.

## INFO items - no action owed

- I1 (the device router skips the margin seam, zero-filled on download): fine for N0; the N3 fix leaves the
  device untouched for exactly this reason; the card checks use the CPU core's margins.
- I2 (the experts' work-list order is nondeterministic): harmless by construction per the review; no change.
- I3 (full ctest not re-run): this run followed the same instruction - only the two plan-named modules, one at
  a time (plus their fixture setup), below. The diff is confined to models/nemochonk/moe/moe.hpp; nothing
  outside the family links nemochonk_moe.
- I4 (HIP -fsyntax-only impossible here): stands - no ROCm, no hipcc, no clang (and no nvcc) on this machine;
  the real hipcc check is owed to a ROCm host (below). The N3 fix changes no device source, so the substitute
  legs and the nvcc 13.1 sm_75 0/0 record are untouched.
- I5 (IQ3_S has no golden): unchanged - hand-verified against both authorities; the report's card-validation
  obligation stands if a community file ever carries IQ3_S.

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

- Rebuild of the test targets in scratch/build-review-n07 (Release, ninja) after the moe.hpp change: the
  parity TU rebuilt, 0 warnings 0 errors (scratch/n0-7-fixrun2-build.log); the fake target needed no rebuild
  (it does not include moe.hpp).
- Fixture setup: `python3 tools/nemochonk/goldens.py check --out scratch/build-review-n07/nemochonk-fixtures`
  rc=0, sha256-pinned (scratch/n0-7-fixrun2-fixtures.log).
- nemochonk_moe_parity_test: **11476 checks, 0 failed** - the review's and the report's exact figure; both
  layouts, trunk blocks 2/3/5 and MTP block 7, every seam vs ref.* and llama.*, picks exact
  (scratch/n0-7-fixrun2-parity.log).
- nemochonk_moe_fake_test: **73 checks, 0 failed** - the review's and the report's exact figure
  (scratch/n0-7-fixrun2-fake.log).
- scratch/moe_guard_check (not a ctest module): 15/15 malformed cases throw (above); the review's k == ne
  ASan repro now throws the guard's error (above).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132: real-weight parity of the CPU core vs the nano
   goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie rule, unexplained flips 0) on the
   ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity of
   moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community file
   carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129).
3. F1's manager action: the IQ2_M format facts (a header read of whichever published file carries IQ2_M, or a
   pinned llama.cpp / PR #35025 / #35052 source defining GGML_TYPE_IQ2_M + its grid) - or a Ken amendment
   dropping IQ2_M from N0.7. Until one lands, the review's verdict stays FIX-FIRST.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden paths
are the plan's, the review's and the prior FIX-REPORT's own citations, never touched; the pinned llama.cpp reads
went through the review's existing FetchContent checkout under scratch/build-review-n07/_deps, inside the
worktree). No cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no questions asked; every step
decided and carried through. Scratch: all logs under scratch/ (n0-7-fixrun2-*); the guard-check and k == ne
repro binaries removed after their runs. Commits: named-path adds only - fe4303858 (the N3 fix,
models/nemochonk/moe/moe.hpp) and this report; plain messages, no Co-Authored-By / Claude-Session /
Assisted-by lines, no push. tools/review_lint.py lints REVIEW-RESULT.md (OK at the review, untouched by this
run); per the n0-1 and prior fix-run precedent it does not apply to this report.