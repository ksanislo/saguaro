# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, ninth run)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST; the eighth review of git diff 16db01c3af..HEAD, committed as
ff62cbbd5 at cc09ee04e) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md. **This run's shape changed mid-flight:**
the manager's amendment 64dab8bca ("no IQ2_M is published; F1 becomes the ggml-org Q2_K expert variant (header
attached)") landed on the branch during the run, between the review and this run's first report commit. The
first report commit of this run (1b51bf35c) dispositioned the review as written - F1 not fixable in-worktree,
hand-back to the manager - which was accurate against the review's text but is superseded: the manager supplied
exactly what the review's hand-back asked for (the header read, attached as ref-q2k-header.txt, and the row
amendment, in PLAN-nc-n0-7.md's MANAGER AMENDMENT). This run then implemented the amendment's ask - the Q2_K
expert variant - at d57060b5b, and this report replaces 1b51bf35c per the house pattern (its content is
preserved in git there).

Findings: one FIX-FIRST driver (F1 - now RESOLVED by the amendment + d57060b5b), three nits (N1, N2, N3 - all
FIXED and re-verified by the review at 803e99274 / 743ab25d2 / fe4303858, no action), five INFO items (I1-I5,
no action).

## F1 (FIX-FIRST driver) - RESOLVED: the manager amendment redefined the variant, and this run implemented it

What the amendment (64dab8bca, PLAN-nc-n0-7.md's MANAGER AMENDMENT, read this run) says: there is NO published
IQ2_M file - ggml-org's NemoChonk-Nano GGUF repo now holds MXFP4 (53.38 GB), Q2_K (44.22 GB), mmproj Q8_0 and
an MTP MXFP4; the plan's "IQ2_M 37.04 GB" row is gone. F1's "IQ2_M variant" becomes the Q2_K expert variant
(ggml-org's small file) - "implement it in this job (the Q2_K block layout is ggml's standard one; reuse our
QFN Q2_K dequant/dot where it exists)". The attached header read (ref-q2k-header.txt, a 32 MiB range read)
carries the format facts: experts 28 tensors MXFP4 + 28 tensors Q2_K (mixed per layer), attn/mixer Q8_0 (272)
+ BF16 (48) + F32 norms (280), other Q8_0 (122) / BF16 (32) / F32 (238), 1048 tensors in shard 1048. unsloth's
UD-IQ2_XXS / UD-IQ3_XXS are named as a follow-up job, not this one. This is the amendment path the review's
hand-back described (REVIEW-RESULT.md:253-259: "a header read of whichever published file actually carries
IQ2_M ... or a Ken amendment") - the manager did both at once, and the review's scoped add-path
(REPORT-nc-n0-7.md:106-108: "one grid + one decode + one case each in row_bytes / wdot32, CPU and device") is
what d57060b5b built.

What was implemented (d57060b5b, 5 files +338/-88, all n0-7 family files):

- moe_types.hpp: kTypeQ2_K = 10 (the pinned ggml.h's GGML_TYPE_Q2_K, re-verified: ggml/include/ggml.h:400),
  kQK_Q2_K = 256 / kBytesPerBlockQ2_K = 84, type_supported and row_bytes take Q2_K; the header comment's IQ2_M
  deferral note is replaced by the amendment's facts.
- moe.hpp (CPU core): quantized() takes Q2_K (so round_act rounds its activations the golden's Q8_0 way - and
  ref.py already treats it so: tools/nemochonk/ref.py:64's `startswith(("Q", "IQ"))`, re-read); decode_row
  gains the Q2_K case (ggml's dequantize_row_q2_K: value = dl*code - ml per 16-value sub-block, dl =
  d*(sc&0xF), ml = dmin*(sc>>4), sc = scales[v>>4], the 2-bit code at qs[32*(v>>7) + 16*((v>>4)&1) + (v&15)]
  under shift 2*((v>>5)&3), the 84-byte block scales[16] / qs[64] / d (f16) at 80 / dmin (f16) at 82); the new
  wblock32 returns one 32-value block's f32 contribution - for Q2_K its dot decomposes, per 16-value
  sub-block, into two exact int quantities (the code dot sum(a*code) and the activation sum sum(a)) scaled as
  dl*sum(a*code) - ml*sum(a), the library's existing exact-int policy extended to the min offset; dense_mm /
  expert_up / expert_down route through wblock32 with the op order for the existing types unchanged (the
  11476-check goldens run passes bit-identically - the refactor is behaviour-preserving); moe_forward's
  contraction guard takes Q2_K (a Q2_K row needs its contraction a multiple of 256 - the same truncation
  hazard IQ3_S has; the message now names both).
- moe_gpu.cu / .cuh (device): wblock32_d mirrors wblock32 op for op (the Q2_K branch identical; the other
  types take wdot32's dot x scale in the same order), expert_kernel and dense_kernel's Q8_0 path route through
  it, row_bytes_d takes Q2_K, the experts' dispatch becomes a 4x4 (launch_expert_down) admitting Q2_K up x
  Q2_K down, and moe_gpu_run's up_ok / down_ok plus the % 256 guard take Q2_K with the same message. The
  device code adds no arch-gated instruction (scalar int dots + the f16_d already in use), so the one-source
  CUDA/HIP property stands; HIP -fsyntax-only remains owed to a ROCm host (no hipcc/clang here - re-run, I4).
- Provenance (D-043): the decode is ggml's standard Q2_K row from the tree's MIT ggml-common.h (block_q2_K,
  byte-identical to the pinned copy) - nothing outside the allowed sources. The amendment's "reuse our QFN
  Q2_K dequant/dot where it exists" was checked: QFN carries no Q2_K expert or dense kernel (its own comment at
  engines/qfn/src/kernels/cuda/iq_kernels.cu:896-899: "Q2_K 10 and Q3_K 11 are in no format list - this tree
  has no expert or dense GEMV kernel for them ... adding them is new kernel work"); the in-tree Q2_K decode
  that does exist is DS4's (src/ds4/ds4_iq.cu:652-659's deq8 branch), and it served as the cross-check
  authority below rather than a link dependency - the library's provenance stays ggml-common.h + its own
  mirrors, the same pattern as the IQ3_S decode.

How the decode was verified (all worktree-contained, logged):

- The index formula was validated in Python (scratch/q2k_formula_check.py, log scratch/q2k-formula.log)
  against a loop-for-loop transcription of the pinned llama.cpp's dequantize_row_q2_K
  (scratch/build-n0-7/_deps/maya_llamacpp-src/ggml/src/ggml-quants.c:961-990, the MIT source the goldens'
  toolchain runs): bit-exact on 2048 random values across 8 blocks. The same script verified the 32-block
  exact-int decomposition against the f64 factored dot of the decoded values (rel < 1e-5 on 32 blocks).
- Three-way agreement on the layout: the pinned C's loop structure, the formula above, and DS4's ds4_iq.cu
  decode were reconciled algebraically (DS4's ib/kb/p indexing is the same mapping: its scale byte 8n + 2jj +
  (p>>1) == scales[2*(b&7)+h], its qs offset 16 + 32n + 8p == the formula's, its shift 2jj == the formula's)
  - re-derived and re-checked this run against the sources.
- Known-answer vectors (scratch/q2k-known-answer.txt, generated from the verified formula with exact rational
  arithmetic - every value exact in f32 at d = 0.25 / dmin = 0.125) are embedded in the parity test and checked
  as equalities through decode_row (16 positions spanning every quadrant/shift combination) and wblock32
  (b = 0, 1, 8 - the last across a 256-block boundary).

The hook the review recorded stays open for what is still unsupported and now names Q2_K: type_supported
admits Q2_K (moe_types.hpp), moe_forward's guards throw on a Q2_K contraction that is not a multiple of 256
(moe.hpp, tested), and moe_gpu_run mirrors both (moe_gpu.cu). IQ2_XXS / IQ3_XXS (the amendment's follow-up
job) are still refused loudly by type_supported, as IQ2_M would have been.

Note on REPORT-nc-n0-7.md: its IQ2_M deferral section (:92-109) is historical - superseded by the amendment
and d57060b5b. The report itself is not edited (the house pattern keeps fix-run history in this file; the
review reads both). No fixture or tooling change was needed: the tiny fixtures stay MXFP4 (the ggml-org MXFP4
file's own layout), tools/nemochonk/gguf.py already listed Q2_K (id 10, block (256, 84)) for the n0-2 loader,
and ref.py's round_act already treats Q2_K as quantized.

## N1 (nit) - FIXED at 803e99274, re-verified by the review; no action this run

The q8_0_quant comment (moe.hpp:95-100 pre-amendment, unchanged by d57060b5b) names llama.cpp's x86 path as
the goldens' rule and states the ARM NEON divergence. Code unchanged since; nothing further owed.

## N2 (nit) - FIXED at 743ab25d2, re-verified by the review; no action this run

moe_forward carries moe_gpu_run's geometry guards as throws (moe.hpp vs moe_gpu.cu, both re-read this run -
d57060b5b extended both sides' % 256 guard in lockstep, so the mirroring N2 established still holds, now over
IQ3_S and Q2_K alike). Nothing further owed.

## N3 (nit) - FIXED at fe4303858, re-verified by the review; no action this run

The k >= ne rejection (moe.hpp's geometry guard, re-read this run) and the documented device asymmetry stand
unchanged; d57060b5b did not touch the guard's geometry clauses. Nothing further owed.

## INFO items I1-I5 - no action owed

- I1 (the device router skips the margin seam): documented, fine for N0.
- I2 (the group kernel's work-list atomicAdd order): harmless by construction.
- I3 (the full ctest 110 not re-run): only the plan-named modules per instruction; this run followed the same
  rule (below). The coder's ctest-final.log ("100% tests passed, 0 tests failed out of 110") stands for the
  pre-amendment tree; the n0-7 family's two ctest modules were re-run green at this HEAD, and the change is
  confined to the family (nothing outside models/nemochonk and its tests was touched - git status/diff re-run).
- I4 (HIP -fsyntax-only gfx1201 impossible on this machine): stands - no hipcc/clang (re-run this run); the
  real hipcc is owed to a ROCm host, now also covering the Q2_K device code (which adds no arch-gated
  instruction, so the exposure is the same as the existing kernels').
- I5 (IQ3_S has no golden): unchanged; the card-validation obligation stands (REPORT:124-127).

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

- Incremental build of both test targets after the change: rc=0, 0 warnings (scratch/n0-7-fixrun9/build.log).
- Fixture setup: `/opt/llm/saguaro/.venv/bin/python tools/nemochonk/goldens.py check --out
  scratch/build-n0-7/nemochonk-fixtures` rc=0, sha256-pinned, silent on success
  (scratch/n0-7-fixrun9/fixtures.log) - the fixtures are unchanged by this run (the tiny GGUFs stay MXFP4),
  so the manifest still verifies.
- nemochonk_moe_parity_test: **11504 checks, 0 failed** (scratch/n0-7-fixrun9/parity.log, rc=0) - the prior
  11476 (both layouts, trunk blocks 2/3/5 + MTP block 7, every seam vs ref.* and llama.*, picks exact) pass
  bit-identically after the wblock32 refactor, plus 28 new Q2_K checks (row_bytes vs sizeof(block_q2_K),
  type_supported, the 16 known-answer decode positions, 3 known-answer wblock32 contributions, dense_mm /
  expert_up / expert_down vs a naive f64 view of the decoded weights at rel <= 1e-4, the two % 256 guard
  throws, and a whole synthetic layer with Q2_K experts running finite with picks in range).
- nemochonk_moe_fake_test: 73 checks, 0 failed (scratch/n0-7-fixrun9/fake.log, rc=0) - unchanged (its plan and
  copies are type-generic).
- nvcc 13.1.115 `-arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml -I include -c
  models/nemochonk/moe/moe_gpu.cu`: rc=0, 0 warnings, 0 errors, object 939,992 B (scratch/n0-7-fixrun9/,
  moe_gpu_sm75.o) - the plan's binding "CUDA sources must compile (nvcc sm_75)" arm, re-run at this HEAD
  (a build only; nothing run on a card). The object grew from 658,432 B: the 4x4 expert dispatch adds
  instantiations, as expected.
- The Q2_K formula check (scratch/q2k_formula_check.py) is a CPU-only Python validation, not a ctest module;
  its log is scratch/q2k-formula.log.

The two modules above are the plan's named test surface (PLAN:12, PLAN:15). The full ctest suite was not run,
per the standing instruction to run only the plan-named modules (I3).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132, now including the amendment's file: real-weight
   parity of the CPU core vs the nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie
   rule, unexplained flips 0) on the ggml-org MXFP4 (53.38 GB) + Q8_0 dense file and unsloth UD-Q8_K_XL for
   BF16 dense, and - new with d57060b5b - the Q2_K expert variant on the ggml-org Q2_K file (44.22 GB; the
   header's shape: experts MXFP4 + Q2_K mixed per layer, dense Q8_0 / BF16 / F32), device-vs-CPU bit parity of
   moe_gpu_run's seams (now over the 4x4 expert dispatch), the 16.0 clamp that is not a GGUF key, IQ3_S decode
   validation if a community file carries it, the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - I4; the Q2_K device code adds no arch-gated instruction).
3. The amendment's follow-up job, not this one: the unsloth UD-IQ2_XXS (26.76 GB) / UD-IQ3_XXS (41.4 GB)
   variants - new type seats along the same scoped add-path (one grid + one decode + one case each in
   row_bytes / wblock32, CPU and device). If the manager wants unsloth UD-Q2_K_XL (38.33 GB) in this job's
   scope, its header read is not attached to the amendment; the library's Q2_K-expert + Q8_0/BF16/F32-dense
   support covers it iff its experts are Q2_K and its dense types are in-tree - the manager's call.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item) - unchanged.

## Plan conformance after this run

PLAN:10's list ("ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants") reads, with the amendment: MXFP4
experts + Q8_0 dense (ggml-org, done), Q2_K experts (ggml-org's small file - done, d57060b5b), BF16 dense
(unsloth UD-Q8_K_XL - done), community Q8-dense quants (the library's Q8_0/BF16/F32/F16 dense support - done);
IQ2_M is dropped as unpublished (the amendment). The review's conformance row 3 ("support the published GGUFs
as offered, no requantizing") is now done for every published file the amendment names for this job; no
requantizing anywhere (the library decodes the files' own bytes). Rows 1-13 otherwise stand as the review
recorded them (12 of 13, row 3 the driver) - row 3 is this run's fix.

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden and
model paths are the plan's, the review's and the reports' own citations, never touched; the pinned llama.cpp
reads went through the existing FetchContent checkout under scratch/build-n0-7/_deps, inside the worktree).
No GPU test, engine or nvidia-smi run; the nvcc arm is a build only. No cd / cd .., no git stash, no pkill -f
/ pgrep -f, no sub-agents, no questions asked - every step decided and carried through. Scratch: logs under
scratch/n0-7-fixrun9/, the formula check at scratch/q2k_formula_check.py + scratch/q2k-formula.log, the
known-answer generation at scratch/q2k-known-answer.txt. Commits: d57060b5b (the fix - named paths: the four
library files and the parity test) and this report (named-path replace of 1b51bf35c, the house pattern); plain
messages, no Co-Authored-By / Claude-Session / Assisted-by lines, no push. tools/review_lint.py lints the
review file (REVIEW-RESULT.md, OK at the review), not this report - per the n0-1 and prior fix-run precedent
it does not apply here.