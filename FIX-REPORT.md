# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run, fifth re-review)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST; the review of git diff 16db01c3af..df43c826e, committed as
28942e041) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md. Findings: one FIX-FIRST driver (F1, the IQ2_M
expert variant), three nits (N1, N2, N3 - all FIXED and re-verified by the review at 803e99274 / 743ab25d2 /
fe4303858), five INFO items (I1-I5, no action). This run changed no code: the review's own verdict text
states "No coder code change is possible in-worktree today; the fix is a manager action"
(REVIEW-RESULT.md:91), and the plan-conformance row agrees the fix "needs no coder code today"
(REVIEW-RESULT.md:197). This run re-verifies every evidence leg first-hand at this HEAD and adds three new
legs closing the remaining worktree sources (all legs below, all worktree-contained, logs under
scratch/n0-7-fixrun5/), re-runs both plan-named test modules green with the review's exact figures (parity
11476/0, fake 73/0, one at a time, CPU-only), and hands F1 back to the manager exactly as the review scopes
it (REVIEW-RESULT.md:216-222, bucket 3; :33 - "the verdict stays FIX-FIRST until the manager supplies the
IQ2_M format facts ... or Ken amends the row"). No GPU was touched: no CUDA/HIP test binary, no engine, no
nvidia-smi; no source changed at all, so the nvcc sm_75 0/0 record stands (the review verified it, I4).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; not fixable in-worktree; manager action

What the review found (REVIEW-RESULT.md:41-91): PLAN-nc-n0-7.md:10 binds "support the published GGUFs
(ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M
variants" (ref/PLAN-nemochonk.md:318, re-read this run), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the
supported set ("setup primary = ggml-org MXFP4, IQ2_M" :21, "never refused" :29, "32 GB = IQ2_M only,
supported with a warning" :33 - all re-read this run), and the MANAGER NOTE (PLAN:19-22) re-labels the dense
quant but never drops IQ2_M - yet the coder deferred it (REPORT:92-109), which the brief's binding clause
makes FIX-FIRST whatever the reason. Every leg of the deferral's evidence was re-verified first-hand again
this run; three legs are new:

- NEW - all three FetchContent checkouts carry the pin and none defines the type, at any commit:
  scratch/build-n0-7, scratch/build-n0-7-s1 and scratch/build-review-n07 under _deps/maya_llamacpp-src are
  all at 3cf03257f219afbe7334045ff7c6a06ac68c627d - the pin CMakeLists.txt:2543-2544 names (GIT_TAG,
  GIT_SHALLOW FALSE) - and all three are clean; `git log --all -S "GGML_TYPE_IQ2_M"` in each returns ZERO
  commits, and in build-n0-7 `git log --all -G "[iI][qQ]2_[mM]" -- ggml/` returns only 6e9007ae6, the
  ggml-webgpu i-quant performance commit whose "iq2_m" is the create_iq2_m4 WGSL dequant-helper's name, not
  a storage type (the review re-checked that diff; accepted as recorded). The review had searched only the
  first checkout; the "pinned llama.cpp source defining the type + grid" option is closed at all three.
- NEW - every .gguf in the worktree is classified; none is a published NemoChonk file: a whole-worktree
  `find . -name "*.gguf"` returns exactly (a) llama.cpp's own vocab test files inside the three checkouts,
  (b) the tiny synthetic fixtures our own tools generate (scratch/build-*/nemochonk-fixtures/tiny-{f32,mx}
  .blk/.orig.gguf), (c) two inkling2-engine synthetics (scratch/tmp/ik2_gguf_ik2_synth.gguf,
  ik2_metal_engine_synth.gguf - the m1 engine-host work's test files, generator tests/ik2_*_test.cpp, commit
  c1be79e06, a different model family; src/ik2/ik2_iq_tables.h carries zero iq2m grids - grep -ci = 0), and
  (d) data/glm5-synth.gguf (unrelated, already noted in the n0-1 review). No published NemoChonk GGUF - the
  plan's files live under /opt/llm/models/..., a path this run never leaves, per the brief.
- NEW - the full tracked-file IQ2_M catalog and the last prose source checked: `git grep -in "iq2_m\|iq2m"`
  over the tree finds exactly three things - glmd_batch.hpp:95's sizing comment ("IQ2_M ~ 2.75 bits",
  0.34375 B/weight - a size figure, not a layout), this job's two deferral comments (moe.hpp:12,
  moe_types.hpp:4), and the Qwen4 family's "UD-IQ2_M" quant NAMES (tools/qwen4/models.json:136-144,
  tools/qwen4_graft.py:61-62, tools/test_setup_qwen4.py - download-manifest entries for a different model's
  published files; no format facts, and Qwen4 is out of this job's scope). The only other place in the
  repo's reachable history treating IQ2_M as a tensor type is the GLM survey commit 2c9a3e06a (not in
  HEAD's tree; read via git show) - its "IQ2_M/IQ3_M/IQ3_XS (types >= 43 absent from GGML_TYPES)" for
  bartowski's GLM-5.3 files is an inference from absence (the tree's tables cover ids 0-42), not a sourced
  id or layout, and again a different model family. Not a fact source.
- No IQ2_M storage type or grid in the tree (re-run): `grep -ci "iq2m\|IQ2_M"` = 0 in
  third_party/ggml/ggml-common.h and 0 in include/maya/artifact/gguf_reader.hpp (its type-name switch stops
  at case 42); tools/nemochonk/gguf.py's TYPE_IDS (:13-15) and block tables (:20-21) stop at IQ2_S 22 /
  IQ1_M 29 - no IQ2_M (re-read); and ggml-common.h is byte-identical to the pinned copy (diff -q rc=0,
  re-run), so the tables the library reads are the goldens'.
- The pinned checkout's full history defines no GGML_TYPE_IQ2_M in any commit (re-run at build-n0-7; the
  other two checkouts are the new leg above): zero commits for -S, only 6e9007ae6 for -G (the WGSL helper
  name). So no in-worktree MIT source from PLAN:7-8's list can supply the IQ2_M grid.
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe (re-read this run):
  include/llama.h:147 "= 29, // except 1d tensors"; src/llama-quant.cpp:879
  `case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;`, with :470/:499/:510-530 routing the special
  tensors of the IQ2_M/IQ2_S ftypes to IQ3_S/Q2_K. A ftype recipe, not a storage type.
- PRs #35025 / #35052 cannot define the type (accepted as recorded from the prior reviews):
  ref/PLAN-nemochonk.md:61 records #35052 = MTP at merge 3ea58b12 and #35025 = the open GDP recurrent
  replay PR; neither is a quant-type PR.
- bad7d784f (the strata-llama vendor) is NOT an ancestor of HEAD (`git cat-file -t` = commit;
  `git merge-base --is-ancestor` rc=1, re-run this run).
- `git log --all -S "GGML_TYPE_IQ2_M"` over this repo's full history (re-run this run) returns NINE
  commits - the review's eight (af32ea678, f444f7398, 5e331e9fb, e2e0424d8, 01c0949e8, c6c992311,
  74beadef2, df43c826e) plus dcc98f38d, the REPORT commit that itself carries the string (REPORT:97; the
  review's enumeration omitted it - same class, no effect on the conclusion). All nine are document
  commits; no code commit on any branch defines the type.

Why not fixed: the format facts - the type id, block layout, size, scale format and grid of whatever IQ2_M
actually is - do not exist anywhere in the worktree or in any commit of this repo or of any of the three
pinned checkouts (the legs above, three of them new this run). The two resources that could carry them are
both outside this run's reach: a header read of whichever published file actually carries IQ2_M (the box
action; the file is not in the worktree - the find classifies every .gguf present), or a source defining
the type that is not in the tree (the pinned checkout's full history provably has none, at all three
checkouts). The only in-worktree shortcut - coding the variant against the IQ2_M-ftype recipe's own answer
(a file quantized with this toolchain's IQ2_M ftype stores experts as GGML_TYPE_IQ2_S,
src/llama-quant.cpp:879) - is exactly the unverified guess the parity mandate forbids: asserting the
published file's tensor types without reading its header. The review endorses refusing to code against it
today ("I agree with that call", REVIEW-RESULT.md:65) and this run agrees: a wrong guess would embed a
silent mis-decode of real weights - a correctness bug worse than the loud refusal. Settling the plan's own
tension (ref/PLAN-nemochonk.md:115 calls IQ2_M a "standard GGUF tensor type"; no such type exists in this
tree's ggml or the pin's full history) is the manager's call, not the coder's.

The hook stays open and refuses loudly on both paths, unchanged and re-checked this run: type_supported
rejects IQ2_M (moe_types.hpp:27-29), moe_forward's guards throw "nemochonk moe: unsupported weight type"
on IQ2_M and "nemochonk moe: empty or invalid geometry" on the degenerate k >= ne geometry (moe.hpp:387-396,
re-read), and moe_gpu_run's up_ok/down_ok admit only MXFP4 / IQ3_S / Q8_0 experts on the device
(moe_gpu.cu:423-428, re-read). The add-path is scoped at REPORT:106-108 (one grid + one decode + one case
each in row_bytes / wdot32, CPU and device) and needs no further facts once the header read names an
in-tree expert type.

Hand-back to the manager, exactly as the review scopes it (REVIEW-RESULT.md:216-222, bucket 3): (i) a
header read of whichever published file actually carries IQ2_M - the ggml-org file, 37.04 GB per
ref/PLAN-nemochonk.md:145 (re-read: "IQ2_M-class experts, Q8_0-class dense | ggml-org IQ2_M (37.04 GB);
community Maya-S (38.6 GB)"), is the named candidate; if its experts are an in-tree type such as IQ2_S, the
coder implements that variant along the scoped add-path with no further facts needed (the recipe's IQ2_S
answer stands as a hypothesis for the read only, not a basis to code); or (ii) a Ken amendment dropping
IQ2_M from N0.7 and PLAN:10's list. Until one lands, the verdict stays FIX-FIRST (REVIEW-RESULT.md:33).

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED at 803e99274, re-verified by the review; no action this run

The review confirms the fix and re-verifies it (REVIEW-RESULT.md:93-98): the comment (moe.hpp:95-100,
re-read this run) names llama.cpp's x86 path as the goldens' rule (id = 127/amax, ties to even, f16 scale -
arch/x86/quants.c:331-346, which q8_0_quant matches exactly) and states the ARM NEON divergence
(id = 1.0f/(amax/127), a 1-ulp tie-flip risk on ARM hosts). Comment-only; no change this run.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED at 743ab25d2, re-verified by the review; no action this run

The review confirms the fix (REVIEW-RESULT.md:100-105): moe_forward carries moe_gpu_run's geometry guards as
throws (moe.hpp:387-396 vs moe_gpu.cu:416-428, both re-read this run) - degenerate geometry, contractions
% 32, type_supported over the weight types, IQ3_S % 256 - minus the two the CPU core does not share (k <= 16
is the kernel's picks[16] limit; F32/BF16 experts are the CPU core's own), with the comment saying so. No
change this run.

## N3 (nit) - the guards let k == ne through and the margin seam overran: FIXED at fe4303858, re-verified by the review; no action this run

The review re-verified the fix under ASan/UBSan at this same code (REVIEW-RESULT.md:107-117; the guard is
unchanged since - the delta is documentation only): the guard rejects `k >= ne` (moe.hpp:387, re-read this
run) with the comment explaining the asymmetry (moe.hpp:383-386: the margin seam reads an unselected k+1-th
expert, so k < ne is required; the device computes no margin - zero-filled on download,
moe_buffers.cpp:141, INFO I1 - and deliberately keeps `k > ne`, moe_gpu.cu:416, re-read). No supported
geometry is affected (nano top-10 of 512, tiny top-4 of 16). The device-side asymmetry remains accepted:
documented, justified, and the plan defines no stand-in margin semantics to mirror. No change this run.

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

No code changed this run - the delta since the review 28942e041 is this report only - so the binaries in
scratch/build-n0-7 are current with this HEAD's code (the review's incremental rebuild verified "ninja: no
work to do" at df43c826e); the runs below re-confirm the tree is green at this HEAD:

- Incremental build of both test targets: "ninja: no work to do", rc=0, 0 warnings
  (scratch/n0-7-fixrun5/build.log).
- Fixture setup: `python3 tools/nemochonk/goldens.py check --out scratch/build-n0-7/nemochonk-fixtures`
  rc=0, sha256-pinned, silent on success (scratch/n0-7-fixrun5/fixtures.log).
- nemochonk_moe_parity_test: 11476 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun5/parity.log, rc=0; both layouts, blocks 2/3/5 + MTP 7, picks exact vs llama).
- nemochonk_moe_fake_test: 73 checks, 0 failed - the review's and every prior report's exact figure
  (scratch/n0-7-fixrun5/fake.log, rc=0).

## GPU / card work owed to the manager (none run by this fix run)

1. The six card-check obligations at REPORT-nc-n0-7.md:111-132: real-weight parity of the CPU core vs the
   nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the near-tie rule, unexplained flips 0)
   on the ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity
   of moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community
   file carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - I4).
3. F1's manager action, as the review scopes it (REVIEW-RESULT.md:216-222): the IQ2_M format facts - a
   header read of whichever published file actually carries IQ2_M (the box action; the ggml-org file,
   37.04 GB per ref/PLAN-nemochonk.md:145 is the named candidate), or a Ken amendment dropping IQ2_M from
   N0.7 and PLAN:10's list. The in-worktree source options are closed at every checkout and every commit
   (the legs above). If the header read shows the experts are an in-tree type (IQ2_S is the recipe's own
   answer, llama-quant.cpp:879 - a hypothesis for the read only), the coder implements that variant along
   the scoped add-path with no further facts needed.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden
and model paths are the plan's, the review's and the reports' own citations, never touched; the pinned
llama.cpp reads and the history searches went through the existing FetchContent checkouts under
scratch/build-*/_deps, inside the worktree; the GLM survey commit was read via git show, a git object). No
GPU test, engine or nvidia-smi run; no cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no
questions asked - every step decided and carried through. Scratch: all logs under scratch/n0-7-fixrun5/.
Commits: named-path add of this report only (the prior FIX-REPORT's content is preserved in git at
df43c826e, the house pattern); plain message, no Co-Authored-By / Claude-Session / Assisted-by lines, no
push. tools/review_lint.py lints the review file (REVIEW-RESULT.md, OK at the review), not this report -
per the n0-1 and prior fix-run precedent it does not apply here.