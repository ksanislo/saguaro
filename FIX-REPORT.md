# FIX-REPORT nc-n0-7 - disposition of every REVIEW-RESULT.md finding (written 12-19, unattended fix run)

Responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST, at af32ea678) against PLAN-nc-n0-7.md and REPORT-nc-n0-7.md.
One FIX-FIRST driver (F1, the IQ2_M expert variant), two nits (N1, N2), five INFO items (I1-I5). Both nits are
fixed and committed - N1 at 803e99274 (comment-only), N2 at 743ab25d2 (the geometry guards) - and both plan-named
test modules re-run green at this HEAD with the review's exact figures (parity 11476/0, fake 73/0, one at a time,
CPU-only). F1 carries the review's own disposition - "the fix is the manager's - supply the IQ2_M format facts or
amend the row - no code change is possible in-worktree today" (REVIEW-RESULT.md:23-24) - and is argued below with
every leg re-verified first-hand; the N2 fix strengthens its deferral hook (IQ2_M now throws a clear error on the
CPU path too). No GPU was touched: no CUDA/HIP test binary, no engine, no nvidia-smi; the nvcc arm of the review's
record stands (no device source changed - see N2's verification); this machine has no nvcc/hipcc/clang now (which).

## F1 (FIX-FIRST driver) - IQ2_M deferred, a required item of the job: NOT fixed here; manager action, as the review scopes it

What the review found (REVIEW-RESULT.md:35-60): PLAN-nc-n0-7.md:10 binds "support the published GGUFs (ggml-org
MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row requires "IQ3_S / IQ2_M variants"
(ref/PLAN-nemochonk.md:318), DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the supported set ("never refused" -
ref/DECISIONS-ken-nemochonk.md:21,29,33), and the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never
drops IQ2_M - yet the coder deferred it (REPORT-nc-n0-7.md:92-109), which the brief's binding clause makes
FIX-FIRST whatever the reason.

What I re-verified first-hand (worktree-contained, relative paths) - every leg of the deferral's evidence holds:

- No IQ2_M storage type or grid in the tree: third_party/ggml/ggml-common.h's grids stop at iq2xxs / iq2xs /
  iq2s / iq3xxs / iq3s / iq1s (:560-1135, no iq2m), and that file is byte-identical to the pinned llama.cpp's
  copy (diff -q). include/maya/artifact/gguf_reader.hpp's type list stops at case 42 (Q2_0) with no IQ2_M.
- The pinned llama.cpp (3cf03257f per third_party/ggml/VERSION.txt; the FetchContent checkout under
  scratch/build-review-n07/_deps/maya_llamacpp-src) has LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe -
  llama-quant.cpp:879 `case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;` - and no GGML_TYPE_IQ2_M or
  iq2m_grid anywhere under ggml/include or in ggml-common.h.
- bad7d784f (the strata-llama vendor REPORT:101-103 names) is NOT an ancestor of HEAD (git merge-base
  --is-ancestor, re-run here).
- The tree-wide grep for IQ2_M / iq2m finds only: the Qwen4 quant name (tools/qwen4/models.json,
  tools/qwen4_graft.py, tools/test_setup_qwen4.py, docs/MODELS.md, docs/SETUP.md, CHANGELOG.md - a different
  model's unsloth quant folder, unrelated to this library), the sizing comment at
  include/maya/kernels/glmd_batch.hpp:95, the sibling branch's loader sizing estimate (869c169ed, "IQ2_M as the
  plan's 2.75-bit sizing estimate"), and this job's own deferral comments (moe.hpp:12, moe_types.hpp:4).
  `git log --all -S "GGML_TYPE_IQ2_M"` over
  the full history returns only this review's and the report's commits (af32ea678, dcc98f38d - the two
  documents' prose mentions); no code commit on any branch ever defines the type. No PR #35025/#35052 source
  exists anywhere in the tree (grep clean over third_party/, include/, src/, models/).

Why not fixed: both of the review's fix options need resources outside this worktree, and guessing the format is
worse than the disclosed gap. Option (i) - implement the variant - needs the format facts: a header read of
whichever published file actually carries IQ2_M (the 37.04 GB ggml-org file per ref/PLAN-nemochonk.md:145 - no
published NemoChonk GGUF is in the worktree, the only .gguf it tracks being the unrelated data/glm5-synth.gguf;
the plan's own citations place the model's files under /opt/llm/models/..., a path this run never leaves) or a
pinned llama.cpp / PR #35025 or #35052 source defining GGML_TYPE_IQ2_M plus its grid (allowed MIT sources per
PLAN:7-8, but not in the tree and not fetchable from here). Without those, the block layout - size, grid, scale
format - is unknowable in-worktree, and the review is explicit that "guessing it would violate the parity
mandate" (REVIEW-RESULT.md:50). Option (ii) - a Ken amendment dropping IQ2_M from N0.7 and from PLAN:10's list -
amends the plan and the decisions documents, which are Ken's and the manager's to amend, not the coder's. The
review itself scopes the disposition: "the fix is the manager's ... no code change is possible in-worktree today"
(REVIEW-RESULT.md:23-24), and the verdict stays FIX-FIRST "until one lands" (:60). Fabricating a stand-in layout
would put an unverified encoding into a library whose whole contract is bit-parity with the goldens.

Hand-back to the manager (the review's list, REVIEW-RESULT.md:236-239): supply the IQ2_M format facts - a header
read of whichever published file actually carries IQ2_M, or a pinned llama.cpp / PR #35025 / #35052 source
defining GGML_TYPE_IQ2_M + its grid - and the coder then implements the variant along the add-path REPORT:106-108
already scoped (one grid + one decode + one case each in row_bytes / wdot32 on both paths); or Ken amends the
N0.7 row and PLAN:10. One tension for whoever settles it, flagged by the review and re-verified here:
ref/PLAN-nemochonk.md:115 calls IQ2_M one of the files' "standard GGUF tensor types", but no IQ2_M storage type
exists in this tree's ggml or the pinned llama.cpp - either the type comes from those PRs or the plan's assertion
is wrong.

What this run changed for F1: nothing directly - but N2's guards (below) close the silent-misread door the
deferral left open on the CPU path: type_supported now refuses IQ2_M (or any unsupported type) in moe_forward
with a clear "nemochonk moe: unsupported weight type" throw, where before N2 an unsupported expert type fell
through wval's default (moe.hpp:251-259 treats anything not F32/F16 as BF16) and decoded as BF16 over a zero row
stride (row_bytes' default returns 0, moe_types.hpp:40). Proven in scratch (14/14 cases throw, below). The design
hook stays open exactly as REPORT:106-108 scoped it.

## N1 (nit) - the q8_0_quant comment overstated the ARM quantizer: FIXED - 803e99274

What the review found (REVIEW-RESULT.md:62-71): moe.hpp:94 said "x86 AVX / ARM NEON: id = 127/amax, ties to
even" - only x86 does. The code itself was right for the goldens' path, but the pinned tree's NEON path computes
d = amax/127 then id = 1.0f/d (arch/arm/quants.c:63-64), the reciprocal of the fp32 scale, which can differ from
127/amax by 1 ulp and flip a q8_0 tie on an ARM host.

What I changed (803e99274, models/nemochonk/moe/moe.hpp:95-100, comment-only): the comment now names llama.cpp's
x86 path as the rule this core implements - id = 127/amax, ties to even, the goldens' path - and states the ARM
NEON divergence (id = 1.0f/(amax/127), a 1-ulp difference that can flip a tie on an ARM host). The code is
untouched.

Verified first-hand in the pinned checkout (scratch/build-review-n07/_deps/maya_llamacpp-src): x86
arch/x86/quants.c:331-346 computes d = maxScalar/127.f, id = 127.f/maxScalar (0 when maxScalar == 0), rounds
_MM_ROUND_NEAREST (ties-to-even) - exactly what q8_0_quant (moe.hpp:101-109) does (d = f16(amax/127) and
id = 127/amax at :105, std::nearbyint under the default FE_TONEAREST at :107); NEON arch/arm/quants.c:63-64
computes d = amax/127, id = d ? 1.0f/d : 0 - the review's claim confirmed line for line. The device mirror
q8_block_d (moe_gpu.cu:46-55, id = 127/am) matches x86 too, so the device path needs no note.

Scope notes: moe.hpp:7-8's "the ggml-cpu SIMD way (q8_0_quant: id = 127/amax, ties to even, f16 scale)" was left
as-is - it defers to q8_0_quant's now-corrected comment and uses the plan's own NC BAR phrasing
(PLAN-nc-n0-7.md:27), and the review scoped N1 to :94. The same-family n0-1 comment nits (tools/nemochonk/
gguf.py:225, models/nemochonk/ref/fixture.hpp:88) are not findings of this review and were not touched.

## N2 (nit) - the CPU core lacked the device path's geometry guards: FIXED - 743ab25d2

What the review found (REVIEW-RESULT.md:73-81): moe_gpu_run rejects past-the-kernel geometry up front
(moe_gpu.cu:416-428), but moe_forward trusted its caller - a malformed IQ3_S layer whose contraction is not a
multiple of 256 would silently compute truncated row strides through row_bytes' integer division
(moe_types.hpp:37-39), and the N0.2 loader is the natural enforcement point, but copying the device's checks
into moe_forward is cheap and keeps the CPU reference from silently mis-reading a bad Layer.

What I changed (743ab25d2, models/nemochonk/moe/moe.hpp:383-394 + the <stdexcept> include at :27): four guards
at the top of moe_forward, throwing std::runtime_error in the device's message style -

1. empty or invalid geometry: T == 0 || ne == 0 || k == 0 || k > ne || dim == 0 || lat == 0 || fexp == 0;
2. the contractions must be multiples of 32: dim % 32 || lat % 32 || fexp % 32;
3. unsupported weight type: type_supported over all seven weight types (the five dense ones and both expert
   types);
4. IQ3_S needs its contraction a multiple of 256: (t_up == IQ3_S && lat % 256) || (t_down == IQ3_S && fexp % 256).

Two of the device's checks are deliberately not copied, with a comment saying so (moe.hpp:383-384): k <= 16 is
the kernel's picks[16]/wv[16] array limit (topk_row has no such limit - rejecting k > 16 on the CPU would shrink
the CPU's accepted set for no safety gain), and the F32/BF16-expert refusal is the device's own limitation -
those expert types are the CPU core's (moe_gpu.cu:426 says so). Throws rather than asserts: the device throws
(moe_gpu.cu:416-428), and an assert would compile out under the house Release build - the review offered "into
moe_forward (or an assert)".

What the guards prevent (the silent-misread door, checked against the code): a contraction not a multiple of 32
made q8_0_quant's b += 32 loop read past the row's end (moe.hpp:102-108 reads x[b + j] for j < 32); IQ3_S with
a contraction not a multiple of 256 truncated row strides through row_bytes (moe_types.hpp:39) and mis-framed
wcode32's (b / 8) * 110 block math (moe.hpp:277-282); an unsupported expert type decoded as BF16 over a zero
row stride through wval's default (moe.hpp:251-259); and ne == 0 with k > 0 was an out-of-bounds write in
topk_row (taken[bi] on an empty vector, moe.hpp:151-160). No supported geometry is affected: tiny 128/64/96 and
nano 3072/768/4096 are all multiples of 32 and 256, and the synthetic F32 wiring check (32/32/32, 4 experts,
top_k 2, T 2 - moe_parity_test.cpp:259-263) passes with the guards in place.

Verification (CPU only):

- Both plan-named test modules green at this HEAD, run one at a time (figures below) - the guards reject nothing
  the goldens or the synthetic check use.
- scratch/moe_guard_check.cpp (a scratch program, not a ctest module - the guards run before any weight pointer
  is touched, so null weights are safe): all 14 malformed cases throw with the expected message - the seven
  geometry cases, the three % 32 cases, an unsupported dense type, an unsupported expert type (the id a future
  IQ2_M would take), and both IQ3_S % 256 cases. 0-warning build (g++ -std=c++17 -Wall -Wextra); logs
  scratch/n0-7-fix-guard-build.log, scratch/n0-7-fix-guard.log; the throwaway binary removed after the run.
- The device TU is untouched by both commits: moe_gpu.cu includes moe_gpu.cuh -> moe_buffers.hpp +
  moe_types.hpp (none changed), and a whole-tree grep for "nemochonk/moe/moe.hpp" shows moe.hpp is included
  only by moe_parity_test.cpp (the other hits are a comment in models/nemochonk/CMakeLists.txt:7 and the
  engines' own strata/kernels/native_moe.hpp, a different header). So the review's nvcc 13.1 sm_75 0/0 record
  over the 4f57dad55 device source stands unchanged; this machine has no nvcc/hipcc/clang now (which), and none
  was needed - no device source or device-included header changed.

The N0.2 loader remains the natural enforcement point (the review's own words); these guards are the backstop
until it lands.

## INFO items - no action owed

- I1 (the device router skips the margin seam, zero-filled on download): fine for N0, the card checks use the
  CPU core's margins; noted, no change.
- I2 (the experts' work-list order is nondeterministic): harmless by construction per the review (distinct
  (t, j) slots, j-order accumulation); no change.
- I3 (full ctest not re-run): this run followed the same instruction - only the two plan-named modules, one at
  a time (plus their fixture setup), below. The diff is confined to models/nemochonk/moe/moe.hpp; nothing
  outside the family links nemochonk_moe.
- I4 (HIP -fsyntax-only impossible here): re-confirmed - no ROCm, no hipcc, no clang (and no nvcc) on this
  machine; the review's three substitute legs stand as the record; the real hipcc check is owed to a ROCm host.
- I5 (IQ3_S has no golden): unchanged - the decode stays hand-verified against both authorities; the report's
  card-validation obligation stands if a community file ever carries IQ3_S.

## Tests run at this HEAD (one at a time, CPU-only: CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; no engine, no nvidia-smi, no GPU binary)

- Rebuild of both test targets in scratch/build-review-n07 (Release, ninja): the parity TU rebuilt on the
  moe.hpp change, 0 warnings 0 errors (scratch/n0-7-fix-build.log); the fake target needed no rebuild (it does
  not include moe.hpp).
- Fixture setup: `python3 tools/nemochonk/goldens.py check --out scratch/build-review-n07/nemochonk-fixtures`
  rc=0, sha256-pinned (scratch/n0-7-fix-fixtures.log).
- nemochonk_moe_parity_test: **11476 checks, 0 failed** - the review's and the report's exact figure; both
  layouts, trunk blocks 2/3/5 and MTP block 7, every seam vs ref.* and llama.*, picks exact
  (scratch/n0-7-fix-parity.log).
- nemochonk_moe_fake_test: **73 checks, 0 failed** - the review's and the report's exact figure
  (scratch/n0-7-fix-fake.log).
- scratch/moe_guard_check (not a ctest module): 14/14 malformed cases throw, 0 warnings (above).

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
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT-nc-n0-7.md:149).

## Process

Relative paths only; worktree-contained - nothing outside it read, listed or written (the /opt/llm golden paths
are the plan's and the review's own citations, never touched; the venv python was not needed - /usr/bin/python3,
the build's MAYA_PYTHON3, ran the fixture check). No cd / cd .., no git stash, no pkill -f / pgrep -f, no
sub-agents, no questions asked; every step decided and carried through. Scratch: all logs under scratch/
(n0-7-fix-*); the throwaway guard-check binary and the N1/N2 split snapshot removed after use; the pinned
llama.cpp reads went through the review's existing FetchContent checkout under scratch/build-review-n07/_deps
(inside the worktree). Commits: named-path adds only (803e99274 and 743ab25d2 = models/nemochonk/moe/moe.hpp,
one per fix; this report), plain messages, no Co-Authored-By / Claude-Session / Assisted-by lines, no push.
tools/review_lint.py lints REVIEW-RESULT.md (OK at the review, untouched by this run); it does not apply to
this report (the n0-1 FIX-REPORT precedent).