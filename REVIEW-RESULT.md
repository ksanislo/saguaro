VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n0-7 re-review (NemoChonk N0.7: the MoE library - router, latent MoE, grouped experts, shared expert)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD`. This is the second
nc-n0-7 review: the prior one (af32ea678, FIX-FIRST on F1) covered the work commits `ed209c7a4`
(step 0 merge), `2e63010e2` (step 1, CPU core + parity test), `4f57dad55` (step 2, device path +
fake test) and the report `dcc98f38d`. Since then the coder's fix-run added three commits:
`803e99274` (N1, comment-only), `743ab25d2` (N2, the CPU-side geometry guards) and `f444f7398`
(the FIX-REPORT). The full range is 30 files +5248/-199 over `02cc38626`-based n0-1 work already
reviewed three times and passed at MERGE-WITH-NITS; the delta since the prior review is exactly
FIX-REPORT.md + models/nemochonk/moe/moe.hpp (+23/-4: the N1 comment and the N2 guards) - verified
`git diff af32ea678..HEAD --stat`. Author Ken Sanislo on all commits; trailers empty; no upstream;
tree clean at review time. Reviewed against PLAN-nc-n0-7.md, REPORT-nc-n0-7.md, FIX-REPORT.md and
the refs the plan names (ref/PLAN-nemochonk.md:318's N0.7 row, :115, :145;
ref/DECISIONS-ken-nemochonk.md Q8/Q12/Q14).

## Verdict

FIX-FIRST on the one binding item that is still open: the IQ2_M expert variant (F1). PLAN-nc-n0-7.md:10
binds "support the published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered",
the N0.7 row requires "IQ3_S / IQ2_M variants" (ref/PLAN-nemochonk.md:318), and DECISIONS-ken
Q8/Q12/Q14 keep IQ2_M in the supported set ("never refused"). The coder deferred it (REPORT:92-109)
and the FIX-REPORT (F1 section) hands it back as a manager action - and per the brief's binding clause
a required item "deferred" by the coder is FIX-FIRST whatever the reason given, so the verdict stays
FIX-FIRST until the manager supplies the format facts or Ken amends the row. The FIX-REPORT's
re-verification of every evidence leg is accurate - I re-ran each one first-hand (F1 below). Both
prior nits are FIXED and verified: N1 at `803e99274` (the q8_0_quant comment now names the x86 path
as the goldens' rule and states the ARM NEON divergence; both pinned quants.c paths re-read
line-for-line), N2 at `743ab25d2` (four geometry guards at the top of moe_forward, mirroring
moe_gpu_run's, with the two non-shared ones deliberately omitted and commented). One NEW nit from
this review (N3): the N2 guards let k == ne through, and moe_forward's margin seam then overruns -
an ASan-confirmed heap-buffer-overflow on that degenerate geometry (no supported config affected).
Everything else from the prior review stands: no correctness bug on any supported path, both
plan-named test modules re-run green at this HEAD with the exact figures (parity 11476/0, fake 73/0),
feature OFF unchanged by construction, no test weakened, D-043 and CFG-2 clean.

## Findings by severity

**F1 (FIX-FIRST driver, unresolved, disposition the manager's): IQ2_M deferred - a required item of
the job.** Required by PLAN-nc-n0-7.md:10 and by the N0.7 row (ref/PLAN-nemochonk.md:318: "IQ3_S /
IQ2_M variants"); the MANAGER NOTE (PLAN:19-22) re-labels the dense quant but never drops IQ2_M, and
DECISIONS-ken-nemochonk.md Q8/Q12/Q14 (:21, :29, :33) carry it as supported ("never refused").
REPORT:92-109 defers it; FIX-REPORT:13-71 re-argues and hands it back. I re-verified every leg of the
deferral's evidence first-hand at this HEAD: (a) no IQ2_M storage type or grid in the tree -
third_party/ggml/ggml-common.h's grids are iq2xxs (:560), iq2xs (:627), iq2s (:758), iq3xxs (:1017),
iq3s (:1052), iq1s (:1135), kvalues_iq4nl (:1120) - no iq2m anywhere in the file, and the file is
byte-identical to the pinned llama.cpp's copy (`diff -q` against
scratch/build-review-n07/_deps/maya_llamacpp-src/ggml/src/ggml-common.h: IDENTICAL);
include/maya/artifact/gguf_reader.hpp's type-name list stops at case 42 (Q2_0) (:97-110) with no
IQ2_M; (b) the pinned llama.cpp has LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe -
`case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;` at scratch/build-review-n07/_deps/maya_llamacpp-src/src/llama-quant.cpp:879
(the FIX-REPORT and the prior review both cite it as "ggml/src/llama-quant.cpp:879" - the content is
right, the directory prefix is wrong; the file is src/llama-quant.cpp), and no GGML_TYPE_IQ2_M exists
under ggml/include or in ggml-common.h (grep clean); (c) bad7d784f (the strata-llama vendor
REPORT:101-103 names) is NOT an ancestor of HEAD (`git merge-base --is-ancestor`: NOT-ANCESTOR,
re-run); (d) `git log --all -S "GGML_TYPE_IQ2_M"` over the full history returns only documentation
commits (dcc98f38d the report, af32ea678 the prior review, f444f7398 the FIX-REPORT - the FIX-REPORT's
own enumeration of :38-40 lists the first two and omits its own commit; the point stands: no code
commit on any branch defines the type); (e) no PR #35025/#35052 source in the tree (grep over
third_party/, include/, src/, models/: clean); (f) the tree-wide IQ2_M/iq2m grep finds only the
Qwen4 quant name (tools/, docs/ - a different model's unsloth quant folder), the sizing comment at
include/maya/kernels/glmd_batch.hpp:95, and this job's own deferral comments (moe.hpp:12,
moe_types.hpp:4). So the block layout (size, grid, scale format) is genuinely unknowable inside the
worktree, and guessing it would violate the parity mandate - the deferral is honest. The design hook
stays open (type_supported refuses with a clear error, moe/moe_types.hpp:27-29; the add-path is scoped
at REPORT:106-108: one grid + one decode + one case each in row_bytes/wdot32 on both paths), and the
N2 fix strengthens it: moe_forward now throws "nemochonk moe: unsupported weight type" on the CPU path
too (moe.hpp:389-392), proven by the fix-run's 14-case guard check (scratch/moe_guard_check.cpp,
14/14 throw, log scratch/n0-7-fix-guard.log verified). The plan's own tension stands for the manager
to settle: ref/PLAN-nemochonk.md:115 asserts the community files carry "standard GGUF tensor types
(MXFP4, BF16, IQ3_S, IQ2_M, Q8_0)" but no IQ2_M storage type exists in this tree's ggml or the pinned
llama.cpp - either the type comes from PRs #35025/#35052 (allowed MIT sources, PLAN:7-8) or the plan's
assertion is wrong. Fix options, all manager actions: (i) a header read of whichever published file
actually carries IQ2_M (ggml-org's, 37.04 GB per ref/PLAN-nemochonk.md:145) or a pinned
llama.cpp/PR source defining GGML_TYPE_IQ2_M + grid - then the coder implements the variant;
(ii) a Ken amendment dropping IQ2_M from N0.7 (and from PLAN:10's list). Until one lands, the verdict
stays FIX-FIRST.

**N1 (nit, comment) - FIXED at `803e99274`, verified.** The prior review found moe.hpp's q8_0_quant
comment claiming "x86 AVX / ARM NEON: id = 127/amax" when only x86 does. The fix (comment-only,
moe.hpp:95-100) now names llama.cpp's x86 path as the rule this core implements (id = 127/amax, ties
to even - the goldens' path) and states the ARM NEON divergence (id = 1.0f/(amax/127), a 1-ulp
difference that can flip a tie on an ARM host). Re-verified line-for-line in the pinned checkout:
x86 arch/x86/quants.c computes d = maxScalar/127.f, id = (maxScalar != 0) ? 127.f/maxScalar : 0,
_MM_ROUND_NEAREST ties-to-even (:331-346) - exactly what q8_0_quant (moe.hpp:101-109) does; ARM
arch/arm/quants.c computes d = amax/127 then id = d ? 1.0f/d : 0 (:63-64) - the divergence as stated.
The code is untouched and was right for the goldens' x86 path; the device mirror q8_block_d
(moe_gpu.cu:46-55) matches x86 too. The same-family n0-1 comment nits (tools/nemochonk/gguf.py:225,
models/nemochonk/ref/fixture.hpp:88) were left alone, as the prior review scoped N1 to this file.

**N2 (nit, robustness) - FIXED at `743ab25d2`, verified - but see N3 for a residual hole.**
moe_forward now carries four geometry guards (moe.hpp:385-394, plus the <stdexcept> include at :27)
throwing std::runtime_error in the device's message style: (1) empty/invalid geometry
(T == 0 || ne == 0 || k == 0 || k > ne || dim == 0 || lat == 0 || fexp == 0), (2) contractions
% 32, (3) type_supported over all seven weight types, (4) IQ3_S contraction % 256. The two device
checks deliberately not copied - k <= 16 (the kernel's picks[16] limit; topk_row has none) and the
F32/BF16-expert refusal (the CPU core's own) - are omitted with a comment saying so (moe.hpp:383-384),
and that is correct against moe_gpu.cu:416-428 (re-read: the device guard block matches, the CPU copy
is faithful minus the two). The silent-misread doors each guard closes check out against the code: a
contraction not a multiple of 32 made q8_0_quant's b += 32 loop read x[b + j] for j < 32 past the row
end (moe.hpp:102-108); an IQ3_S contraction not a multiple of 256 truncated row strides through
row_bytes' integer division (moe_types.hpp:39, default 0 at :40) and mis-framed wcode32's (b / 8) * 110
block math (moe.hpp:278); an unsupported expert type fell through wval's default and decoded as BF16
over a zero row stride (moe.hpp:251-259); ne == 0 with k > 0 was a taken[bi] write on an empty vector
in topk_row (moe.hpp:150-164) - now caught by the k > ne / ne == 0 guard. No supported geometry is
affected (tiny 128/64/96 and nano 3072/768/4096 are multiples of 32 and 256; the synthetic F32 check
32/32/32 passes - the parity module is green with the guards in place). The fix-run's guard check
(scratch/moe_guard_check.cpp: 14 malformed cases, null weights safe because the guards run before any
weight pointer is touched) throws 14/14 with the expected messages - log verified
(scratch/n0-7-fix-guard.log), source and build log present. Throws rather than asserts is right (the
device throws; an assert compiles out under the house Release build). The N0.2 loader remains the
natural enforcement point; these guards are the backstop until it lands.

**N3 (NEW nit, robustness/memory safety, this review): the guards let k == ne through, and the margin
seam then overruns.** moe.hpp:385 rejects only k > ne, so a Layer with experts == top_k passes - but
the margin computation assumes ne > k: moe.hpp:417 `std::partial_sort(srt.begin(), srt.begin() + k + 1,
srt.end(), ...)` has middle > last when k == ne (UB per the standard) and moe.hpp:418 reads srt[k]
== srt[ne] on a size-ne vector (out-of-bounds). Confirmed first-hand with an ASan/UBSan build of a
scratch program (scratch/moe_k_eq_ne_check.cpp, F32 layer, 4 experts / top_k 4 / T 2):
"AddressSanitizer: heap-buffer-overflow ... READ of size 4" inside partial_sort via moe_forward.
Pre-existing (from step 1, `2e63010e2`), not introduced by the fix - but the N2 commit codified the
geometry contract and left this hole in it, and the N0.2 loader (the guard's reason to exist) would
meet a malformed/corrupt GGUF with n_expert == top_k exactly here. No supported geometry is affected
(nano top-10 of 512, tiny top-4 of 16), and the device path is unaffected (it computes no margin -
I1). Cheap fix, coder's choice: reject k >= ne in the guard, or guard the margin seam when ne == k
(e.g. margin = +inf / 0 there). Does not change the verdict (already FIX-FIRST on F1).

**INFO (carried from the prior review, all still accurate - no action owed):**

- **I1.** The device router skips the margin seam (zero-filled on download, moe_buffers.cpp:141) -
  fine for N0; the card checks use the CPU core's margins.
- **I2.** The experts' work-list order is nondeterministic (atomicAdd cursor, moe_gpu.cu:284) -
  harmless by construction: distinct (t, j) slots and j-order accumulation in acc_norm_kernel.
- **I3.** Full ctest (110) not re-run at this review - only the two plan-named modules plus their
  fixture setup (below), per the review instruction. The delta since the prior review touches only
  moe.hpp (a comment + guards) and FIX-REPORT.md; nothing outside the family links nemochonk_moe;
  the coder's scratch/n0-7/ctest-final.log ("100% tests passed, 0 tests failed out of 110") and the
  fix-run's rebuild stand. check_env_ban.py not re-run (not a test module); CFG-2 verified by grep
  (clean).
- **I4.** HIP -fsyntax-only not run: this machine has no ROCm, no hipcc, no clang - and no nvcc
  either now (`which nvcc hipcc clang clang++`: nothing; no /opt/rocm). The plan's "where you can"
  (PLAN:13) is not "can" here; REPORT:80-90 discloses exactly that. The prior review's three
  substitute legs stand (every cuda* runtime name in include/maya/hip_compat/cuda_runtime.h; the
  half/bit intrinsics are the ones src/hy4/ds4/ds4_iq.cu and src/mm3/* compile under on ROCm hosts;
  the DECL_CUDA/IMPL_CUDA convention matches ds4_iq.cu:47-48). The real hipcc gfx1201 check is owed
  to a ROCm host (REPORT:128-129). The nvcc 13.1 sm_75 -Wall -Wextra 0/0 record over the device
  source stands unchanged: no device source or device-included header changed since
  (moe.hpp is included only by moe_parity_test.cpp - whole-tree grep; the other hits are a comment in
  models/nemochonk/CMakeLists.txt:7), and the prior review's object (scratch/n0-7-review/moe_gpu.o,
  658,432 bytes) is still present.
- **I5.** IQ3_S has no golden (ref.py does not decode it; no published file listed carries it) - the
  decode was hand-verified against both authorities in the prior review (llama.cpp
  dequantize_row_iq3_s ggml-quants.c:2608-2650 AND DS4's ds4_iq.cu:311-324 line-for-line); the
  report owes card validation if a community file ever carries IQ3_S (REPORT:124-127).

## What was re-verified first-hand at this HEAD

Tests, one at a time, CPU-only (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; logs under
scratch/n0-7-rereview-*): forced rebuild of the parity TU after the moe.hpp change (touch + rebuild,
scratch/build-review-n07, ninja): 0 warnings, 0 errors (scratch/n0-7-rereview-build.log). Fixture
setup (`python3 tools/nemochonk/goldens.py check`, sha256-pinned): rc=0
(scratch/n0-7-rereview-fixtures.log). **nemochonk_moe_parity_test: 11476 checks, 0 failed** - the
report's and the prior review's exact figure (ctest run + direct binary run,
scratch/n0-7-rereview-parity.log / -parity-direct.log); both layouts, trunk blocks 2/3/5 and MTP
block 7, every seam vs ref.* and llama.*, picks exact. **nemochonk_moe_fake_test: 73 checks, 0
failed** - the exact figure (ctest + direct run, scratch/n0-7-rereview-fake.log). No GPU test was run
(no CUDA/HIP binaries, no engine, no nvidia-smi); this machine has no nvcc/hipcc/clang (verified), so
no compile arm was owed beyond the CPU rebuild.

The fix-run's record, checked against the artifacts it left: the N1/N2 commits touch only
models/nemochonk/moe/moe.hpp (named-path adds); the FIX-REPORT is f444f7398's only file; the
guard-check source and its 14/14 log are present (scratch/moe_guard_check.cpp,
scratch/n0-7-fix-guard.log, -guard-build.log); the fix-run's test logs carry the same figures
(scratch/n0-7-fix-parity.log 11476/0, -fake.log 73/0, -fixtures.log rc=0 silent, -build.log
0-warning); the pinned-checkout reads went through the review's existing FetchContent checkout under
scratch/build-review-n07/_deps (inside the worktree). One citation inaccuracy noted (the
"ggml/src/llama-quant.cpp:879" path prefix, F1 above) and one enumeration omission (the
git log --all -S list, F1 (d)) - both immaterial to the conclusions.

Housekeeping checks over the full range: feature OFF unchanged by construction - the diff is additive
under models/nemochonk plus .gitignore +1 and root CMakeLists.txt +5 (the add_subdirectory, the
n0-1-reviewed pattern); serve/, include/, src/, engines/ and tools/review_lint.py have 0-line diffs
over the range, so the generated serve/qfn_engine.py is untouched (no generator run owed). No
locks/threads/async in the new code (grep for std::thread/mutex/async/fork/system/popen: clean); the
tests are single-threaded with sequential stdout; the device kernels are stream-ordered on the
caller's stream - no stdout-interleaving surface. No SAGUARO_* env knobs (CFG-2, grep clean over
models/nemochonk/). No absolute paths outside the repo and no secrets in the new code (grep clean).
D-043 clean: src/ carries no nemochonk or qwen4moe directory, no forbidden path is referenced, and
the provenance is the tree's third_party/ggml (llama.cpp MIT, byte-identical to the pinned copy -
diff -q) + this repo's own DS4 code + the repo's own tools/nemochonk/ref. No test weakened: no test
file changed since the prior review (the fix-run touched moe.hpp and FIX-REPORT.md only); both test
files remain pure additions over the base. Commit hygiene on the three new commits: author Ken
Sanislo throughout, trailers empty, named paths only, plain messages, no push.

## Plan conformance

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | Read ref/PLAN-nemochonk.md section 7 row N0.7 + sections 3-6 + DECISIONS-ken (PLAN:3-4) | done - the job row's components (router sigmoid/score-space bias/top-10/x 3.16, latent down/up + norm, MXFP4 up/down with the relu^2 clamp, grouped over rows, shared expert) are all built (`2e63010e2`, `4f57dad55`); the report consumes the row's "Build from" |
| 2 | LICENCE D-043: MIT sources only; never read/copy Maya's nemochonk/qwen4moe (PLAN:7-9) | done - provenance re-verified at this HEAD (third_party/ggml byte-identical to the pinned copy; the DS4 IQ3_S transcription verified line-for-line in the prior review; src/ carries no forbidden path; no PR #35025/#35052 source in the tree) |
| 3 | Support the published GGUFs as offered, no requantizing (PLAN:10): MXFP4 experts + Q8_0/BF16 dense per the MANAGER NOTE (PLAN:19-22), IQ2_M | missing - IQ2_M deferred (REPORT:92-109; FIX-REPORT F1), the sole FIX-FIRST driver; MXFP4 + Q8_0 + BF16 + F32/F16 + IQ3_S done, no requantizing anywhere |
| 4 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done - `2e63010e2` (parity) + `4f57dad55` (fake); CPU-only re-verified at this review (CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi, no GPU binary) |
| 5 | CUDA sources compile (nvcc sm_75); HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done (CUDA) / disclosed (HIP) - the prior review's nvcc 13.1 sm_75 -Wall -Wextra 0/0 record stands (no device source changed since; the 658,432 B object still present); HIP impossible here (no ROCm/hipcc/clang - re-verified, I4), the real hipcc owed to a ROCm host (REPORT:128-129) |
| 6 | Code under the family's library location; one CMake target; tests in ctest (PLAN:14-15) | done - models/nemochonk/moe/, one STATIC target nemochonk_moe, both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk (models/nemochonk/CMakeLists.txt); unchanged since the prior review |
| 7 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done - grep clean over models/nemochonk/ at this HEAD |
| 8 | Minimal comments (PLAN:15) | done - dense but substantive (provenance, numerics policy, guards); house style |
| 9 | REPORT: what was built, tests run with results, what the card checks must prove (PLAN:16) | done - `dcc98f38d`; all three present; every figure re-verified at this HEAD (11476/0, 73/0, the 110/110 log, the nvcc record) |
| 10 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done - named paths on all commits incl. the fix-run's; author Ken Sanislo; trailers empty; no upstream |
| 11 | Commit after each numbered step (brief) | done - `2e63010e2` (step 1), `4f57dad55` (step 2), `dcc98f38d` (report), the fix-run's one-commit-per-fix (`803e99274`, `743ab25d2`, `f444f7398`) |
| 12 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth (PLAN:19-22) | done - the library's primary path is MXFP4 experts + Q8_0 dense; the card checks name both files (REPORT:113-117) |
| 13 | NC BAR: the card-check obligations enumerated (PLAN:24-27) | done (as obligations) - REPORT:111-132 lists all six (real-weight parity at the bar with the near-tie rule, device-vs-CPU bit parity, the 16.0 clamp that is not a GGUF key, IQ3_S without a golden, HIP on a ROCm host, router bias space); the card work itself is later, listed below |

12 of 13 done; row 3 missing (IQ2_M deferred, handed back to the manager by the FIX-REPORT) - the sole
FIX-FIRST driver, and the fix needs no coder code today (format facts or a plan amendment). The FIX-
REPORT's own disposition matches the prior review's scope ("the fix is the manager's ... no code change
is possible in-worktree today"), and the N2 guards now make the CPU path refuse IQ2_M with a clear
throw as well.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified;
the job adds no runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules verified directly).

tools/review_lint.py: OK (run on this file after writing).

## GPU work owed to the manager (none run by this review)

1. The six card-check obligations at REPORT:111-132, all on-card and all later than this job:
   real-weight parity of the CPU core vs the /opt/llm nano goldens at the NC BAR (rel <= ~1.5e-2 per
   seam, picks under the near-tie rule, unexplained flips 0) on the ggml-org MXFP4 + Q8_0 dense file
   and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity of moe_gpu_run's seams; the 16.0
   clamp that is not a GGUF key; IQ3_S decode validation if a community file carries it; the router
   bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201
   (REPORT:128-129; impossible on this machine - verified, I4).
3. The IQ2_M format facts - F1's driver: a header read of whichever published file actually carries
   IQ2_M (ggml-org's, 37.04 GB per ref/PLAN-nemochonk.md:145), or a pinned llama.cpp / PR #35025 or
   #35052 source (both allowed MIT sources, PLAN:7-8) defining GGML_TYPE_IQ2_M + its grid - or a Ken
   amendment dropping IQ2_M from N0.7. Until one lands, the verdict stays FIX-FIRST.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150,
   n0-1's open item).

## Housekeeping

REVIEW-RESULT.md is the only file written and committed (replacing the prior review's copy per the
house pattern); no code edited (the one `touch` on moe.hpp changed no content - git status clean);
scratch artifacts and logs under scratch/ only (scratch/n0-7-rereview-*, scratch/moe_k_eq_ne_check.cpp
- the ASan check's source kept, its binary removed); no GPU test, engine or nvidia-smi run (no
nvcc/hipcc/clang on this machine - verified); no path outside the worktree read, listed or written;
relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked -
every step of the plan carried through to this report; no Co-Authored-By / Claude-Session /
Assisted-by lines.