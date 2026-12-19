VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n0-7 fourth review (NemoChonk N0.7: the MoE library - router, latent MoE, grouped experts, shared expert)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` at `c6c992311`. This is the
fourth nc-n0-7 review: the first (af32ea678) passed the work commits `ed209c7a4` / `2e63010e2` /
`4f57dad55` + the report `dcc98f38d` FIX-FIRST on F1 (the IQ2_M deferral); the second (5e331e9fb) kept
FIX-FIRST on F1 after the fix-run's `803e99274` (N1) + `743ab25d2` (N2) + `f444f7398` (FIX-REPORT), and
added N3 (the k == ne margin-seam overrun); the third (01c0949e8) kept FIX-FIRST on F1 after
`fe4303858` (N3: moe.hpp +4/-2) + `e2e0424d8` (FIX-REPORT). The delta since the third review is exactly
one commit: `c6c992311` (FIX-REPORT.md only, +162/-161 - documentation, no code; `git diff
--stat 01c0949e8..HEAD` verified). The whole range: 30 files +5188/-201; every file except CMakeLists.txt
(+5), .gitignore (+1) and REVIEW-RESULT.md (this review's copy, replaced per the house pattern) is new;
both test files are pure additions; no test changed from answered to refused and no assertion weakened
anywhere in the range. Author Ken Sanislo on all 23 commits; trailers empty; no attribution lines; no
upstream tracking branch (not pushed); tree clean at review time. Reviewed against PLAN-nc-n0-7.md,
REPORT-nc-n0-7.md, FIX-REPORT.md (c6c992311's copy) and the refs the plan names: ref/PLAN-nemochonk.md's
N0.7 row (:318, "IQ3_S / IQ2_M variants"), :61 (the pinned sources table), :115, :145, :188/:198/:388, and
ref/DECISIONS-ken-nemochonk.md Q8/Q12/Q14.

## Verdict

FIX-FIRST on the one binding item that is still open: the IQ2_M expert variant (F1). PLAN-nc-n0-7.md:10
binds "support the published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered",
the N0.7 row requires "IQ3_S / IQ2_M variants" (ref/PLAN-nemochonk.md:318), and DECISIONS-ken Q8/Q12/Q14
keep IQ2_M in the supported set ("setup primary = ggml-org MXFP4, IQ2_M" Q8; "never refused" Q12; "32 GB
= IQ2_M only, supported with a warning" Q14 - all re-read this pass). The MANAGER NOTE (PLAN:19-22)
re-labels the dense quant from the published headers but never drops IQ2_M, and the plan's own section 3
places an IQ2_M layout among the published files (ggml-org IQ2_M 37.04 GB, community "Maya-S" 38.6 GB,
ref/PLAN-nemochonk.md:145). The coder deferred it (REPORT:92-109); the FIX-REPORT's F1 section
(FIX-REPORT.md:15-100) hands it back as a manager action; per the brief's binding clause a required item
"deferred" by the coder is FIX-FIRST whatever the reason given, so the verdict stays FIX-FIRST until the
manager supplies the IQ2_M format facts (a header read of the published file) or Ken amends the row. The
deferral's evidence is honest, and I re-ran every leg first-hand at this HEAD - including the two new legs
c6c992311 added, which close the worktree's own source options (F1 below). N3 is FIXED and re-verified
first-hand this pass (N3 below); N1 and N2 remain FIXED as verified. Everything else in the range is
mergeable - no new correctness finding in this pass, and the delta since the third review changes no code.

## Findings by severity

### F1 (FIX-FIRST driver, unchanged) - IQ2_M deferred, a required item of the job

Required by PLAN:10, ref/PLAN-nemochonk.md:318 ("IQ3_S / IQ2_M variants") and DECISIONS-ken Q8/Q12/Q14;
never dropped by the MANAGER NOTE. Deferred by the coder (REPORT:92-109) with a four-point case; handed
back by the FIX-REPORT as a manager action, narrowed by c6c992311 to (i) a header read of whichever
published file actually carries IQ2_M or (ii) a Ken amendment. Every leg re-verified first-hand at this
HEAD, all worktree-contained:

- No IQ2_M storage type or grid in the tree: `grep -ci "iq2m\|IQ2_M"` = 0 in third_party/ggml/ggml-common.h
  and 0 in include/maya/artifact/gguf_reader.hpp; tools/nemochonk/gguf.py's TYPE_IDS table (:14-15) stops
  at IQ2_S 22 / IQ1_M 29 with no IQ2_M.
- The pinned checkout's ggml headers define no GGML_TYPE_IQ2_M: scratch/build-n0-7/_deps/maya_llamacpp-src
  (the FetchContent checkout CMakeLists.txt:2543 pins at GIT_TAG 3cf03257f, GIT_SHALLOW FALSE) - its
  ggml/include/ggml.h storage enum stops at GGML_TYPE_IQ2_S = 22 (:412).
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe, re-read in full:
  include/llama.h:147 "= 29, // except 1d tensors"; src/llama-quant.cpp:879
  `case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;`; src/llama-model-loader.cpp:64 "IQ2_M - 2.7
  bpw"; tools/quantize/quantize.cpp:45 " 2.7  bpw quantization"; gguf-py/gguf/constants.py:5757
  MOSTLY_IQ2_M = 29. A ftype recipe, not a storage type.
- NEW leg 1 (c6c992311) verified: the pinned checkout carries the upstream full history (its refs reach
  #35193, newer than both PRs), and in it `git log --all -S GGML_TYPE_IQ2_M` returns ZERO commits;
  `-G iq2_m -- ggml/` returns only 6e9007ae6, a ggml-webgpu i-quant performance commit whose "iq2_m" is
  the create_iq2_m4 WGSL dequant-helper's name (checked in the commit's diff), not a storage type. So the
  "pinned llama.cpp source defining the type + grid" option cannot be satisfied from anything in the
  worktree - at the pin or at any commit it has ever held.
- NEW leg 2 (c6c992311) verified: PRs #35025 / #35052 cannot define the type - ref/PLAN-nemochonk.md:61
  records "#35052 (MTP, 12-18), at merge 3ea58b12; open #35025 (GDP recurrent replay)", and the pinned
  checkout confirms it: 3ea58b123 = "model : support built-in MTP for NemoChonk (#35052)"; :188/:198/:388
  place #35025 in the GDP rollback design. Neither is a quant-type PR.
- bad7d784f (the strata-llama vendor REPORT:101-103 names) is NOT an ancestor of HEAD (git merge-base
  --is-ancestor re-run: NOT-ANCESTOR).
- `git log --all -S GGML_TYPE_IQ2_M` over this repo's full history returns only the seven document commits
  (dcc98f38d, af32ea678, f444f7398, 5e331e9fb, e2e0424d8, 01c0949e8, c6c992311) - no code commit on any
  branch defines the type; the broader -G search returns only prose, including 869c169ed (the sibling
  branch's N0.2 loader) treating IQ2_M as "the plan's 2.75-bit sizing estimate" - re-checked via git show.
- Tree-wide grep over C/C++/CUDA/HPP sources finds IQ2_M only in this job's own deferral comments
  (moe.hpp:12, moe_types.hpp:4) and the sizing comment include/maya/kernels/glmd_batch.hpp:95.
- third_party/ggml/ggml-common.h is byte-identical to the pinned copy (diff -q rc=0, the pinned path being
  ggml/src/ggml-common.h), so the tables the library reads are the goldens'.

The hook stays open and refuses loudly on both paths: type_supported rejects IQ2_M (moe_types.hpp:27-29),
moe_forward's N2 guard throws "nemochonk moe: unsupported weight type" (moe.hpp:391-394), moe_gpu_run's
up_ok/down_ok refuse it (moe_gpu.cu:424-428), and the N3 guard rejects the degenerate k == ne geometry a
corrupt header could present at the loader's backstop (moe.hpp:387); the add-path is scoped at
REPORT:106-108 (one grid + one decode + one case each in row_bytes / wdot32, CPU and device). The plan's
own tension stands (ref/PLAN-nemochonk.md:115 calls IQ2_M one of the files' "standard GGUF tensor types";
no such type exists in this tree's ggml or the pinned llama.cpp's full history - either the type comes
from a source outside this worktree or the plan's assertion is wrong), and the plan places the model's
published files under /opt/llm/models/... - outside this worktree, which this review (and the coder's fix
runs) never leaves. The FIX-REPORT's observation that a file quantized with this toolchain's IQ2_M ftype
stores experts as IQ2_S (llama-quant.cpp:879) is noted as a hypothesis for the header read only - its own
text correctly refuses to code against it today (asserting the published file's tensor types without the
read is the unverified guess the parity mandate forbids), and I agree with that call. No coder code change
is possible in-worktree today; the fix is a manager action.

### N1 - FIXED (803e99274), re-verified

The q8_0_quant comment (moe.hpp:95-100) names the x86 path (arch/x86/quants.c:331-346) as the goldens'
rule - id = 127/amax, ties to even, f16 scale - and states the ARM NEON divergence (id = 1.0f/(amax/127),
a 1-ulp tie-flip risk on ARM hosts). The code matches the x86 path; the second review verified both pinned
quants.c paths line-for-line. No change since; nothing further owed.

### N2 - FIXED (743ab25d2), re-verified

moe_forward carries moe_gpu_run's geometry guards as throws (moe.hpp:387-396 vs moe_gpu.cu:416-428):
degenerate geometry, contractions % 32, type_supported over the weight types, IQ3_S % 256 - minus the two
the CPU core does not share (k <= 16 is the kernel's picks[16] limit; F32/BF16 experts are the CPU core's
own), with the comment saying so. No change since; nothing further owed.

### N3 - FIXED (fe4303858), re-verified first-hand this pass

The guard now rejects `k >= ne` (moe.hpp:387) with the comment explaining the asymmetry (moe.hpp:383-386):
the margin seam (moe.hpp:418-420) reads an unselected k+1-th expert, so k < ne is required; the device
computes no margin (zero-filled on download, moe_buffers.cpp:141, INFO I1) and deliberately keeps `k > ne`
(moe_gpu.cu:416). I re-built the second review's repro (scratch/moe_k_eq_ne_check.cpp: ne == k == 4, all
contractions 32, all F32) under ASan/UBSan at this HEAD (scratch/n0-7-rereview4/kne_check, log
scratch/n0-7-rereview4/kne.log): it terminates on the guard's throw - "nemochonk moe: empty or invalid
geometry", rc=134 (the repro's own uncaught-exception shape), zero sanitizer reports, no "returned,
margins" line - where before the fix it was a confirmed heap-buffer-overflow READ in partial_sort. With
k >= ne rejected, k+1 <= ne keeps both the partial_sort range and the srt[k] read in bounds for every
admitted geometry. No supported geometry is affected (nano top-10 of 512, tiny top-4 of 16). The
device-side asymmetry remains accepted: documented, justified, and the plan defines no stand-in margin
semantics to mirror.

### INFO (carried from the prior reviews, no action)

- I1: the device router skips the margin seam (zero-filled on download, moe_buffers.cpp:141) - documented,
  fine for N0; the N3 guard comment records why the CPU is stricter.
- I2: the group kernel's work-list atomicAdd order is nondeterministic - harmless by construction
  (distinct (t,j) slots, j-order sum).
- I3: the full ctest 110 was not re-run by this review - only the plan-named modules, per instruction;
  the coder's ctest-final.log (scratch/n0-7/ctest-final.log:224: "100% tests passed, 0 tests failed out
  of 110") re-verified, and the range is additive (nothing outside the family links nemochonk_moe).
- I4: HIP -fsyntax-only gfx1201 impossible on this machine (no ROCm/hipcc/clang); the plan's "where you
  can" qualifier stands; the real hipcc is owed to a ROCm host (REPORT:128-129). The nvcc 13.1 sm_75
  -Wall -Wextra 0/0 record stands: no device source changed since the coder's run (fe4303858 / e2e0424d8 /
  c6c992311 touch moe.hpp and documents only - moe_gpu.cu includes moe_gpu.cuh + ggml-common.h, and
  moe_gpu.cuh includes moe_buffers.hpp + moe_types.hpp, never moe.hpp - re-verified), and the 658,432 B
  object is still present (scratch/n0-7/moe_gpu_sm75_w.o).
- I5: IQ3_S has no golden on this machine; the decode was hand-verified against both authorities in the
  first review (llama.cpp's dequantize_row_iq3_s and DS4's ds4_iq.cu:311-324); the card-validation
  obligation stands (REPORT:124-127).

## What was re-run and re-verified first-hand at this HEAD

Tests, one at a time, CPU-only (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp), logs scratch/n0-7-rereview4/:

- Forced rebuild of the parity TU (touch moe.hpp, then the two test targets): 0 warnings, 0 errors
  (build.log; the fake target was already current - it does not consume moe.hpp's changed hunks).
- Fixture sha256 check (tools/nemochonk/goldens.py check): rc=0 (fixtures.log).
- nemochonk_moe_parity_test: 11476 checks, 0 failed (parity.log) - the report's and every prior review's
  exact figure; both layouts, trunk blocks 2/3/5 + MTP block 7 rebuilt from mtp_x + mixer_out-7, every
  seam vs ref.* and llama.*, picks exact vs ref.moe_ids_own + llama.ffn_moe_topk, both bias spaces, the
  synthetic F32 wiring.
- nemochonk_moe_fake_test: 73 checks, 0 failed (fake.log) - the report's and every prior review's exact
  figure; the plan's sizes recomputed independently, every upload read back byte for byte, download of
  seeded patterns, free.
- The N3 k == ne ASan/UBSan repro (above): clean guard throw, no overrun.

Checks:

- Feature OFF unchanged by construction: 0-line diffs over the full range in serve/, include/, src/,
  engines/ and tools/review_lint.py (`git diff --stat 16db01c3..HEAD -- serve/ include/ src/ engines/
  tools/review_lint.py` empty); the only non-family changes are .gitignore +1 (`!/models/nemochonk/`)
  and CMakeLists.txt +5 (add_subdirectory + comment, the accepted n0-1 pattern); serve/qfn_engine.py
  untouched, no generator run owed.
- No SAGUARO_* env knobs (CFG-2): grep over models/nemochonk/ + tools/nemochonk/ clean.
- No locks/threads/async on the host: grep over models/nemochonk/ for mutex/thread/async/lock_guard clean;
  the only concurrency surface is the device kernels' threadIdx/__syncthreads (stream-ordered, the
  caller's stream); tests single-threaded - no stdout-interleaving surface.
- No absolute paths outside the repo, no secrets: grep over models/nemochonk/ + tools/nemochonk/*.py clean
  (the /opt/llm strings are the plan's and the reports' citations of where the goldens/model files live,
  never executed or read).
- D-043 clean: src/ carries no nemochonk/qwen4moe path; provenance is the tree's MIT ggml (ggml-common.h
  byte-identical to the pinned copy, diff -q re-run this pass) + the repo's own DS4/ref code.
- No test weakened or inverted: no test file changed in the delta since the third review; both test files
  are pure additions over the base; no assertion removed anywhere in the range.
- Commit hygiene: c6c992311 touches FIX-REPORT.md only; 01c0949e8 REVIEW-RESULT.md only; named paths,
  plain messages, author Ken Sanislo, no attribution lines, no trailers, no upstream on any commit in the
  range.
- The FIX-REPORT's claims spot-checked first-hand: both new evidence legs (above), the five prior legs
  (above), the 110/110 ctest log line, the 658,432 B nvcc object, the moe_gpu.cu include set, and the
  llama-quant.cpp:879 / llama.h:147 / llama-model-loader.cpp:64 / quantize.cpp:45 / constants.py:5757
  citations - all accurate.

## Plan conformance

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | Read ref/PLAN-nemochonk.md section 7 row N0.7 + sections 3-6 + DECISIONS-ken (PLAN:3-4) | done - the job row's components (router sigmoid/score-space bias/top-10/x 3.16, latent down/up + norm, MXFP4 up/down with the relu^2 clamp, grouped over rows, shared expert) are all built (`2e63010e2`, `4f57dad55`) |
| 2 | LICENCE D-043: MIT sources only; never read/copy Maya's nemochonk/qwen4moe (PLAN:7-9) | done - re-verified at this HEAD (no forbidden path in src/; provenance the tree's MIT ggml, byte-identical to the pinned copy + the repo's own DS4/ref code; no PR #35025/#35052 source in the tree) |
| 3 | Support the published GGUFs as offered, no requantizing (PLAN:10): MXFP4 experts + Q8_0/BF16 dense per the MANAGER NOTE (PLAN:19-22), IQ2_M | missing - IQ2_M deferred (REPORT:92-109; FIX-REPORT.md:15-100), the sole FIX-FIRST driver; MXFP4 + Q8_0 + BF16 + F32/F16 + IQ3_S done, no requantizing anywhere |
| 4 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done - `2e63010e2` (parity) + `4f57dad55` (fake); CPU-only re-verified at this review (CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi, no GPU binary) |
| 5 | CUDA sources compile (nvcc sm_75); HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done (CUDA) / disclosed (HIP) - the nvcc 13.1 sm_75 -Wall -Wextra 0/0 record stands (no device source changed since; the 658,432 B object present); HIP impossible here (no ROCm/hipcc/clang), the real hipcc owed to a ROCm host (REPORT:128-129) |
| 6 | Code under the family's library location; one CMake target; tests in ctest (PLAN:14-15) | done - models/nemochonk/moe/, one STATIC target nemochonk_moe, both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk (models/nemochonk/CMakeLists.txt) |
| 7 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done - grep clean at this HEAD |
| 8 | Minimal comments (PLAN:15) | done - dense but substantive (provenance, numerics policy, guards); house style |
| 9 | REPORT: what was built, tests run with results, what the card checks must prove (PLAN:16) | done - `dcc98f38d`; all three present; every figure re-verified at this HEAD (11476/0, 73/0, the 110/110 log, the nvcc record) |
| 10 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done - named paths on all commits incl. the fix-runs'; author Ken Sanislo; trailers empty; no upstream |
| 11 | Commit after each numbered step (brief) | done - `2e63010e2` (step 1), `4f57dad55` (step 2), `dcc98f38d` (report), one commit per fix (`803e99274`, `743ab25d2`, `f444f7398`, `fe4303858`, `e2e0424d8`, `c6c992311`) |
| 12 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth (PLAN:19-22) | done - the library's primary path is MXFP4 experts + Q8_0 dense; the card checks name both files (REPORT:113-117) |
| 13 | NC BAR: the card-check obligations enumerated (PLAN:24-27) | done (as obligations) - REPORT:111-132 lists all six (real-weight parity at the bar with the near-tie rule, device-vs-CPU bit parity, the 16.0 clamp that is not a GGUF key, IQ3_S without a golden, HIP on a ROCm host, router bias space); the card work itself is later, listed below |

12 of 13 done; row 3 missing (IQ2_M deferred, handed back to the manager by the FIX-REPORT) - the sole
FIX-FIRST driver, and the fix needs no coder code today (a header read of the published file, or a plan
amendment). The FIX-REPORT's disposition matches this review's scope, and the N2/N3 guards make the CPU
path refuse IQ2_M - and the degenerate k == ne geometry - with a clear throw.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified;
the job adds no runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules verified directly).

tools/review_lint.py: OK (run on this file after writing, rc=0).

## GPU work owed to the manager (none run by this review)

1. The six card-check obligations at REPORT:111-132, all on-card and all later than this job:
   real-weight parity of the CPU core vs the /opt/llm nano goldens at the NC BAR (rel <= ~1.5e-2 per
   seam, picks under the near-tie rule, unexplained flips 0) on the ggml-org MXFP4 + Q8_0 dense file
   and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity of moe_gpu_run's seams; the 16.0
   clamp that is not a GGUF key; IQ3_S decode validation if a community file carries it; the router
   bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201
   (REPORT:128-129; impossible on this machine - verified, I4).
3. The IQ2_M format facts - F1's driver, narrowed by c6c992311: a header read of whichever published
   file actually carries IQ2_M (the box action; the ggml-org file, 37.04 GB per ref/PLAN-nemochonk.md:145
   - if its experts turn out to be an in-tree type such as IQ2_S, the coder implements that variant along
   the scoped add-path with no further facts needed), or a Ken amendment dropping IQ2_M from N0.7 and
   PLAN:10's list. The in-worktree source options are closed (F1's legs 1-2: the pinned checkout's full
   history has no commit defining GGML_TYPE_IQ2_M; #35025/#35052 are the GDP-replay / MTP PRs). Until one
   lands, the verdict stays FIX-FIRST.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150,
   n0-1's open item).

## Housekeeping

REVIEW-RESULT.md is the only file written and committed (replacing the prior review's copy per the
house pattern); no code edited; scratch artifacts and logs under scratch/n0-7-rereview4/ only; no GPU
test, engine or nvidia-smi run (the ASan repro is a host binary; the nvcc record is a build-only record
from the coder's run, re-checked as a file); no path outside the worktree read, listed or written (the
pinned llama.cpp reads and its history searches went through the existing FetchContent checkout under
scratch/build-n0-7/_deps, inside the worktree); relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked - every step of the plan carried through to this report; no
Co-Authored-By / Claude-Session / Assisted-by lines.