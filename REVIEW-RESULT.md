VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n0-7 third review (NemoChonk N0.7: the MoE library - router, latent MoE, grouped experts, shared expert)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` at `e2e0424d8`. This is
the third nc-n0-7 review: the first (af32ea678) passed the work commits `ed209c7a4` / `2e63010e2` /
`4f57dad55` + the report `dcc98f38d` FIX-FIRST on F1 (the IQ2_M deferral); the second (5e331e9fb)
confirmed the fix-run's `803e99274` (N1) + `743ab25d2` (N2) + `f444f7398` (FIX-REPORT), kept FIX-FIRST
on F1, and added N3 (the k == ne margin-seam overrun). The delta since that review is exactly two
commits: `fe4303858` (N3: moe.hpp +4/-2, the guard `k >= ne`) and `e2e0424d8` (FIX-REPORT.md only) -
verified `git diff --stat af32ea678..HEAD` (3 files: FIX-REPORT.md, REVIEW-RESULT.md, moe.hpp). No
test file changed in the delta; both test files remain pure additions over the base. Author Ken
Sanislo on all commits; trailers empty; no upstream tracking branch (not pushed); tree clean at
review time. Reviewed against PLAN-nc-n0-7.md, REPORT-nc-n0-7.md, FIX-REPORT.md and the refs the plan
names (ref/PLAN-nemochonk.md:318's N0.7 row, :115, :145; ref/DECISIONS-ken-nemochonk.md Q8/Q12/Q14).

## Verdict

FIX-FIRST on the one binding item that is still open: the IQ2_M expert variant (F1). PLAN-nc-n0-7.md:10
binds "support the published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered",
the N0.7 row requires "IQ3_S / IQ2_M variants" (ref/PLAN-nemochonk.md:318), and DECISIONS-ken Q8/Q12/Q14
keep IQ2_M in the supported set ("never refused"). The coder deferred it (REPORT:92-109) and the
FIX-REPORT's F1 section (FIX-REPORT.md:13-50) hands it back as a manager action - and per the brief's
binding clause a required item "deferred" by the coder is FIX-FIRST whatever the reason given, so the
verdict stays FIX-FIRST until the manager supplies the IQ2_M format facts or Ken amends the row. The
deferral's evidence is honest and I re-ran every leg first-hand at this HEAD (F1 below). The N3 fix is
correct and verified (N3 below); N1 and N2 remain FIXED as the second review verified. Everything else
in the range is mergeable - no new correctness finding in this pass.

## Findings by severity

### F1 (FIX-FIRST driver, unchanged) - IQ2_M deferred, a required item of the job

Required by PLAN:10, ref/PLAN-nemochonk.md:318 ("IQ3_S / IQ2_M variants") and DECISIONS-ken Q8/Q12/Q14
("never refused"); never dropped by the MANAGER NOTE (PLAN:19-22 re-labels the dense quant only).
Deferred by the coder (REPORT:92-109) with a four-point case; handed back by the FIX-REPORT as a
manager action. Every leg re-verified first-hand at this HEAD:

- No IQ2_M storage type or grid in the tree: `grep -ci "iq2m\|IQ2_M"` = 0 in
  third_party/ggml/ggml-common.h and 0 in include/maya/artifact/gguf_reader.hpp; the pinned checkout's
  ggml headers (scratch/build-review-n07/_deps/maya_llamacpp-src/ggml/include/) define no
  GGML_TYPE_IQ2_M either.
- The pinned llama.cpp (GIT_TAG 3cf03257f, CMakeLists.txt:2543) carries LLAMA_FTYPE_MOSTLY_IQ2_M only
  as a requantize recipe: src/llama-quant.cpp:879 `case LLAMA_FTYPE_MOSTLY_IQ2_M: return GGML_TYPE_IQ2_S;`
  (re-read this run) - a ftype recipe, not a storage type.
- bad7d784f (the strata-llama vendor REPORT:101-103 names) is NOT an ancestor of HEAD (git merge-base
  --is-ancestor re-run: NOT-ANCESTOR).
- `git log --all -S GGML_TYPE_IQ2_M` returns only document commits (dcc98f38d, af32ea678, f444f7398,
  5e331e9fb, e2e0424d8) - no code commit on any branch defines the type.
- Tree-wide grep over C/C++/CUDA sources finds IQ2_M only in this job's own deferral comments
  (moe.hpp:12, moe_types.hpp:4) and the sizing comment include/maya/kernels/glmd_batch.hpp:95.

The hook stays open and now refuses loudly on both paths: type_supported (moe_types.hpp:27) rejects it,
moe_forward's N2 guard throws "unsupported weight type" (moe.hpp:391-394), moe_gpu_run's up_ok/down_ok
reject it (moe_gpu.cu:424-428); the add-path is scoped at REPORT:106-108 (one grid + one decode + one
case each in row_bytes / wdot32, CPU and device). The plan's own tension stands (ref/PLAN-nemochonk.md:115
calls IQ2_M a standard tensor type; no such type exists in this tree's ggml), and the plan places the
model's published files under /opt/llm/models/... - outside this worktree, which this review (and the
coder's fix run) never leaves. The fix is a manager action: the format facts (a header read of whichever
published file actually carries IQ2_M - ggml-org's, 37.04 GB per ref/PLAN-nemochonk.md:145 - or a pinned
llama.cpp / PR #35025 or #35052 source defining the type + grid, both allowed MIT sources per PLAN:7-8)
- or a Ken amendment dropping IQ2_M from N0.7. No coder code change is possible in-worktree today;
guessing the block layout would violate the parity mandate. The FIX-REPORT's disposition matches the
second review's scope exactly.

### N1 - FIXED (803e99274), re-verified

The q8_0_quant comment (moe.hpp:95-100) now names the x86 path (arch/x86/quants.c:331-346) as the
goldens' rule - id = 127/amax, ties to even, f16 scale - and states the ARM NEON divergence
(id = 1.0f/(amax/127), a 1-ulp tie-flip risk on ARM hosts). The code matches the x86 path; the second
review verified both pinned quants.c paths line-for-line. No change since; nothing further owed.

### N2 - FIXED (743ab25d2), re-verified

moe_forward carries moe_gpu_run's geometry guards as throws (moe.hpp:387-396 vs moe_gpu.cu:416-428):
degenerate geometry, contractions % 32, type_supported over all seven weight types, IQ3_S % 256 - minus
the two the CPU core does not share (k <= 16 is the kernel's picks[16] limit; F32/BF16 experts are the
CPU core's own), with the comment saying so. The guard log (scratch/n0-7-fixrun2-guard.log) shows all
15 cases throwing, verified. No change since; nothing further owed.

### N3 - FIXED (fe4303858), verified first-hand this pass

The second review's repro (scratch/moe_k_eq_ne_check.cpp: a Layer with ne == k == 4, all contractions
32 - passes every other guard) overran the margin seam before the fix: partial_sort's middle =
begin+k+1 > last and srt[k] == srt[ne] OOB on a size-ne vector. The fix tightens the guard to
`k >= ne` (moe.hpp:387) with a comment explaining the asymmetry (moe.hpp:383-386): the margin seam
(moe.hpp:418-420) reads an unselected k+1-th expert, so k < ne is required; the device computes no
margin (zero-filled on download, INFO I1) and deliberately keeps `k > ne` (moe_gpu.cu:416). I re-ran
the repro myself at this HEAD under ASan/UBSan (scratch/n0-7-rereview3/kne_check): it now terminates on
the guard's throw - "nemochonk moe: empty or invalid geometry", rc=134 (uncaught exception, the repro's
own shape), zero sanitizer reports, no "returned, margins" line - where before it was a confirmed
heap-buffer-overflow READ. With k >= ne rejected, k+1 <= ne, so both the partial_sort range and the
srt[k] read are in bounds for every admitted geometry. No supported geometry is affected (nano top-10
of 512, tiny top-4 of 16). The device-side asymmetry is accepted: documented, justified (no margin
seam on the device), and the plan defines no stand-in margin semantics to mirror. The coder's choice to
reject rather than invent a margin value is the right call against the parity mandate.

### INFO (carried from the second review, no action)

- I1: the device router skips the margin seam (zero-filled on download, moe_gpu.cu) - documented, fine
  for N0; the N3 guard comment now records why the CPU is stricter.
- I2: the group kernel's work-list atomicAdd order is nondeterministic - harmless by construction
  (distinct (t,j) slots, j-order sum).
- I3: the full ctest 110 was not re-run by this review - only the plan-named modules, per instruction;
  the coder's ctest-final.log (scratch/n0-7/ctest-final.log:224: "100% tests passed, 0 tests failed out
  of 110") re-verified, and the range is additive.
- I4: HIP -fsyntax-only gfx1201 impossible on this machine (no ROCm/hipcc/clang); the plan's "where you
  can" qualifier stands; the real hipcc is owed to a ROCm host (REPORT:128-129). The nvcc 13.1 sm_75
  -Wall -Wextra 0/0 record stands: no device source changed since (fe4303858 touched moe.hpp, which
  moe_gpu.cu does not include - verified: it includes moe_gpu.cuh + moe_types.hpp only), and the
  658,432 B object is still present (scratch/n0-7/moe_gpu_sm75_w.o).
- I5: IQ3_S has no golden on this machine; the decode was hand-verified against both authorities in the
  first review (llama.cpp's dequantize_row_iq3_s and DS4's ds4_iq.cu:311-324); the card-validation
  obligation stands (REPORT:124-127).

## What was re-run and re-verified first-hand at this HEAD

Tests, one at a time, CPU-only (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp), logs
scratch/n0-7-rereview3/:

- Build of both test targets in scratch/build-n0-7 (incremental, the parity TU rebuilt after the
  fe4303858 moe.hpp change): 0 warnings, 0 errors (build.log).
- Fixture sha256 check (tools/nemochonk/goldens.py check): rc=0 (fixtures.log).
- nemochonk_moe_parity_test: 11476 checks, 0 failed (parity.log) - the report's exact figure; both
  layouts, trunk blocks 2/3/5 + MTP block 7 rebuilt from mtp_x + mixer_out-7, every seam vs ref.* and
  llama.*, picks exact vs ref.moe_ids_own + llama.ffn_moe_topk, both bias spaces, the synthetic F32
  wiring.
- nemochonk_moe_fake_test: 73 checks, 0 failed (fake.log) - the report's exact figure; the plan's sizes
  recomputed independently, every upload read back byte for byte, download of seeded patterns, free.
- The N3 k == ne ASan/UBSan repro (above): clean guard throw, no overrun.

Checks:

- Feature OFF unchanged by construction: 0-line diffs over the full range in serve/, include/, src/,
  engines/ and tools/review_lint.py (`git diff --stat 16db01c3..HEAD -- serve/ include/ src/ engines/
  tools/review_lint.py` empty); the only non-family changes are .gitignore +1 (`!/models/nemochonk/`)
  and CMakeLists.txt +5 (add_subdirectory + comment); serve/qfn_engine.py untouched, no generator run
  owed; nothing outside the family links nemochonk_moe.
- No SAGUARO_* env knobs (CFG-2): grep over models/nemochonk/ + tools/nemochonk/ clean.
- No locks/threads/async on the host: the new code's only concurrency surface is the device kernels'
  threadIdx/__syncthreads (stream-ordered, caller's stream); tests are single-threaded - no stdout
  interleaving surface.
- No absolute paths outside the repo, no secrets: grep over models/nemochonk/ + tools/nemochonk/*.py
  clean.
- D-043 clean: src/ carries no nemochonk/qwen4moe path; provenance is the tree's MIT ggml (ggml-common.h
  byte-identical to the pinned copy, per the prior reviews' diff -q) + the repo's own DS4/ref code.
- No test weakened or inverted: the delta since the second review touches no test file; both test files
  are pure additions over the base; no assertion removed anywhere in the range.
- Commit hygiene: fe4303858 touches models/nemochonk/moe/moe.hpp only; e2e0424d8 touches FIX-REPORT.md
  only; named paths, plain messages, no attribution lines, no trailers, no upstream.
- The FIX-REPORT's claims spot-checked: the 15/15 guard log, the 110/110 ctest log, the k == ne
  throw log (scratch/n0-7-fixrun2-kne.log - matches my own repro's output), the 658,432 B nvcc object.

## Plan conformance

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | Read ref/PLAN-nemochonk.md section 7 row N0.7 + sections 3-6 + DECISIONS-ken (PLAN:3-4) | done - the job row's components (router sigmoid/score-space bias/top-10/x 3.16, latent down/up + norm, MXFP4 up/down with the relu^2 clamp, grouped over rows, shared expert) are all built (`2e63010e2`, `4f57dad55`) |
| 2 | LICENCE D-043: MIT sources only; never read/copy Maya's nemochonk/qwen4moe (PLAN:7-9) | done - re-verified at this HEAD (no forbidden path in src/; provenance the tree's MIT ggml + the repo's own DS4/ref code; no PR #35025/#35052 source in the tree) |
| 3 | Support the published GGUFs as offered, no requantizing (PLAN:10): MXFP4 experts + Q8_0/BF16 dense per the MANAGER NOTE (PLAN:19-22), IQ2_M | missing - IQ2_M deferred (REPORT:92-109; FIX-REPORT F1), the sole FIX-FIRST driver; MXFP4 + Q8_0 + BF16 + F32/F16 + IQ3_S done, no requantizing anywhere |
| 4 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done - `2e63010e2` (parity) + `4f57dad55` (fake); CPU-only re-verified at this review (CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi, no GPU binary) |
| 5 | CUDA sources compile (nvcc sm_75); HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done (CUDA) / disclosed (HIP) - the nvcc 13.1 sm_75 -Wall -Wextra 0/0 record stands (no device source changed since; the 658,432 B object present); HIP impossible here (no ROCm/hipcc/clang), the real hipcc owed to a ROCm host (REPORT:128-129) |
| 6 | Code under the family's library location; one CMake target; tests in ctest (PLAN:14-15) | done - models/nemochonk/moe/, one STATIC target nemochonk_moe, both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk (models/nemochonk/CMakeLists.txt) |
| 7 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done - grep clean at this HEAD |
| 8 | Minimal comments (PLAN:15) | done - dense but substantive (provenance, numerics policy, guards); house style |
| 9 | REPORT: what was built, tests run with results, what the card checks must prove (PLAN:16) | done - `dcc98f38d`; all three present; every figure re-verified at this HEAD (11476/0, 73/0, the 110/110 log, the nvcc record) |
| 10 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done - named paths on all commits incl. the fix-runs'; author Ken Sanislo; trailers empty; no upstream |
| 11 | Commit after each numbered step (brief) | done - `2e63010e2` (step 1), `4f57dad55` (step 2), `dcc98f38d` (report), one commit per fix (`803e99274`, `743ab25d2`, `f444f7398`, `fe4303858`, `e2e0424d8`) |
| 12 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth (PLAN:19-22) | done - the library's primary path is MXFP4 experts + Q8_0 dense; the card checks name both files (REPORT:113-117) |
| 13 | NC BAR: the card-check obligations enumerated (PLAN:24-27) | done (as obligations) - REPORT:111-132 lists all six (real-weight parity at the bar with the near-tie rule, device-vs-CPU bit parity, the 16.0 clamp that is not a GGUF key, IQ3_S without a golden, HIP on a ROCm host, router bias space); the card work itself is later, listed below |

12 of 13 done; row 3 missing (IQ2_M deferred, handed back to the manager by the FIX-REPORT) - the sole
FIX-FIRST driver, and the fix needs no coder code today (format facts or a plan amendment). The
FIX-REPORT's disposition matches this review's scope, and the N2/N3 guards now make the CPU path refuse
IQ2_M - and a k == ne loader backstop - with a clear throw.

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
house pattern); no code edited; scratch artifacts and logs under scratch/n0-7-rereview3/ only; no GPU
test, engine or nvidia-smi run (the ASan repro is a host binary; the nvcc record is a build-only
record from the coder's run, re-checked as a file); no path outside the worktree read, listed or
written; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions
asked - every step of the plan carried through to this report; no Co-Authored-By / Claude-Session /
Assisted-by lines.