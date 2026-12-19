VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n0-7 eighth review (NemoChonk N0.7: the MoE library - router, latent MoE, grouped experts, shared expert)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` at `cc09ee04e`. This is the
eighth nc-n0-7 review: the first (af32ea678) passed the work commits `ed209c7a4` / `2e63010e2` / `4f57dad55`
+ the report `dcc98f38d` FIX-FIRST on F1 (the IQ2_M deferral); the second (5e331e9fb) kept FIX-FIRST on F1
after `803e99274` (N1) + `743ab25d2` (N2) + `f444f7398` and added N3; the third (01c0949e8) kept FIX-FIRST
after `fe4303858` (N3) + `e2e0424d8`; the fourth (74beadef2) after `c6c992311`; the fifth (28942e041) after
`df43c826e`; the sixth (3c286193f) after `75e943637`; the seventh (aed18d508) after `7a35d602c`. The delta
since the seventh review is exactly one commit: `cc09ee04e` (FIX-REPORT.md only, +113/-82 - documentation,
no code; `git diff --name-only aed18d508..HEAD` = FIX-REPORT.md, re-run this pass). The whole range: 31
commits, 30 files +5279/-199; the only Modified entries over the range are `.gitignore` (+1), `CMakeLists.txt`
(+5, the root add_subdirectory) and `REVIEW-RESULT.md` (this review's copy, replaced per the house pattern);
every other file is an Addition (name-status re-run) - both MoE test files and the n0-1 test/ref files are
pure additions, no test changed from answered to refused and no assertion weakened anywhere in the range.
Author Ken Sanislo on all 31 commits; 0 attribution trailer lines (the 10 case-insensitive word hits over the
range's messages are the review/fix commits' own "no Co-Authored-By / Claude-Session / Assisted-by lines"
prose, verified); no upstream on the branch (`git rev-parse @{u}` fatal: no upstream configured; remotes are
configured on the shared clone but this branch tracks none and nothing is pushed); tree clean at review time.
Reviewed against PLAN-nc-n0-7.md, REPORT-nc-n0-7.md, FIX-REPORT.md (cc09ee04e's copy) and the refs the plan
names: ref/PLAN-nemochonk.md's N0.7 row (:318, "IQ3_S / IQ2_M variants"), :61, :115, :145 and
ref/DECISIONS-ken-nemochonk.md Q8 (:21) / Q12 (:29) / Q14 (:33) - all re-read this pass; no amendment has
landed (both refs are untracked reference material, unchanged since the first review read them).

## Verdict

FIX-FIRST on the one binding item that is still open: the IQ2_M expert variant (F1). PLAN-nc-n0-7.md:10 binds
"support the published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", the N0.7 row
requires "IQ3_S / IQ2_M variants" (ref/PLAN-nemochonk.md:318), and DECISIONS-ken Q8/Q12/Q14 keep IQ2_M in the
supported set ("setup primary = ggml-org MXFP4, IQ2_M" Q8 :21; "never refused" Q12 :29; "32 GB = IQ2_M only,
supported with a warning" Q14 :33 - all re-read this pass). The MANAGER NOTE (PLAN:19-22) re-labels the dense
quant from the published headers but never drops IQ2_M, and the plan's own section 3 places an IQ2_M layout
among the published files (ref/PLAN-nemochonk.md:115, :145 - the ggml-org IQ2_M file, 37.04 GB, re-read this
pass). The coder deferred it (REPORT:92-109); the FIX-REPORT's F1 section (FIX-REPORT.md:23-126) hands it back
as a manager action; per the brief's binding clause a required item "deferred" by the coder is FIX-FIRST
whatever the reason given, so the verdict stays FIX-FIRST until the manager supplies the IQ2_M format facts (a
header read of the published file) or Ken amends the row. The deferral's evidence is honest, and I re-ran every
leg first-hand at this HEAD (F1 below). N1, N2 and N3 remain FIXED as verified (their sections below; the code
is unchanged since the fixes - the delta since the last code change, fe4303858, is documentation only).
Everything else in the range is mergeable - no new correctness finding in this pass. This is now the eighth
consecutive review whose sole blocker is F1, a manager action outside the coder's reach; the review records
that plainly so the manager can disposition it (header read or amendment) without another coder round-trip -
a further fix-run cannot change the verdict, because no code change in the worktree can implement IQ2_M.

## Findings by severity

### F1 (FIX-FIRST driver, unchanged) - IQ2_M deferred, a required item of the job

Required by PLAN:10, ref/PLAN-nemochonk.md:318 ("IQ3_S / IQ2_M variants") and DECISIONS-ken Q8/Q12/Q14; never
dropped by the MANAGER NOTE. Deferred by the coder (REPORT:92-109); handed back by the FIX-REPORT
(FIX-REPORT.md:117-126: a header read of whichever published file actually carries IQ2_M - the ggml-org file,
37.04 GB per ref/PLAN-nemochonk.md:145 - or a Ken amendment). Every leg re-verified first-hand at this HEAD,
all worktree-contained:

- No IQ2_M storage type or grid in the tree: `grep -ci "iq2m"` = 0 in third_party/ggml/ggml-common.h and 0 in
  include/maya/artifact/gguf_reader.hpp (re-run this pass); tools/nemochonk/gguf.py's TYPE_IDS (:15) and block
  tables (:20-21) stop at IQ3_S 21 / IQ2_S 22 / IQ4_XS 23 / IQ1_M 29 with no IQ2_M (re-read).
- The pinned checkout's full history defines no GGML_TYPE_IQ2_M in any commit (re-run this pass):
  scratch/build-n0-7/_deps/maya_llamacpp-src is at 3cf03257f219afbe7334045ff7c6a06ac68c627d (rev-parse re-run),
  the pin CMakeLists.txt names, its tree clean (`git status --short` = 0 lines), and `git log --all -S
  "GGML_TYPE_IQ2_M"` returns ZERO commits. So the "pinned llama.cpp source defining the type + grid" option
  cannot be satisfied from anything in the worktree - at the pin or at any commit it has ever held.
- The pinned llama.cpp carries LLAMA_FTYPE_MOSTLY_IQ2_M only as a requantize recipe (re-read this pass):
  include/llama.h:147 "= 29"; src/llama-quant.cpp:879 `case LLAMA_FTYPE_MOSTLY_IQ2_M:   return
  GGML_TYPE_IQ2_S;` (and :470/:499/:510-530 treat it as a source ftype mapping to IQ3_S / Q2_K for tensor
  roles). A ftype recipe, not a storage type. The FIX-REPORT's observation that a file quantized with this
  toolchain's IQ2_M ftype stores experts as IQ2_S is noted as a hypothesis for the header read only - its own
  text (FIX-REPORT.md:45-53) correctly refuses to code against it today (asserting the published file's tensor
  types without the read is the unverified guess the parity mandate forbids), and this review agrees with that
  call: a wrong guess would embed a silent mis-decode of real weights, worse than the loud refusal.
- PRs #35025 / #35052 cannot define the type (re-read this pass): ref/PLAN-nemochonk.md:61 records #35052 =
  MTP at merge 3ea58b12 and #35025 = the open GDP recurrent replay PR; neither is a quant-type PR.
- bad7d784f (the strata-llama vendor REPORT:101-103 names) is NOT an ancestor of HEAD (`git merge-base
  --is-ancestor` re-run this pass: rc=1, NOT-ANCESTOR).
- `git log --all -S "GGML_TYPE_IQ2_M"` over this repo's full history (re-run this pass) returns only the
  document commits (7a35d602c, 75e943637, df43c826e, 74beadef2, c6c992311, 01c0949e8, e2e0424d8, 5e331e9fb,
  f444f7398, af32ea678, dcc98f38d) - no code commit on any branch defines the type. (The self-reference class
  noted since the third review - the review/fix commits' own prose mentions - is immaterial; the pickaxe net
  change is zero for report-replacing commits, so the count does not grow with each round.)
- No published NemoChonk GGUF file exists in the worktree (`find models data -name "*.gguf"` re-run this
  pass: only the unrelated data/glm5-synth.gguf); the plan's files live under /opt/llm/models/... - outside
  this worktree, which this review (and the coder's fix runs) never leaves.
- third_party/ggml/ggml-common.h is byte-identical to the pinned copy (`diff -q` rc=0 re-run this pass, the
  pinned path being ggml/src/ggml-common.h), so the tables the library reads are the goldens'.
- The tree-wide IQ2_M catalog is complete and carries no format facts anywhere (`git grep -iln "iq2_m\|iq2m"`
  re-run this pass, 13 tracked files): the family's own deferral comments (moe.hpp:12-13, moe_types.hpp:4), the
  pre-existing sizing comment glmd_batch.hpp:95 ("IQ2_M ~ 2.75 bits", 0.34375 B/weight - re-read, a size
  figure, not a block layout / scale format / grid), the Qwen4 family's download-manifest names and prose
  (tools/qwen4/models.json, tools/qwen4_graft.py, tools/test_setup_qwen4.py, docs/MODELS.md, docs/SETUP.md,
  CHANGELOG.md:1060 - re-read, a different model's per-card-size row), the prose documents (REPORT-nc-n0-1.md:36
  re-read - the n0-1 report's "no IQ2_M/IQ3_S" decode-scope note; PLAN/REPORT/REVIEW/FIX-REPORT), and the two
  untracked refs (ref/PLAN-nemochonk.md, ref/DECISIONS-ken-nemochonk.md - prose: sizes, "IQ2_M-class experts"
  descriptors, the job row, the decisions; neither carries a block layout, size, scale format or grid). The
  FIX-REPORT's completion of the catalog with the two prose documents (the one cheap item the seventh review
  raised, FIX-REPORT.md:79-94) is accurate.

The hook stays open and refuses loudly on both paths, all re-read this pass: type_supported rejects IQ2_M
(moe_types.hpp:27-29), moe_forward's N2 guard throws "nemochonk moe: unsupported weight type"
(moe.hpp:391-394), moe_gpu_run's up_ok/down_ok admit only MXFP4 / IQ3_S / Q8_0 experts on the device
(moe_gpu.cu:423-426), and the N3 guard rejects the degenerate k >= ne geometry a corrupt header could present
at the loader's backstop (moe.hpp:387); the add-path is scoped at REPORT:106-108 (one grid + one decode + one
case each in row_bytes / wdot32, CPU and device) and needs no further facts once the header read names an
in-tree expert type. The plan's own tension stands (ref/PLAN-nemochonk.md:115 calls IQ2_M one of the files'
"standard GGUF tensor types"; no such type exists in this tree's ggml or the pinned llama.cpp's full history -
either the type comes from a source outside this worktree or the plan's assertion is wrong). Settling it is
the manager's call, not the coder's. No coder code change is possible in-worktree today; the fix is a manager
action.

### N1 - FIXED (803e99274), re-verified

The q8_0_quant comment (moe.hpp:95-100, re-read this pass) names llama.cpp's x86 path (arch/x86/quants.c:331-346)
as the goldens' rule - id = 127/amax, ties to even, f16 scale - and states the ARM NEON divergence
(id = 1.0f/(amax/127), a 1-ulp tie-flip risk on ARM hosts). The code matches the x86 path (moe.hpp:105:
d = f16(amax/127), id = 127/amax, nearbyint ties-to-even); the second review verified both pinned quants.c
paths line-for-line. No change since; nothing further owed.

### N2 - FIXED (743ab25d2), re-verified

moe_forward carries moe_gpu_run's geometry guards as throws (moe.hpp:387-396 vs moe_gpu.cu:416-428, both
re-read this pass): degenerate geometry, contractions % 32, type_supported over the weight types, IQ3_S % 256
- minus the two the CPU core does not share (k <= 16 is the kernel's picks[16] limit; F32/BF16 experts are the
CPU core's own), with the comment saying so (moe.hpp:383-386). The guard closes the silent-misread doors the
N2 commit names: q8_0_quant's % 32 read, row_bytes' truncating division, wval's BF16 default over a zero
stride (moe.hpp:258), topk_row's empty-vector write. No change since; nothing further owed.

### N3 - FIXED (fe4303858), re-verified

The guard rejects `k >= ne` (moe.hpp:387, re-read this pass) with the comment explaining the asymmetry
(moe.hpp:383-386): the margin seam (moe.hpp:418-420) reads an unselected k+1-th expert, so k < ne is
required; the device computes no margin (zero-filled on download, moe_buffers.cpp:141, INFO I1) and
deliberately keeps `k > ne` (moe_gpu.cu:416, re-read). With k >= ne rejected, k+1 <= ne keeps both the
partial_sort range (moe.hpp:419) and the srt[k] read (moe.hpp:420) in bounds for every admitted geometry. No
supported geometry is affected (nano top-10 of 512, tiny top-4 of 16). The device-side asymmetry remains
accepted: documented, justified, and the plan defines no stand-in margin semantics to mirror.

### INFO (carried from the prior reviews, no action)

- I1: the device router skips the margin seam (zero-filled on download, moe_buffers.cpp:141, re-read) -
  documented, fine for N0; the N3 guard comment records why the CPU is stricter.
- I2: the group kernel's work-list atomicAdd order is nondeterministic - harmless by construction (distinct
  (t,j) slots, j-order sum; the CPU core's (e,t,j) loop sums in ascending-expert = ascending-j order for each
  token, matching the device's acc_norm_kernel j-order accumulate).
- I3: the full ctest 110 was not re-run by this review - only the plan-named modules, per instruction; the
  coder's ctest-final.log (scratch/n0-7/ctest-final.log: "100% tests passed, 0 tests failed out of 110")
  stands, and the range is additive (nothing outside the family links nemochonk_moe).
- I4: HIP -fsyntax-only gfx1201 impossible on this machine (no ROCm/hipcc/clang); the plan's "where you can"
  qualifier stands; the real hipcc is owed to a ROCm host (REPORT:128-129).
- I5: IQ3_S has no golden on this machine; the decode was hand-verified against both authorities in the first
  review (llama.cpp's dequantize_row_iq3_s and DS4's ds4_iq.cu); the card-validation obligation stands
  (REPORT:124-127).

## What was re-run and re-verified first-hand at this HEAD

Tests, one at a time, CPU-only (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp), logs scratch/n0-7-review8/:

- Incremental build of both test targets (cmake --build scratch/build-n0-7 --target nemochonk_moe_parity_test
  nemochonk_moe_fake_test): "ninja: no work to do", rc=0, 0 warnings (build.log) - the binaries are current
  with this HEAD's code (the delta since the last code change is documentation only; the build is
  CPU-only, MAYA_ENABLE_CUDA/HIP = OFF in the cache).
- Fixture sha256 check (tools/nemochonk/goldens.py check --out scratch/build-n0-7/nemochonk-fixtures): rc=0,
  silent on success (fixtures.log) - the FIXTURES_SETUP step: regenerates the tiny GGUFs deterministically,
  verifies sha256 against the manifest, runs ref.py vs the committed llama.cpp seams within bar (CPU-only
  Python, no llama.cpp binary, no GPU).
- nemochonk_moe_parity_test: 11476 checks, 0 failed (parity.log, rc=0) - the report's and every prior
  review's exact figure; both layouts, trunk blocks 2/3/5 + MTP block 7 rebuilt from mtp_x + mixer_out-7,
  every seam vs ref.* and llama.*, picks exact vs ref.moe_ids_own + llama.ffn_moe_topk, both bias spaces,
  the synthetic F32 wiring.
- nemochonk_moe_fake_test: 73 checks, 0 failed (fake.log, rc=0) - the report's and every prior review's exact
  figure; the plan's sizes recomputed independently, every upload read back byte for byte, download of seeded
  patterns, free.
- nvcc 13.1.115 `-arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml -I include -c
  models/nemochonk/moe/moe_gpu.cu`: rc=0, 0 warnings, 0 errors, object 658,432 B (nvcc-sm75.log,
  moe_gpu_sm75.o) - the plan's binding "CUDA sources must compile (nvcc sm_75)" arm, re-run independently
  this pass (a build only; nothing run on a card). The record matches the report's and the prior reviews'.

Checks:

- Feature OFF unchanged by construction: 0-line diffs over the full range in serve/, include/, src/, engines/
  and tools/review_lint.py (`git diff --stat 16db01c3..HEAD -- serve/ include/ src/ engines/
  tools/review_lint.py` empty, re-run this pass); the only non-family changes are .gitignore +1 and
  CMakeLists.txt +5 (add_subdirectory + comment, the accepted n0-1 pattern); serve/qfn_engine.py untouched
  (0-line diff, re-run), no generator run owed.
- No SAGUARO_* env knobs (CFG-2): grep over models/nemochonk/moe/ + the two moe test files for SAGUARO_/getenv
  = 0 hits in every file (re-run this pass).
- No locks/threads/async on the host: same grep for std::mutex/std::thread/std::async/std::lock_guard/
  std::unique_lock/std::recursive_mutex = 0 hits in every file (re-run this pass); the only concurrency
  surface is the device kernels' threadIdx/__syncthreads (stream-ordered, the caller's stream); tests
  single-threaded - no nested acquire of a non-reentrant lock is possible (there are no host locks) and there
  is no stdout-interleaving surface.
- No absolute paths outside the repo, no secrets: grep over models/nemochonk/moe/ + the two moe test files for
  /opt/, /data/, /tmp/ = 0 hits in every file (re-run this pass; the /opt/llm strings in the reports are
  citations of where the goldens/model files live, never executed or read); a secret-pattern grep over the
  same files returns only the ML word "token" (moe_types.hpp:49 "experts per token", moe_parity_test.cpp:96
  g.tokens()) - no keys, no credentials.
- D-043 clean: src/nemochonk, tests/nemochonk and src/qwen4moe are absent from the tree and from the base
  (`ls` + `git ls-tree 16db01c3` re-run this pass); tools/nemochonk/ is this repo's own directory (absent
  from the base, present in HEAD - re-run); the provenance is the tree's MIT ggml (ggml-common.h
  byte-identical to the pinned copy, diff -q re-run) + the repo's own DS4 code (src/hy4/ds4/ds4_iq.cu,
  src/ds4/ds4_iq.cu, src/ds4/ds4_gguf.cu present - re-run) + the repo's own tools/nemochonk/ref.py.
- No test weakened or inverted: no test file is a Modification over the range (the only M entries are
  .gitignore, CMakeLists.txt, REVIEW-RESULT.md - name-status re-run); no commit since the n0-1 review
  (02cc38626) touched any n0-1 test/ref file (fixture.hpp, ref_fixture_test.cpp, test_fixtures.py, ref.py,
  tiny.py, gguf.py - `git log 02cc38626..HEAD -- <those paths>` empty, re-run); the n0-7 code commits touched
  only family files (2e63010e2, 4f57dad55 name-only re-run) and the three nit fixes touched only moe.hpp.
- Commit hygiene: cc09ee04e touches FIX-REPORT.md only; named paths on every commit in the range, plain
  messages, author Ken Sanislo on all 31, 0 attribution trailer lines, no upstream on the branch.
- The FIX-REPORT's claims spot-checked first-hand: every F1 evidence leg (above), the N1/N2/N3 code states
  (re-read), the test figures (re-run), the "no published NemoChonk GGUF in the worktree" claim (re-run), the
  moe_gpu.cu guard lines + up_ok/down_ok (re-read), the moe_buffers.cpp:141 margin zero-fill (re-read), the
  pinned checkout's HEAD + clean tree + history search, the nvcc record (re-run), the ref citations
  (PLAN-nemochonk.md:61/:115/:145/:318, DECISIONS-ken :21/:29/:33 - all re-read), the completed tree-wide
  catalog, and the documentation-only delta - all accurate. No new finding this pass.

## Plan conformance

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | Read ref/PLAN-nemochonk.md section 7 row N0.7 + sections 3-6 + DECISIONS-ken (PLAN:3-4) | done - the job row's components (router sigmoid/score-space bias/top-10/x 3.16, latent down/up + norm, MXFP4 up/down with the relu^2 clamp, grouped over rows, shared expert) are all built (`2e63010e2`, `4f57dad55`) |
| 2 | LICENCE D-043: MIT sources only; never read/copy Maya's nemochonk/qwen4moe (PLAN:7-9) | done - re-verified at this HEAD (no forbidden path in the tree or the base; provenance the tree's MIT ggml, byte-identical to the pinned copy + the repo's own DS4/ref code; no PR #35025/#35052 source in the tree) |
| 3 | Support the published GGUFs as offered, no requantizing (PLAN:10): MXFP4 experts + Q8_0/BF16 dense per the MANAGER NOTE (PLAN:19-22), IQ2_M | missing - IQ2_M deferred (REPORT:92-109; FIX-REPORT.md:23-126), the sole FIX-FIRST driver; MXFP4 + Q8_0 + BF16 + F32/F16 + IQ3_S done, no requantizing anywhere |
| 4 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done - `2e63010e2` (parity) + `4f57dad55` (fake); CPU-only re-verified at this review (CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi, no GPU binary run) |
| 5 | CUDA sources compile (nvcc sm_75); HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done (CUDA) / disclosed (HIP) - nvcc 13.1 sm_75 -Wall -Wextra 0/0 re-run independently this pass (658,432 B object); HIP impossible here (no ROCm/hipcc/clang), the real hipcc owed to a ROCm host (REPORT:128-129) |
| 6 | Code under the family's library location; one CMake target; tests in ctest (PLAN:14-15) | done - models/nemochonk/moe/, one STATIC target nemochonk_moe, both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk (models/nemochonk/CMakeLists.txt, re-read) |
| 7 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done - grep clean at this HEAD |
| 8 | Minimal comments (PLAN:15) | done - dense but substantive (provenance, numerics policy, guards); house style |
| 9 | REPORT: what was built, tests run with results, what the card checks must prove (PLAN:16) | done - `dcc98f38d`; all three present; every figure re-verified at this HEAD (11476/0, 73/0, the 110/110 log, the nvcc record) |
| 10 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done - named paths on all commits incl. the fix-runs'; author Ken Sanislo on all 31; 0 attribution trailer lines; no upstream |
| 11 | Commit after each numbered step (brief) | done - `2e63010e2` (step 1), `4f57dad55` (step 2), `dcc98f38d` (report), one commit per fix (`803e99274`, `743ab25d2`, `f444f7398`, `fe4303858`, `e2e0424d8`, `c6c992311`, `df43c826e`, `75e943637`, `7a35d602c`, `cc09ee04e`) |
| 12 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth (PLAN:19-22) | done - the library's primary path is MXFP4 experts + Q8_0 dense; the card checks name both files (REPORT:113-117) |
| 13 | NC BAR: the card-check obligations enumerated (PLAN:24-27) | done (as obligations) - REPORT:111-132 lists all six (real-weight parity at the bar with the near-tie rule, device-vs-CPU bit parity, the 16.0 clamp that is not a GGUF key, IQ3_S without a golden, HIP on a ROCm host, router bias space); the card work itself is later, listed below |

12 of 13 done; row 3 missing (IQ2_M deferred, handed back to the manager by the FIX-REPORT) - the sole
FIX-FIRST driver, and the fix needs no coder code today (a header read of the published file, or a plan
amendment). The FIX-REPORT's disposition matches this review's scope, and the N2/N3 guards make the CPU path
refuse IQ2_M - and the degenerate k >= ne geometry - with a clear throw.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - re-verified; the job
adds no runtime/engine/spec surface - it is a library under models/nemochonk with CPU tests; the plan's own
CFG-2 and D-043 rules verified directly).

tools/review_lint.py: OK (run on this file after writing, rc=0).

## GPU work owed to the manager (none run by this review)

1. The six card-check obligations at REPORT:111-132, all on-card and all later than this job: real-weight
   parity of the CPU core vs the /opt/llm nano goldens at the NC BAR (rel <= ~1.5e-2 per seam, picks under the
   near-tie rule, unexplained flips 0) on the ggml-org MXFP4 + Q8_0 dense file and unsloth UD-Q8_K_XL for BF16
   dense; device-vs-CPU bit parity of moe_gpu_run's seams; the 16.0 clamp that is not a GGUF key; IQ3_S decode
   validation if a community file carries it; the router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201 (REPORT:128-129;
   impossible on this machine - verified, I4).
3. The IQ2_M format facts - F1's driver: a header read of whichever published file actually carries IQ2_M (the
   box action; the ggml-org file, 37.04 GB per ref/PLAN-nemochonk.md:145 - if its experts turn out to be an
   in-tree type such as IQ2_S, the coder implements that variant along the scoped add-path with no further
   facts needed), or a Ken amendment dropping IQ2_M from N0.7 and PLAN:10's list. The in-worktree source
   options are closed (F1's legs: the pinned checkout's full history has no commit defining GGML_TYPE_IQ2_M;
   #35025/#35052 are the GDP-replay / MTP PRs; the tree-wide catalog carries no format facts). Until one
   lands, the verdict stays FIX-FIRST.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:149-150, n0-1's
   open item).

## Housekeeping

REVIEW-RESULT.md is the only file written and committed (replacing the prior review's copy per the house
pattern); no code edited; scratch artifacts and logs under scratch/n0-7-review8/ only; no GPU test, engine or
nvidia-smi run (the nvcc arm is a build only); no path outside the worktree read, listed or written (the
pinned llama.cpp reads and its history searches went through the existing FetchContent checkout under
scratch/build-n0-7/_deps, inside the worktree); relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked - every step of the plan carried through to this report; no
Co-Authored-By / Claude-Session / Assisted-by lines.