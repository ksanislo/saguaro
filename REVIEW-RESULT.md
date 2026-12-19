VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n0-7 (NemoChonk N0.7: the MoE library - router, latent MoE, grouped experts, shared expert)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD`. The range's first
half (through `02cc38626`) is the n0-1 work already reviewed three times and passed at MERGE-WITH-NITS;
this review's subject is the nc-n0-7 commits on top: `ed209c7a4` (step 0, merge of
saguaro/q1-nc-n0-1 - the N0.1 dependency the N0.7 row names) -> `2e63010e2` (step 1, the CPU core +
the parity test) -> `4f57dad55` (step 2, the device path + the fake-backend test) -> `dcc98f38d`
(the report). That is 10 files, +1975/-0 over `02cc38626`: all of it new under models/nemochonk
(moe/ five files, tests/ two files, CMakeLists +27) plus REPORT-nc-n0-7.md. Reviewed against
PLAN-nc-n0-7.md, REPORT-nc-n0-7.md and the refs the plan names (ref/PLAN-nemochonk.md section 7 row
N0.7 at :318, sections 3-6, ref/DECISIONS-ken-nemochonk.md). Author Ken Sanislo on all four; git
trailers empty; no upstream (no push); tree clean at review time.

## Verdict

FIX-FIRST on one binding item: the IQ2_M expert variant. PLAN-nc-n0-7.md:10 binds "support the
published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense quants) as offered", and the job row
it points at (ref/PLAN-nemochonk.md:318, N0.7) requires "IQ3_S / IQ2_M variants"; DECISIONS-ken
Q8/Q12/Q14 keep IQ2_M in the supported set ("never refused"). The coder built IQ3_S but deferred
IQ2_M (REPORT:92-109) - and per the brief's binding clause a required item "deferred" by the coder is
FIX-FIRST whatever the reason given. The deferral's evidence is sound and I re-verified every leg
(F1 below), and the MANAGER NOTE (PLAN:19-22) corrects the dense-quant assumption but never drops
IQ2_M, so nothing supersedes the item; the fix is the manager's - supply the IQ2_M format facts or
amend the row - no code change is possible in-worktree today. Everything else is mergeable: no
correctness bug found (the encodings and the CPU/device arithmetic re-verified bit-for-bit against
the pinned llama.cpp and DS4's card-proven code, detail below), both plan-named test modules re-run
green at this HEAD with the report's exact numbers, feature OFF unchanged by construction, no test
weakened, D-043 and CFG-2 clean. Two nits (N1 a comment that overstates the ARM quantizer - the same
family as n0-1's N1; N2 the CPU core lacks the device path's geometry guards) and five INFOs.

## Findings by severity

**F1 (FIX-FIRST driver, disposition the manager's): IQ2_M deferred - a required item of the job.**
Required by PLAN-nc-n0-7.md:10 and by the N0.7 row (ref/PLAN-nemochonk.md:318: "IQ3_S / IQ2_M
variants"); the MANAGER NOTE (PLAN-nc-n0-7.md:19-22) re-labels the dense quant (Q8_0 dense primary,
BF16 dense from unsloth) but says nothing about IQ2_M, and DECISIONS-ken-nemochonk.md Q8/Q12/Q14
still carry IQ2_M as a supported format (Paul's primary at <= 256K, the Mac's only option, "never
refused"). REPORT:92-109 defers it with four evidence points; I re-verified each first-hand:
(a) no GGML_TYPE_IQ2_M and no iq2m grid anywhere in the tree - third_party/ggml/ggml-common.h's
grids stop at iq2xxs/iq2xs/iq2s/iq3xxs/iq3s/iq4nl/iq1s (:560-1135) and
include/maya/artifact/gguf_reader.hpp's type list stops with them (:82-104, :189-193);
(b) the pinned llama.cpp (3cf03257f, the FetchContent tag at CMakeLists.txt:2541-2543, identical to
third_party/ggml/VERSION.txt) has LLAMA_FTYPE_MOSTLY_IQ2_M but it is a requantize recipe mapping to
GGML_TYPE_IQ2_S (ggml/src/llama-quant.cpp:879), not a storage type - same for the tree's schema
snapshots ("[IQ2_M] iq2_s"); (c) bad7d784f (the strata-llama vendor the report names) is NOT an
ancestor of HEAD (git merge-base verified); (d) the only IQ2_M trace in the tree is the comment at
include/maya/kernels/glmd_batch.hpp:95. So the block layout (size, grid, scale format) is genuinely
unknowable inside the worktree, and guessing it would violate the parity mandate - the deferral is
honest, and the design hook is open (type_supported refuses IQ2_M with a clear error,
moe/moe_types.hpp:27-29; the add-path is scoped at REPORT:106-108: one grid + one decode + one case
each in row_bytes/wdot32 on both paths). Note the plan's own tension for the manager to settle:
ref/PLAN-nemochonk.md:115 asserts the files carry "standard GGUF tensor types (MXFP4, BF16, IQ3_S,
IQ2_M, Q8_0)" but no IQ2_M storage type exists in this tree's ggml or the pinned llama.cpp - either
the type comes from PRs #35025/#35052 (allowed MIT sources, PLAN:7-8) or the plan's assertion is
wrong. Fix options, all manager actions: (i) a header read of whichever published file actually
carries IQ2_M (ggml-org's, 37.04 GB per ref/PLAN-nemochonk.md:145) or a pinned llama.cpp/PR source
that defines GGML_TYPE_IQ2_M + grid - then the coder implements the variant; (ii) a Ken amendment
dropping IQ2_M from N0.7 (and from PLAN:10's list). Until one lands, the verdict stays FIX-FIRST.

**N1 (nit, code comment): moe/moe.hpp:94 says "x86 AVX / ARM NEON: id = 127/amax, ties to even" -
only x86 does.** The code itself is right for the goldens' path: x86 computes `d = maxScalar/127`,
`id = 127/maxScalar`, rounds `_MM_ROUND_NEAREST` (ties to even) - pinned
ggml/src/ggml-cpu/arch/x86/quants.c:331-346, exactly what q8_0_quant (moe.hpp:98-106) implements
(`std::nearbyint` under the default FE_TONEAREST = ties-to-even). But this tree's NEON path computes
`d = amax/127` then `id = 1.0f/d` (arch/arm/quants.c:63-64) - the reciprocal of the fp32 scale,
which can differ from `127/amax` by 1 ulp. Same family as n0-1's N1 (gguf.py:225, fixture.hpp:88):
no effect on the x86 goldens or the NC BAR's own wording, but on an ARM host this core could
disagree with llama.cpp by a 1-ulp id and flip a q8_0 tie. Comment-only fix; worth doing before any
N0 job runs on ARM. (The device mirror q8_block_d, moe_gpu.cu:46-55, matches x86 too.)

**N2 (nit, robustness): the CPU core has no geometry guards; the device path does.** moe_gpu_run
rejects past-the-kernel geometry up front (moe_gpu.cu:416-428: k <= 16, contractions % 32, IQ3_S %
256, unsupported dense types, F32/BF16 experts), but moe_forward (moe.hpp:377-433) trusts its
caller: a malformed IQ3_S layer whose contraction is not a multiple of 256 would silently compute
truncated row strides through row_bytes' integer division (moe_types.hpp:37-39, used at
moe.hpp:412-413). No supported geometry is affected (tiny 64/96 and nano 768/4096 are all
multiples; the device refuses IQ3_S otherwise), and the N0.2 loader is the natural enforcement
point - but copying the device's four checks into moe_forward (or an assert) is cheap and would keep
the CPU reference from silently mis-reading a bad Layer.

**INFO:**

- **I1. The device router skips the margin seam** (the near-tie diagnostic): moe_buffers.cpp:141
  zero-fills it on download with the comment "stays with the CPU core". Fine for N0 (the card checks
  use the CPU core's margins), just know the device MoeResult.margin is never populated by
  moe_gpu_run.
- **I2. The experts' work-list order is nondeterministic** (atomicAdd on the cursor,
  moe_gpu.cu:284) - harmless by construction: each (t, j) item writes its own distinct slot
  (a/slots keyed by (t*k+j), moe_gpu.cu:334, :349) and acc_norm_kernel sums in j order
  (moe_gpu.cu:370-376), so the seams are deterministic; verified by reading, and the device-vs-CPU
  card check (REPORT:118-121) will confirm on card.
- **I3. Full ctest (110) not re-run at this review** - only the two plan-named modules plus their
  fixture setup (below), per the review instruction to run only the plan-named test modules. The
  diff is additive under models/nemochonk (root CMakeLists untouched in this range; nothing outside
  the family links nemochonk_moe), the n0-1 review ran the full suite green at 02cc38626, and the
  coder's scratch/n0-7/ctest-final.log confirms "100% tests passed, 0 tests failed out of 110"
  (log verified present). tools/check_env_ban.py likewise not re-run (not a test module); CFG-2
  verified directly by grep over the new code (clean).
- **I4. HIP -fsyntax-only not run: this machine has no ROCm, no hipcc, no clang** (verified: no
  hipcc/clang/clang++ in PATH, no /opt/rocm) - the plan's "where you can" (PLAN:13) is not "can"
  here, and REPORT:80-90 discloses exactly that. The three substitute legs re-verified first-hand:
  (a) every cuda* runtime name the new code uses (cudaMalloc/cudaFree/cudaMemcpyAsync/
  cudaStreamSynchronize/cudaGetLastError/cudaGetErrorString/cudaMemcpyKind/HostToDevice/
  DeviceToHost/cudaStream_t/cudaSuccess/cudaError*) exists in include/maya/hip_compat/cuda_runtime.h;
  (b) the half/bit intrinsics (__float2half_rn, __half2float, __ushort_as_half, __uint_as_float,
  __float_as_uint, __float2int_rn) come from the shim's cuda_fp16.h -> <hip/hip_fp16.h> and are the
  same ones src/hy4/ds4/ds4_iq.cu and src/mm3/* already compile under on ROCm hosts; (c) the
  GGML_COMMON_DECL_CUDA/IMPL_CUDA convention matches ds4_iq.cu:47-48 (proven under the shim), and
  ggml-common.h's IMPL_CUDA branch is shared with IMPL_HIP (:490). The real hipcc gfx1201 check is
  owed to a ROCm host (REPORT card-check item 5).
- **I5. IQ3_S has no golden** (ref.py does not decode IQ3_S; no published file listed carries it) -
  so the decode was verified by hand against both authorities instead (below), and the report owes a
  card validation if a community file ever carries IQ3_S (REPORT:124-127). Accepted: the code is a
  line-for-line transcription of DS4's card-proven branch (verified).

## What was re-verified first-hand at this HEAD

Tests re-run one at a time, CPU-only (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; logs under
scratch/n0-7-review-*): fresh configure (scratch/build-review-n07, Release, MAYA_BUILD_TESTS=ON,
ggml commit 3cf03257f) + build of both test targets: 0 warnings, 0 errors. Fixture setup
(`goldens.py check`, sha256-pinned): rc=0. **nemochonk_moe_parity_test: 11476 checks, 0 failed** -
the report's exact figure; both layouts, trunk blocks 2/3/5 fed ref.ffn_inp/ref.shortcut, MTP block 7
rebuilt from ref.mtp.mtp_x + mixer_out-7 with the two rms norms, every seam vs ref.* and
llama.*, picks exact vs ref.moe_ids_own and llama.ffn_moe_topk, encodings cross-checked vs
nemochonk/ref, row_bytes vs sizeof(block_*), ties-to-even + tiny-amax + idempotence, both bias spaces
+ the naive f64 wiring. **nemochonk_moe_fake_test: 73 checks, 0 failed** - the report's figure; the
plan's sizes recomputed independently, alloc, every upload read back byte for byte, download of
seeded patterns, free. **nvcc 13.1 `-arch=sm_75 -std=c++17 -Wall,-Wextra`: 0 warnings, 0 errors**,
object 658,432 bytes - identical to the report's moe_gpu_sm75_w.o. No GPU test was run (no CUDA/HIP
binaries, no engine, no nvidia-smi); the nvcc arm is a build only.

Encodings and arithmetic, against the pinned llama.cpp (3cf03257f) and the tree's own code:

- f32_to_bf16 (moe.hpp:40-45) == ggml_compute_fp32_to_bf16 (ggml-impl.h:623-635): NaN -> (u>>16)|64,
  else round-to-nearest-even; the test cross-checks 4096 values against nemochonk/ref
  (moe_parity_test.cpp:199-204).
- e8m0_half (moe.hpp:82-87) == ggml_e8m0_to_fp32_half (ggml-impl.h:489-506), all 256 values checked
  in the test (:205).
- q8_0_quant (moe.hpp:98-106): id = 127/amax (0 when amax == 0), nearbyint ties-to-even, f16 scale,
  d == 0 zeroes the block - matches x86 quantize_row_q8_0 (arch/x86/quants.c:331-346, the goldens'
  path) exactly; the ref-path difference (id = 1/d) and the NEON difference are N1's subject.
- MXFP4 decode (moe.hpp:220-228) == dequantize_row_mxfp4 (ggml-quants.c:569-589): block {uint8 e;
  uint8 qs[16]} (ggml-common.h:215-219), d = E8M0_TO_FP32_HALF(e), lo nibble -> j, hi -> j+16,
  kvalues_fp4 = the doubled E2M1 table (ggml-common.h:1126-1128).
- Q8_0 block {f16 d; int8 qs[32]} = 34 B; IQ3_S = 110 B with d@0, qs[64]@2, qh[8]@66, signs[32]@74,
  scales[4]@106 - row_bytes vs sizeof(block_*) asserted in the test (:163-165).
- IQ3_S decode (moe.hpp:181-199, 230-241) == llama.cpp dequantize_row_iq3_s (ggml-quants.c:2608-
  2650: the 9-bit grid index = qs byte | qh bit at the same shift, kmask_iq2xs = {1,2,4,8,16,32,64,
  128} so value 8l+m takes bit m of signs[l] - moe.hpp's (sg >> (4t+j)) & 1 is the same order, scale
  d*(1+2*nibble) per 32-sub-block, little-endian grid bytes) AND == DS4's ds4_iq.cu:311-324 (the
  w0/w1/h/s4 reads at qs+8*ib / b[66+ib] / b+74+4*ib, the i1/i2 bit packing, sgn4's "bit set means
  negative" per-value sign, the 1+2*nibble scale - a line-for-line match, confirmed).
- third_party/ggml/ggml-common.h is byte-identical to the pinned llama.cpp's copy (diff -q) - the
  tables the library reads (kvalues_fp4, iq3s_grid, kmask_iq2xs) are the goldens' tables.
- CPU/device arithmetic parity by construction: the exact-int 32-block dots are order-independent
  integer sums (max |dot| = 32*127*12 = 48,768, no overflow) and both paths accumulate in the same
  f32 order `acc += dot * (act_scale * ws)` (moe.hpp:301/334/363 vs moe_gpu.cu:144/330/347); the
  F32/F16/BF16 paths run the same f64 op order (moe.hpp:307-313 vs moe_gpu.cu:148-157, incl. the
  per-element BF16 activation rounding); the router's tie-break is "lower index wins" everywhere
  (CPU topk_row moe.hpp:147-161; device per-thread moe_gpu.cu:200, warp reduce :205-212, cross-warp
  :218-228 - one total order, so reduction shape cannot flip a pick); weights are the f64 sum -> f32
  divide -> scale with the 2^-14 clamp, identical (moe.hpp:165-176 vs moe_gpu.cu:242-249); rms is
  the f64 sequential sum then f32 inv (moe.hpp:139-144 vs moe_gpu.cu:378-385); the relu^2 tanh clamp
  matches (moe.hpp:129-133 vs moe_gpu.cu:38-42). The Q8_0 activation double-rounding (round_q8_0
  then q8_0_quant on the CPU, single q8_block_d on the device) is provably idempotent - the amax
  element always codes to +-127 and nearbyint recovers the codes (moe.hpp:96-97, asserted in the
  test :188-189) - so the two paths agree; the only residual is FMA contraction, which the NC BAR
  absorbs. Accumulation order matches too: ids sorted ascending on both (moe.hpp:160,
  moe_gpu.cu:232-240) makes the CPU's (e, t, j) expert loop (moe.hpp:411-421) sum in j order, the
  same order acc_norm_kernel runs (I2).
- moe_gpu_run: all eight launches on the caller's stream (moe_gpu.cu:431-479 - the default-stream
  defect the report says it caught pre-commit is indeed gone), cudaGetLastError checked
  (:481-483); shared-memory offsets are float-aligned because the guards make lat/fexp multiples of
  32; no divergent __syncthreads (the counts[e] == 0 early return is block-uniform, the
  q8_block_d loops are warp-uniform); the geometry guards (k <= 16 vs picks[16]/wv[16], IQ3_S % 256,
  F32/BF16 experts refused) all fire before any launch.
- moe_buffers: the plan's sizes match what the kernels read (expert-major up/down strides, (t,j)-keyed
  a/slots, the ne+1 work-list offsets); download syncs around the copies; the fake test's independent
  recompute agrees with moe_plan on every field (moe_fake_test.cpp:85-110).

Feature OFF unchanged by construction: the range is additive under models/nemochonk; without
MAYA_ENABLE_CUDA/HIP, moe_buffers.cpp compiles to an empty TU (moe_buffers.cpp:4, :162) and nothing
outside the family links nemochonk_moe; serve/, include/, src/, engines/ have 0-line diffs over the
full range, so the generated serve/qfn_engine.py is untouched (no generator run owed). No
locks/threads/async in the new code (grep clean); the tests are single-threaded with sequential
stdout; the device kernels are stream-ordered on the caller's stream - no stdout-interleaving
surface. No SAGUARO_* env knobs (CFG-2, grep clean over moe/ + the two tests). No paths outside the
repo and no secrets in the new code (grep clean; the report's /opt/llm golden paths are the plan's
own citation, PLAN:27). D-043 clean: src/ carries no nemochonk or qwen4moe directory, the new code
references nothing forbidden, and the provenance is the tree's third_party/ggml (llama.cpp MIT,
byte-identical to the pinned copy) + this repo's own DS4 code (the IQ3_S transcription verified
above) + the repo's own tools/nemochonk/ref. No test weakened: both test files are pure additions;
no existing test was touched in this range (fixture.hpp and ref_fixture_test.cpp are n0-1's,
unchanged); the pick seams are exact-vs-golden on the tiny fixtures, which is what the tiny margins
support - the near-tie rule the plan's NC BAR mandates is for the real-weight goldens and is owed at
the card checks (REPORT:113-117), not skippable here.

## Plan conformance

| # | Item (source) | Status |
|---|---------------|--------|
| 1 | Read ref/PLAN-nemochonk.md section 7 row N0.7 + sections 3-6 + DECISIONS-ken (PLAN:3-4) | done - the job row's components (router sigmoid/score-space bias/top-10/x 3.16, latent down/up + norm, MXFP4 up/down with the relu^2 clamp, grouped over rows, shared expert) are all built (2e63010e2, 4f57dad55); the report consumes the row's "Build from" (DS4 mx_dot/ds4_iq.cu reshaped, llama.cpp) |
| 2 | LICENCE D-043: MIT sources only; never read/copy Maya's nemochonk/qwen4moe (PLAN:7-9) | done - provenance verified: third_party/ggml (llama.cpp MIT, byte-identical to the pinned copy) + the repo's own DS4 (ds4_iq.cu:311-324 transcription verified line-for-line) + the repo's own tools/nemochonk/ref; no forbidden path in src/ or referenced by the new code |
| 3 | Support the published GGUFs as offered, no requantizing (PLAN:10): MXFP4 experts + Q8_0/BF16 dense per the MANAGER NOTE (PLAN:19-22), IQ2_M | missing - IQ2_M deferred (REPORT:92-109, F1 above); MXFP4 + Q8_0 + BF16 + F32/F16 + IQ3_S done, no requantizing anywhere |
| 4 | N0 = libraries with CPU parity tests + the fake backend; no runtime dependency, no GPU, no card time (PLAN:12) | done - 2e63010e2 (parity) + 4f57dad55 (fake); CPU-only re-verified at this review (CUDA_VISIBLE_DEVICES=, no engine, no nvidia-smi) |
| 5 | CUDA sources compile (nvcc sm_75); HIP -fsyntax-only gfx1201 where you can (PLAN:13) | done (CUDA) / disclosed (HIP) - nvcc 13.1 sm_75 -Wall -Wextra 0/0 re-run here (I4: no ROCm/hipcc/clang on this machine, so the "where you can" leg is impossible; symbol coverage + intrinsics convention + ggml-common.h convention re-verified against the tree; the real hipcc is owed to a ROCm host, REPORT:128-129) |
| 6 | Code under the family's library location; one CMake target; tests in ctest (PLAN:14-15) | done - models/nemochonk/moe/, one STATIC target nemochonk_moe (models/nemochonk/CMakeLists.txt:10-18), both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk (:32-45) |
| 7 | No SAGUARO_* env knobs (CFG-2) (PLAN:15) | done - grep clean over moe/ + the two tests |
| 8 | Minimal comments (PLAN:15) | done - dense but substantive (provenance, numerics policy, guards); house style, no decorative comments |
| 9 | REPORT: what was built, tests run with results, what the card checks must prove (PLAN:16) | done - dcc98f38d; all three present; every figure re-verified here (11476/0, 73/0, 110/110 log, nvcc 0/0 + 658 KB object) |
| 10 | Commit named paths only, plain message, no attribution lines, no push (PLAN:17) | done - 10 files in range, all named; author Ken Sanislo; trailers empty; no upstream |
| 11 | Commit after each numbered step (brief) | done - 2e63010e2 (step 1), 4f57dad55 (step 2), dcc98f38d (report) |
| 12 | MANAGER NOTE: Q8_0 dense is the primary real-weight path, BF16 dense from unsloth (PLAN:19-22) | done - the library's primary path is MXFP4 experts + Q8_0 dense; the card checks name both files (REPORT:113-117) |
| 13 | NC BAR: the card-check obligations enumerated (PLAN:24-27) | done (as obligations) - REPORT:111-132 lists all six (real-weight parity at the bar with the near-tie rule, device-vs-CPU bit parity, the 16.0 clamp that is not a GGUF key, IQ3_S without a golden, HIP on a ROCm host, router bias space); the card work itself is later, listed below |

12 of 13 done; row 3 missing (IQ2_M deferred) - the sole FIX-FIRST driver, and the fix needs no code
from the coder (a manager action: format facts or a plan amendment).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified;
the job adds no runtime/engine/spec surface; the plan's own CFG-2 and D-043 rules verified directly).

tools/review_lint.py: OK (run on this file after writing).

## GPU work owed to the manager (none run by this review)

1. The six card-check obligations at REPORT:111-132, all on-card and all later than this job:
   real-weight parity of the CPU core vs the /opt/llm nano goldens at the NC BAR (rel <= ~1.5e-2 per
   seam, picks under the near-tie rule, unexplained flips 0) on the ggml-org MXFP4 + Q8_0 dense file
   and unsloth UD-Q8_K_XL for BF16 dense; device-vs-CPU bit parity of moe_gpu_run's seams; the
   16.0 clamp that is not a GGUF key; IQ3_S decode validation if a community file carries it; the
   router bias space on the real files.
2. `hipcc -fsyntax-only` gfx1201 on a ROCm host, then the same parity seams on gfx1201
   (REPORT:128-129; impossible on this machine - verified, I4).
3. The IQ2_M format facts - F1's driver: a header read of whichever published file actually carries
   IQ2_M (ggml-org's, 37.04 GB per ref/PLAN-nemochonk.md:145), or a pinned llama.cpp / PR #35025 or
   #35052 source (both allowed MIT sources, PLAN:7-8) defining GGML_TYPE_IQ2_M + its grid - or a Ken
   amendment dropping IQ2_M from N0.7.
4. The community-release-named GGUF header read before N0.2 relies on the orig map (REPORT:150,
   n0-1's open item).

## Housekeeping

REVIEW-RESULT.md is the only file written and committed (replacing the n0-1 review's copy per the
house pattern); no code edited; build/tree artifacts and logs under scratch/ only
(scratch/build-review-n07, scratch/n0-7-review-*); no GPU test, engine or nvidia-smi run (the nvcc
arm is a compile only); no path outside the worktree read, listed or written; relative paths only;
no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked - every step of the
plan carried through to this report; no Co-Authored-By / Claude-Session / Assisted-by lines.