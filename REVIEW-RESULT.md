VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-7 (NemoChonk N0.7: the MoE library), ninth review, at 69423aa1a

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (38 commits, 34 files
+5734/-201, all by Ken Sanislo, 0 attribution trailers, no upstream, clean tree) against
PLAN-nc-n0-7.md including the MANAGER AMENDMENT (12-19, 64dab8bca), REPORT-nc-n0-7.md, FIX-REPORT.md and
the refs the plan names. The delta since the eighth review (ff62cbbd5, FIX-FIRST on the IQ2_M deferral):
the manager amendment 64dab8bca (+ ref-q2k-header.txt), the coder's Q2_K expert variant d57060b5b, the
tenth run's two self-found defects and their fix 9f86a67fb (Q2_K/IQ3_S on ggml's Q8_K activations - the
wrong-activation-rule defect D1 - and the library's CUDA/HIP CMake include path - D2), the two fix reports
and the coder's self-review 69423aa1a. The self-review (VERDICT: MERGE-WITH-NITS, written by the same agent
that wrote the fix) does not replace this independent review - and it does not pass the house review lint
(`python3 tools/review_lint.py` on it: FAIL, no "rules checked" line, rc=1). This review re-verified every
load-bearing claim first-hand and re-ran the plan-named test modules; the verdict below is my own.

## The amendment's ask, verified first-hand against the pinned llama.cpp (3cf03257f)

The amendment (PLAN:30-36) resolves the eight-review FIX-FIRST: no IQ2_M file is published; the Q2_K
expert variant (ggml-org's 44.22 GB small file, ref-q2k-header.txt: experts 28 MXFP4 + 28 Q2_K mixed per
layer) is to be implemented in this job; IQ2_XXS/IQ3_XXS are a follow-up. It is implemented
(d57060b5b + 9f86a67fb) and I verified it against the pinned sources, not against the report:

- The dispatch table (ggml-cpu.c:287-292, 299-302, 356-359): MXFP4 and Q8_0 take Q8_0 activations, Q2_K
  and IQ3_S take Q8_K (ggml_vec_dot_q2_K_q8_K / ggml_vec_dot_iq3_s_q8_K). The library's act_q8_K set
  (moe.hpp:38) is exactly {Q2_K, IQ3_S} - right. d57060b5b's original Q8_0 rule for these two was wrong
  (the tenth run's D1) and 9f86a67fb fixed it on both paths; ref.py's round_act (ref.py:56-69) had the
  same error and is fixed too - its routing matches the dispatch table type for type (Q4_0/Q5_0/IQ4_NL/
  MXFP4/Q8_0 -> Q8_0; the *_K and IQ* -> Q8_K; Q4_1/Q5_1 refused because ggml gives them Q8_1, which is
  not implemented - ggml-cpu.c:245-249/256-260; TQ1_0/TQ2_0/Q1_0/Q2_0 refused as unimplemented).
- The Q2_K decode (moe.hpp:297-308) is ggml's dequantize_row_q2_K (ggml-quants.c:961-990): 84-byte block,
  scales[16] at 0, qs[64] at 16, f16 d at 80, f16 dmin at 82 (block_q2_K, ggml-common.h:298-309); I
  re-derived the index formula (scale v>>4; qs byte 32*(v>>7) + 16*((v>>4)&1) + (v&15); shift 2*((v>>5)&3))
  against the pinned loops - it matches, including the two-128-pass / 4-scale / 2-half walk. The known-
  answer block (parity test kQ2kBlk, d = 0.25 / dmin = 0.125, 16 positions spanning the index space) is
  corroborated non-circularly by the ggml test's memcmp against ggml's own to_float on ggml-quantized
  weights (64 rows per type, bit-exact).
- The Q2_K row dot (moe.hpp:360-382) is ggml-cpu's ggml_vec_dot_q2_K_q8_K_generic (quants.c:565-613) step
  for step: summs over the 16 min-nibbles x the 16-value activation sums, dall = ad*d, dmin = ad*dmin,
  isum in the (pass, j, half) order with the scale nibble per 16-value group, one f32 step per 256 block
  (dall*isum - dmin*summs). The int ranges are safe (|isum| <= ~1.5e6, |summs| <= ~4.9e5). The IQ3_S row
  (moe.hpp:383-394) matches ggml_vec_dot_iq3_s_q8_K_generic (quants.c:1094-1151): d = d_w*d_a, the
  2*nibble+1 sub-block scales, the signed grid codes, the same term order; integer-exact so order cannot
  bite.
- The Q8_K activation rule (moe.hpp:126-154) is quantize_row_q8_K_ref (ggml-quants.c:2768-2805): first
  largest |x| (strict >) sets the signed max, iscale = -127/max, code = min(127, nearest_int(iscale*x)),
  d = 1/iscale, all-zero block -> d 0 and zero codes. nearest_int (moe.hpp:126-131) is ggml's magic-number
  round-to-even, equal to __float2int_rn on the device for the reachable range. The device mirror
  q8k_block_d (moe_gpu.cu:63-95) reduces the first-max rule correctly across lanes: per-lane first max,
  then a shfl butterfly that takes the smaller index on equal amax - the global first-max index, which is
  ggml's rule; the am == 0 branch matches ggml's !amax branch; the MIN(127, v) cap matches.
- The device path mirrors the CPU core operation for operation (wblock256_d moe_gpu.cu:151-188, same loop
  order; qrow_dot_d :191-200; the expert kernel's up and down each quantise with their own type's rule,
  :412/:422, so the Q2_K file's mixed per-layer types work; the 4x4 up x down dispatch :490-497 + :541-544
  admits all 16 pairs). The Q2_K/IQ3_S contraction guards (% 256) are on moe_forward (moe.hpp:485-488, all
  seven tensors checked against their own contraction) and moe_gpu_run (moe_gpu.cu:515-517) alike.
- Q8_0 / MXFP4 (the goldens' types) are untouched: q8_0_quant (moe.hpp:107-115) and wblock32 unchanged,
  the golden seams dump byte-identical before/after (scratch/n0-7-fixrun10/seams-{old,new}.bin, cmp clean
  - I re-ran the cmp), and the parity test's 11514 checks include every tiny-golden seam.
- QFN carries no Q2_K kernel to reuse (engines/qfn/src/kernels/cuda/iq_kernels.cu:896-899: "Q2_K 10 and
  Q3_K 11 are in no format list - this tree has no expert or dense GEMV kernel for them"), so the
  amendment's "reuse ... where it exists" condition is honestly absent and the code is the tree's MIT
  ggml rows + the family's own mirrors (D-043 clean).
- The type ids and block sizes match the pinned ggml.h (Q2_K = 10, ggml.h:400) and ggml-common.h
  (static_assert 84 B / 256 values); row_bytes (moe_types.hpp:45), the fixture's row_bytes (fixture.hpp:137)
  and row_bytes_d (moe_gpu.cu:118-124) all take it.
- ref.py's Model.moe (ref.py:310-319) routes the expert up input and down input through round_act with
  each tensor's own type, so a real-weight Q2_K golden generated from it will follow llama.cpp's Q8_K
  arithmetic - the D1 fix's point, and the reason the card-check goldens must be regenerated with the
  fixed ref.py (FIX-REPORT:73-75 says exactly this).
- gguf.py's q8_K_act / q2_k_decode (gguf.py:237-264) are bit-exact against ggml's own on 64 blocks
  including signed zeros and a negative max (scratch/n0-7-fixrun10/py-vs-ggml.log, pydump.cpp reviewed -
  it feeds ggml's quantize_row_q8_K and to_float outputs; the int32 code cast kills the -0.0 corner).

## Tests I re-ran myself (CPU only, CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp; logs scratch/n0-7-review9/)

- Incremental build of scratch/build-n0-7 at this HEAD: "ninja: no work to do", 0 warnings.
- nemochonk_fixtures: rc=0. nemochonk_ref_test: rc=0.
- nemochonk_moe_parity_test: 11514 checks, 0 failed - the FIX-REPORT's exact figure, run one at a time
  (ctest and directly); every golden seam, the q2k() known answers, the Q8_K rule checks (first max sets
  d's sign, ties to even, all-zero block), the guards' throws and the mixed-type GGUF round-trip included.
- nemochonk_moe_fake_test: 73 checks, 0 failed.
- nemochonk_moe_ggml_test: 325 checks, 0 failed - decode bit-exact vs ggml's to_float, activation codes
  and scales bit-exact vs quantize_row_q8_K_ref / quantize_row_q8_0, row dots bit-exact vs the four
  ggml_vec_dot_*_generic rows (272/272) and within rel 9.0e-9 .. 3.0e-8 of the runtime SIMD vec_dot; the
  three mixed expert pairs (Q2_K/MXFP4, MXFP4/Q2_K, Q2_K/Q2_K) bit-exact. This is the test that really
  exercises the change: weights quantised by ggml itself, compared against ggml's own rows, not against
  the library's own view (d57060b5b's original self-comparison was D1's blind spot; this closes it).
- python3 -m unittest tools/nemochonk: 19 OK, 2 skipped - both skips environmental (they need
  scratch/llama.cpp-3ea58b12 with a CPU build, absent here; pre-existing skip conditions at
  test_fixtures.py:128/:238, unchanged by this branch, disclosed identically in the FIX-REPORT).
- nvcc 13.1 `nvcc -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml -I
  include -c models/nemochonk/moe/moe_gpu.cu`: rc 0, 0 warnings, 0 errors, object 939,464 B (build only,
  nothing ran on a card) - the FIX-REPORT's arm re-run independently; the object size matches the tenth
  run's scratch/n0-7-fixrun10/moe_gpu_sm75.o exactly.
- The coder's logs I verified by inspection: ctest-all.log 111/111 (whole tree, CPU build), cuda-build.log
  (the -DMAYA_ENABLE_CUDA=ON sm_75 CMake build, rc 0, which D2's fix was needed for), hip-syntax.log
  "2 of 2 HIP compiles clean for gfx1201" (tools/hip_syntax_check.py --rocm/--ggml on the disclosed
  toolchain paths - see INFO below; I cannot re-run it, the toolchain is outside the worktree),
  qfn-ctest logs (below).

## Findings

No correctness defect found. The Q2_K / Q8_K arithmetic is right against the pinned authority, the
unchanged types' seams are byte-identical, and the tests that gate the merge compare against ggml itself.

Nits (none blocks the merge):

- N4 (the tenth run's own nit, confirmed): a new file under models/nemochonk/ref/ is ignored by the
  shared clone's .git/info/exclude:1839 (`ref/` rule) - `git check-ignore -v` matches it; fixture.hpp is
  tracked so its edit landed, but a new file there needs `git add -f`. The .gitignore's
  `!/models/nemochonk/` (line 38) does not reach it. Re-include `!/models/nemochonk/ref/` next to it when
  convenient.
- N5 (the tenth run's own nit, confirmed): moe_ggml_test.cpp:17-29 declares ggml-cpu's internal
  ggml_vec_dot_*_generic symbols under `#if defined(__x86_64__)`. They exist on x86 in the pinned ggml
  (arch-fallback.h renames none of the four there), a ggml bump could rename them and the test would fail
  at link time - loudly, which is the right failure mode; on other arches the test falls back to the
  runtime vec_dot with the rel bar. Accepted as scoped.
- N8 (new): models/nemochonk/CMakeLists.txt:47-52 registers nemochonk_moe_ggml_test under
  `if(TARGET ggml-cpu)` with no else, and inside the `if(MAYA_PYTHON3)` branch whose WARNING (:54) names
  only nemochonk_fixtures and nemochonk_ref_test - on a box without python3 all five family tests vanish
  while the warning lists two. The root project always FetchContents llama.cpp so ggml-cpu is present in
  every real configure; same family as n0-1's N1 (tests that vanish silently), cheap to complete: widen
  the warning's list and add an else-message for the ggml-cpu gate.

INFO:

- I1 The coder's self-review at 69423aa1a is not a house review and fails the lint (no "rules checked"
  line - verified). Its substance (D1/D2 found and fixed) held up under my independent verification, but
  the headline "VERDICT: MERGE-WITH-NITS" in that commit could mislead a reader into thinking the branch
  passed review; it had not until this review.
- I2 The HIP syntax check ran against /data/llm/toolchains/rocm-7.1-syntax and
  /data/llm/toolchains/llama.cpp-3cf03257 - outside the worktree, disclosed at FIX-REPORT:59-61. The
  plan's "HIP -fsyntax-only for gfx1201 where you can" needed a toolchain and this box has no ROCm
  install (the prior reviews verified that); the manager should confirm these toolchain locations are the
  sanctioned ones for coder runs. The check's substance is sound: the family variant (hip_syntax_check.py:44-45)
  gives the family's sources -I models and -DNEMOCHONK_MOE_GPU=1, so moe_buffers.cpp is no longer checked
  as an empty file (D2's gap), and the base command carries the HIP defines + hip_compat (lines 78-90).
- I3 The qfn ctest the tenth run ran as extra diligence (engines/qfn, 0-line diff under engines/ over the
  whole range - these are the base tree's binaries): 132/134, pool_tasks_test times out at its own 180 s
  limit (twice, once alone, host load average 27-48 from other agents cited) and pool_cores_test fails its
  topology-order check. Not caused by this job; carried for the manager (qfn-ctest.log,
  qfn-ctest-rerun.log verified).
- I4 IQ3_S experts changed behaviour in this run (Q8_0 -> Q8_K activations - D1's fix reached them
  because ggml gives IQ3_S Q8_K too). That is llama.cpp's rule, verified bit-exact against its generic
  row; no published file carries IQ3_S experts and no golden exists, so the card-validation obligation
  (REPORT:124-127) stands unchanged.
- I5 The device's launch_dense refuses dense Q2_K / IQ3_S with a loud throw (moe_gpu.cu:485-487) while
  the CPU core supports them - the tenth run's N6. No published file carries them dense (the Q2_K header:
  attention/mixer Q8_0/BF16/F32, other Q8_0/BF16/F32), so the asymmetry is scoped and documented; the
  CPU/device guard split (k >= ne on the CPU only, k <= 16 on the device only) stays as N3's fix left it.
- I6 The two skipped python tests (I above) are environmental, pre-existing, disclosed; the C++ ggml test
  covers the llama.cpp cross-check on this box regardless.
- I7 The full-tree ctest (111/111) was not re-run by me - only the plan-named family modules, per the
  run instruction - the coder's ctest-all.log verified by inspection; the diff outside models/ + tools/ is
  +5 lines of root CMakeLists (add_subdirectory, reviewed since n0-1) and +1 .gitignore line, so the 99
  base tests' inputs are untouched.

## Plan conformance

| plan item (PLAN-nc-n0-7.md) | state |
|---|---|
| Base int-p3d; build from ref/PLAN-nemochonk.md's N0.7 row, sections 3-6, DECISIONS-ken | done (the work sits on the int-p3d lineage via step 0's merge ed209c7a4; the refs are cited through the report and the amendment) |
| LICENCE D-043: only MIT sources (llama.cpp 3ea58b12 + PRs, basalt, Strata #10138, PolyStrata #872) + our own DS4/QFN code; Maya's nemochonk/qwen4moe never read/copied | done (provenance this review re-verified: the tree's MIT ggml-common.h rows + the pinned ggml-quants.c/ggml-cpu rows + our own DS4 decode; no forbidden path appears in any code file; src/ carries no nemochonk/qwen4moe dir) |
| No Saguaro-made quants; the published GGUFs as offered, no requantizing (MANAGER NOTE: Q8_0 dense primary, BF16 dense from unsloth; AMENDMENT: the Q2_K expert variant, no IQ2_M) | done (types read as offered per tensor from the GGUF - the parity test's mixed-type round-trip; dense Q8_0/BF16/F32/F16 paths; Q2_K experts d57060b5b + 9f86a67fb; IQ2_M dropped as unpublished per the amendment; no requantizing anywhere) |
| N0 = libraries with CPU parity tests and the fake backend; no runtime dependency, no GPU, no card time | done (nemochonk_moe static lib; parity 11514/0 + ggml 325/0 + fake 73/0 re-run by me CPU-only; 0-line diff under serve/ include/ src/ engines/; every run here CPU-only, CUDA/HIP arms build-only) |
| CUDA/HIP sources must compile (nvcc sm_75; HIP -fsyntax-only gfx1201 where you can) | done (nvcc 13.1 sm_75 -Wall -Wextra 0/0 re-run by me; the -DMAYA_ENABLE_CUDA=ON CMake build rc 0 - needed D2's fix; HIP gfx1201 syntax 2/2 clean on the disclosed toolchain, I2; running on gfx1201 hardware stays with the manager) |
| Code under models/nemochonk, one CMake target, tests in ctest; no SAGUARO_* knobs (CFG-2); minimal comments | done (models/nemochonk; nemochonk_moe the one target, five ctest registrations; CFG-2 grep clean over models/ + tools/nemochonk; the comments are long but carry facts - accepted per the house precedent of the eight prior reviews) |
| REPORT-nc-n0-7.md: what was built, tests run with results, what the card checks later must prove | done (REPORT-nc-n0-7.md, its IQ2_M section historical per the amendment, + FIX-REPORT.md current; the card-check obligations REPORT:111-132 + FIX-REPORT:71-79) |
| Commit named paths only, plain message, no attribution lines, no push | done (38 commits, Ken Sanislo on all, trailers empty, no upstream configured) |
| MANAGER NOTE (12-18): Q8_0 dense the primary real-weight path; BF16 dense from unsloth UD-Q8_K_XL | done (the library reads the dense types as offered; the card-check obligation names the MXFP4 + Q8_0 file primary, REPORT:113-117) |
| NC BAR (12-18): real-weight parity vs llama.cpp's seams, near-tie pick rule, Q8_0 act rounding | owed to the manager's card checks - the plan places the run after N0 and the goldens live outside git under /opt/llm (off-limits here); the bar is defined for the card run at REPORT:111-132 and the library side is gated by the tests above |
| MANAGER AMENDMENT (12-19): implement the Q2_K expert variant in this job; IQ2_XXS / IQ3_XXS are a follow-up | done (d57060b5b + 9f86a67fb, verified above; the follow-up types are not implemented, as the amendment scopes) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - the plans/ dir
does not exist, re-verified; the job adds no runtime/engine/spec surface; the plan's own D-043, CFG-2 and
no-requantize rules verified directly above).

## GPU work owed to the manager (none run by this review)

1. The six card-check obligations (REPORT:111-132), now including the Q2_K file's real-weight parity from
   goldens regenerated with the fixed ref.py, and the device-vs-CPU bit parity of q8k_block_d /
   wblock256_d / the Q2_K expert path on sm_75.
2. The same parity seams on gfx1201 hardware (the syntax check is clean; the run is not).
3. The amendment's follow-up job: unsloth UD-IQ2_XXS / UD-IQ3_XXS (both Q8_K types, they slot into
   act_q8_K / wblock256); UD-Q2_K_XL's scope is the manager's call - its header is not attached.
4. The community GGUF header read before N0.2 (n0-1's open item).
5. Confirmation that /data/llm/toolchains/{rocm-7.1-syntax, llama.cpp-3cf03257} are the sanctioned
   toolchain locations for coder HIP-syntax runs (I2).
6. The qfn pool_tasks_test / pool_cores_test failures (I3), base-tree binaries on a loaded host.

## Run hygiene

REVIEW-RESULT.md the only file written and committed (named-path add, replacing the coder's self-review
copy per the house pattern); no code edited (git status clean before and after but this file); no GPU
test/engine/nvidia-smi run (the nvcc arm is a build); no path outside the worktree touched by me (the
coder's disclosed toolchain use is flagged at I2 for the manager); relative paths only; no cd, no git
stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines. tests re-run one at a time, CPU only, logs under scratch/n0-7-review9/.