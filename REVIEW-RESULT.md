# REVIEW-RESULT - nc-n0-7b-iq2xxs (unsloth UD-IQ2_XXS / UD-IQ3_XXS expert types)

VERDICT: MERGE

Reviewed `git diff 81f7ea668943cf0f7fa78b3b7671ca99bcdb163f..HEAD` (4 commits: 88610a57e CPU core, bca66b0d3 device
path + generated grid, 84d5e7cc9 tests + fixture, 43ff98f27 report) against PLAN-nc-n0-7b-iq2xxs.md and its binding
base ref/PLAN-nc-n0-7.md, with REPORT-nc-n0-7b-iq2xxs.md. I re-ran every check the report claims, independently,
rather than taking it on trust.

## What I verified first-hand (not taken from the report)

- **Op-for-op against the pinned llama.cpp (3cf03257), read directly.** All five decodes in
  models/nemochonk/moe/moe.hpp (`decode_row`, moe.hpp:318-413) match ggml's `dequantize_row_iq2_xxs / _iq2_xs /
  _iq2_s / _iq3_xxs / _iq1_s` (ggml-quants.c:2488-2673) term for term - the aux32 group scale, the `ksigns_iq2xs` /
  `kmask_iq2xs` sign grids, the two-scale-group formats, IQ2_S's qs/qh/signs split, IQ1_S's `dl*(grid + delta)` with
  the qh bit-15 delta sign. All five block dots (`wblock256`, moe.hpp:490-608) match ggml-cpu's generic rows
  (ggml-cpu/quants.c:906-1191) step for step, including the exact-int32 group sums and the once-a-row final step.
- **IQ1_S's delta term.** The library derives the Q8_K `bsums` from the activation codes in-block (moe.hpp:565-571,
  moe_gpu.cu:300-306); I confirmed against `quantize_row_q8_K_ref` (ggml-quants.c:2795-2801) that ggml's `bsums[j]`
  is exactly the sum of the 16 codes `qs[j*16..j*16+15]`, so the derivation is identical, and the all-zero block's
  skipped bsum fill is harmless under `d = 0` as in ggml.
- **Type ids and activations.** IQ2_XXS 16 / IQ2_XS 17 / IQ3_XXS 18 / IQ1_S 19 / IQ2_S 22 match the pinned
  ggml.h:406-412; all five take `GGML_TYPE_Q8_K` activations in the pinned dispatch table (ggml-cpu.c:339-372), so
  `act_q8_K()` (moe.hpp:44-47) is right. Block sizes 66/74/98/50/82 match the `static_assert`s in
  third_party/ggml/ggml-common.h:385-430.
- **int32 range safety.** I scanned the grids: iq2xxs/iq2xs/iq2s max grid byte 43, iq3xxs max 62, iq1s int8 range
  [-1, 1]. Worst-case block sums are <= 6.3e7, far inside int32 - the report's claim holds.
- **Off-path unchanged.** `qrow_tail` / `qrow_tail_d` return 1.0f for the pre-existing types and `x * 1.0f` is an
  exact identity, so Q2_K / IQ3_S / MXFP4 / Q8_0 bits do not move; the new `wblock256` / `decode_row` branches are
  keyed on the new type values only. The golden seams pass bit-identically (parity 11591/0) and the pre-existing
  ggml rows pass unchanged.
- **Dense-slot guard is sound.** `type_supported` now admits the five, and it also guards the dense weights
  (moe.hpp:717-719). I checked this is not a silent-misread hole: `dense_mm` / `expert_rows` branch on
  `quantized()` (moe.hpp:648, 673), which includes the five, so a dense slot carrying one would be computed via the
  correct Q8_K exact-int path (its true ggml semantics), never the `wval()` BF16 fall-through. The dense K-quants
  (Q4_K / Q5_K / Q6_K / IQ4_XS) are absent from `type_supported` and are refused loudly, as the report says.
- **Generated file via its generator.** Re-ran `python3 tools/nemochonk/gen_iq1s_grid.py`: it reproduces
  models/nemochonk/moe/moe_iq1s_grid_d.h byte-identically (no diff), 2048 entries. The worktree's
  third_party/ggml/ggml-common.h is byte-identical to the pin's copy (`diff -q`).
- **CUDA build, run myself.** Fresh configure + build of nemochonk_moe and the test binaries with
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`:
  rc 0, 0 warnings. The direct `nvcc -arch=sm_75 -std=c++17 -Wall -Wextra` compile of moe_gpu.cu is 0 warnings /
  0 errors and the object is 3,818,768 B - exactly the report's figure (the 9x9 dispatch's instantiations).
- **HIP syntax check, run myself.** The plan's command
  (`tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  91 of 91 clean. The family's files (the tool's default glob does not reach models/): moe_gpu.cu + moe_buffers.cpp
  2 of 2 clean. `-fsyntax-only`, no GPU.
- **CPU tests, run myself, one at a time, CUDA_VISIBLE_DEVICES empty.** nemochonk_fixtures rc 0; nemochonk_ref_test
  2/2; nemochonk_moe_parity_test 11591 checks 0 failed; nemochonk_moe_ggml_test 697 checks 0 failed (every new
  type's decode and codes bit-exact vs ggml, 64/64 rows bit-exact vs the generic row, runtime rel <= 1.5e-8);
  nemochonk_moe_fake_test 73 checks 0 failed. Every figure matches the report.
- **Known answers are real.** I checked the tests' hardcoded expected values against the grids in
  third_party/ggml/ggml-common.h (e.g. iq2xxs_grid entry 1 = 0x...2b -> first byte 43 -> 0.03125 * 43 = 1.34375;
  IQ1_S all-zero block -> -0.21875) - they are derived from the actual tables, not tautological.
- **Provenance / rules.** MIT sources only (pinned llama.cpp + the worktree's third_party/ggml); no Project Maya
  path in the diff; no requantizing; no SAGUARO_* knobs; serve/ include/ src/ engines/ untouched (0-line diff);
  serve/qfn_engine.py untouched. 4 commits, named paths only, plain "nc-n0-7b:" messages, no attribution lines.

## Findings by severity

**Blocking findings: none.** No correctness bug, no weakened assertion, no test turned from answered to refused, no
plan item missing or deferred, no lock/thread/stdout hazard (the diff adds no threading or locking), no path
outside the repo, no secrets.

**Observations (non-blocking, no action required to merge):**

- O1 (pre-existing, out of this diff's scope). models/nemochonk/ref/fixture.hpp:131-145 - the fixture reader's
  `row_bytes` has no case for IQ3_S (21), though the library carries it. Nothing fails today (no test reads an
  IQ3_S tensor through the fixture; the tiny goldens stay MXFP4 / Q8_0), and this diff did not remove it. Noted
  only because the new mixed-IQ GGUF round trip exercises this function and a future IQ3_S fixture tensor would
  throw "unsupported". Belongs to nc-n0-7, not this job.
- O2 (report completeness). REPORT-nc-n0-7b-iq2xxs.md:43-49 names the QFN reuse analysis for IQ1_S (Q8_1/dp4a, a
  different activation rule - confirmed at src/kernels/iq1_s_parity.cpp:7) but does not name the ds4 lane's
  Q8_K iq2/iq3 rows (src/kernels/cpu/iq2v_rows.cpp, iq3v_rows.cpp). The "reuse where it exists" instruction is
  still satisfied - those are ISA-dispatched, software-pipelined lane kernels for a different runtime, structurally
  incompatible with this library's portable, header-only, generic-row-bit-exact design, and the library's parity is
  verified against ggml's own generic rows (a stronger claim than reuse would give) - but the report could have
  named them for completeness.
- O3 (documented trade-off, correctly left to the manager). models/nemochonk/moe/moe_gpu.cu:636-646, 694-702 - the
  experts' dispatch grows 4x4 -> 9x9 (81 expert_kernel instantiations); the object goes 939,992 -> 3,818,768 B.
  The report flags the build-time growth and the possible runtime-decode-switch follow-up as a manager call. Not a
  defect.
- O4 (pre-existing pattern, unreachable). models/nemochonk/moe/moe_gpu.cu:128-139 - `row_bytes_d`'s final fallthrough
  returns the IQ2_S size for any unmatched T. Only instantiated for the nine dispatch types and guarded by
  `up_ok`/`down_ok` before launch, so it is unreachable for anything else; the same shape existed before (the
  fallthrough was Q2_K's 84). Extended consistently, not a defect.

## Plan conformance

| # | Item required by the PLAN (and its binding base ref/PLAN-nc-n0-7.md) | Status |
|---|-----------------------------------------------------------------------|--------|
| 1 | Base is nc-n0-7 at its ninth review (81f7ea668); build on top | done (88610a57e..43ff98f27 sit on it) |
| 2 | Expert dequant + dot for each type in ref/ud-iq2xxs-header.txt's exps mix (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S) | done (88610a57e CPU, bca66b0d3 device; all four exps types present in the header, ref/ud-iq2xxs-header.txt:6-9) |
| 3 | IQ3_XXS in scope with UD-IQ2_XXS (manager 12-19 note) | done (88610a57e, bca66b0d3) |
| 4 | UD-Q2_K_XL not in scope (manager 12-19 note) | done (not implemented) |
| 5 | CPU parity vs llama.cpp's reference rows | done (nemochonk_moe_ggml_test 697/0: decode + codes bit-exact, 64/64 rows bit-exact vs the generic row per type; re-run by me) |
| 6 | Card kernels compile: CUDA sm_75 + HIP gfx1201 syntax via tools/hip_syntax_check.py | done (nvcc 0/0 + CMake CUDA rc 0; HIP 91/91 + family 2/2; all re-run by me) |
| 7 | Reuse our QFN IQ-format code where it exists | done (QFN's IQ1_S is Q8_1/dp4a - a different activation rule; the lane's iq2v/iq3v rows are optimized SIMD for another runtime; formats taken from the pinned MIT sources - see O2) |
| 8 | N0 = libraries + CPU parity + fake backend; no GPU runtime, no card time | done (CPU-only tests; the card checks are listed for the manager below) |
| 9 | LICENCE D-043: MIT sources only; never Project Maya's nemochonk / qwen4moe | done (pinned llama.cpp MIT + worktree third_party/ggml, byte-identical to the pin; no Maya path in the diff) |
| 10 | Published files as offered; no Saguaro-made quants, no requantizing | done (the library reads the published formats; tests quantize with ggml's own quantizers for parity only) |
| 11 | No SAGUARO_* env knobs (CFG-2) | done (none in the diff) |
| 12 | Code under the family's library location, one CMake target, tests in ctest | done (models/nemochonk, nemochonk_moe, ctest modules) |
| 13 | REPORT-nc-n0-7b-iq2xxs.md committed (git add -f) | done (43ff98f27, tracked) |
| 14 | Named paths only, plain messages, no attribution, no push | done (4 commits, named paths, plain "nc-n0-7b:" messages, no attribution lines, branch has no upstream) |

No item is missing or deferred by the coder; the two scope questions the report raises (dense K-quants in the
published files' non-expert slots, and the 9x9 dispatch's build-time cost) are manager decisions, correctly flagged
rather than silently taken.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree; the diff touches no
spec rule).

## GPU / card work owed to the manager (none run here - the cards serve other work)

Listed so the manager has them; these are future card checks, not gaps in this N0 job (the plan puts no GPU in N0):

1. Real-weight parity of the five types against the published UD-IQ2_XXS / UD-IQ3_XXS files (regenerate goldens
   from llama.cpp's seams, run the NC BAR rel <= ~1.5e-2 per seam, near-tie pick rule).
2. Device-vs-CPU bit parity on sm_75 for the 9x9 dispatch - in particular the five new block dots, IQ1_S's in-block
   bsums derivation, and the generated iq1s_grid_d.
3. gfx1201 hardware run (the syntax check passes here; the run needs the card).
4. The dense K-quant scope call (report open question 1): a name-level header read of whichever published file the
   manager runs, then a scope decision / follow-up job.
5. The 9x9 dispatch's build-time cost (O3), if the manager's CUDA build times grow.

## Repro

CPU configure/build: `cmake -S . -B scratch/review-cpu -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` then `cmake --build scratch/review-cpu --target
nemochonk_ref_test nemochonk_moe_parity_test nemochonk_moe_fake_test nemochonk_moe_ggml_test -j 16`; tests via
`ctest --test-dir scratch/review-cpu -R '^<name>$'` with CUDA_VISIBLE_DEVICES empty. CUDA: same with
`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` (build
only, no binary run). HIP: the plan's `tools/hip_syntax_check.py` command plus the two family files. Logs under
scratch/n0-7b-review-*.log.