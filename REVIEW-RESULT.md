# REVIEW-RESULT - rdna-followup (git diff aaf9e5805a..HEAD, 3 commits)

**Verdict: MERGE-WITH-NITS** - no correctness bug found in the two code commits; the findings below are
test-hardening and cosmetic items, none blocking. The new kernel (gemm_wmma_gfx12_128x256) has never executed
anywhere (no ROCm on this host); its first run is REPORT §4 arm 2 (the manager's) - that is disclosed, not hidden.

Scope reviewed: `git diff aaf9e5805a68cb598fca0620db7a5a79ad56b708..HEAD` (131c18ae76 step 1, ce3704ed54 step 2,
3e621c5c59 step 3's report) against PLAN-rdna-followup.md and REPORT-rdna-followup.md. Re-ran the CPU-only checks
one at a time (no GPU, no engine, nothing outside the worktree): tools/gen_env_switch_table.py --check rc 0;
tools/test_repeatable_switches.py 5 OK; scratch/gfx12_tile_check.cpp rebuilt and run - OK (grouped-order bijection,
LDS coverage, compute reads, result store, slab/barrier counts); scratch/kql_pick_check.cpp rebuilt and run - OK;
scratch/macro_check.cpp rebuilt and run - rc 0; g++ -std=c++20 -fsyntax-only on scratch/hdr_check.cpp and
hdr_check2.cpp - rc 0. The plan names no CPU test module; the HIP targets (hip_prefill_wmma_gemm_parity,
iq_multi_parity) are owed on the build box and listed under "GPU tests left to the manager" below.

## Findings

### Medium

1. **The parity test cannot tell "the new kernel ran" from "it never launched"** -
   engines/qfn/tests/hip/prefill_wmma_gemm_parity.cpp:437-463. The six k_big_shapes go through run_gemm_case,
   which returns Skipped (not Failed) when strata_wmma_gemm_f16/bf16 returns false (prefill_wmma_gemm_parity.cpp:170-174).
   On a gfx12 card every big shape meets the new kernel's gates (T >= 64, N >= 1024, K % 64 == 0 -
   wmma_gemm.cu:472), so the only way a big shape is Skipped on gfx12 is the launch itself failing
   (`hipGetLastError() != hipSuccess`, wmma_gemm.cu:474) - yet the test exits 0 on that (the small grid keeps
   passed_count > 0; the zero-passed guard at :489 only catches all-skipped). The per-shape line
   ("big T=...: N passed, M skipped", :460-462) exposes it to a human, and REPORT §4 arm 2's bar says the six
   shapes must run through the 128 x 256 kernel, so the manager would see "0 passed, 4 skipped" - but the binary
   should fail outright: on a gfx11/gfx12 card (the arch check at :284-289 already distinguishes), a Skipped big
   shape is a launch failure, not a decline. Also means a build missing SAGUARO_WMMA_GFX12 silently falls back to
   64x64_4w and the shapes still "pass". Suggested fix (a few lines): in the big-shape loop, count a Skipped big
   shape as a failure when the card is gfx11/gfx12 WMMA-capable. Not FIX-FIRST: the fallback is safe (the kernel
   returns false, the caller falls to hipBLASLt - no garbage), and the run process covers detection.

### Nits

2. **Stale rationale comment in the parity test** - prefill_wmma_gemm_parity.cpp:34-37 says "For K <= 80 ... the
   integer numerator cannot exceed 80 * 64 = 5120 ... max 20.0". The new shapes run K up to 256: the numerator
   reaches 256 * 64 = 16384 (plus the beta=1 pre-fill), still < 2^24, so exactness in fp32 in any k order still
   holds and the 4-ULP bar is conservative - but the comment should say K <= 256 / 16384 to stay true.

3. **The device query runs even with every switch off** - engines/qfn/src/program/generate.cpp:5198-5201:
   cudaGetDevice + cudaGetDeviceProperties execute at block entry before any of the three switch checks, so an
   all-off run (the common one) pays a startup query the window-router pattern (generate.cpp:5161-5162) avoids by
   querying lazily inside its ACTIVE branch. Harmless (host-side, no output, the context exists after the weight
   load at :5107), but it is new work on the off path; moving the query into the first branch that needs it would
   make "a switch left off stays silent" literally true down to the query.

4. **On Turing the KQL line prints with the switch unset** - kql_bits() defaults to 3 on sm_75 (iq_kernels.cu:4404-4421),
   so generate.cpp:5214-5215's line fires on default Turing runs ("ACTIVE - SAGUARO_KQL=3, ..."). That is the
   path's real default (it runs there since K1), not a bug, but REPORT §1 step 1's "a switch left off stays silent"
   reads differently on a T4 box, where unset is not off. Worth one sentence in the report so the manager is not
   surprised by the line on a control arm there.

5. **The WMMA ACTIVE line over-claims bf16 coverage** - generate.cpp:5309-5313 says "the prompt path's FP16 / BF16
   dense GEMMs take wmma_gemm's kernels", but the bf16 route additionally requires SAGUARO_WMMA_BF16 unset-or-on
   and ldx == 0 (gemm.cu:1384-1387), and the f16 route first offers SAGUARO_PF_GEMM (gemm.cu:1526). The line is a
   summary, and the on-but-not-taken / KL-gate framing carries the caveat, but with SAGUARO_WMMA_BF16=0 set the
   line would name a dtype the run does not take.

6. **SAGUARO_KQL outside 0..3 gets a misleading reason** - generate.cpp:5273-5280: with e.g. SAGUARO_KQL=4 (neither
   bit set) the not-taken line says "no layer's gate/up or down is one of the family's" when the truth is "the bits
   select neither half". kql_bits() passes the env value through (iq_kernels.cu:4409); unrealistic input, cosmetic.

## Checks that passed (the brief's list, item by item)

- **Correctness of the new kernel (wmma_gemm.cu:359-448)**: a line-for-line port of pfg::kernel_bk64
  (wmma_gemm.cu:600-680) with the three documented deltas - the gfx12 result rows via wmma_out_row (8 * hi + e,
  wmma_gemm.cu:91-96, the rdna_wmma.hpp / qsa_select.cu mapping), traits::frag / traits::mma instead of pfg's
  gfx11 intrinsics (the new frag helpers at wmma_gemm.cu:105-111 / 138-144 are pfg::frag / bfrag's two-uint4
  pattern), and int64 T / N with ternary row clamps (kernel_bk64's min() clamps, :614-619) plus stride K instead
  of ldx / ldw. Independently re-derived: the grouped block order is a bijection for whole and partial tiles
  (scratch harness, plus my own read of :381-386); the 256-thread loads cover sA rows 0..127 and sB rows 0..255
  x cols 0..63 exactly once (:392-405); the compute reads map wave (wm, wn) to A rows 64*wm.. and B rows 64*wn..
  with ar / br = ... + l16 exactly as the card-proven 64x64_4w kernel's fragment reads (:283-296 - 16 contiguous
  values of one row per lane, the same layout the existing kernels and the parity bar carry); the store covers
  each of the 128 x 256 outputs exactly once with the n < N / m < T masks (:432-445), so padding columns and end
  guards stay untouched (the test's guard checks, :180-209). Barrier structure: 2 per slab after the first, the
  next slab staged in 12 named uint4 registers that never touch LDS - no read-after-write / write-after-read race
  (:410-428). Alignment: LDK64 = 72 gives 144 B rows (9 x 16 B), frag's two uint4 loads and the store's uint4
  writes are 16 B aligned; the global loads are 16 B aligned under the K % 64 gate and the X / W base alignment
  the existing 64x64_4w kernel's uint4 loads already assume (:262-266). Static LDS 55,296 B is within the 64 KiB
  the tree's own budget pins (kKqlLdsBudget, iq_kernels.cu:4438; the tree already instantiates 56,320 B).
- **Gating**: build (SAGUARO_WMMA_GFX12 from CMAKE_HIP_ARCHITECTURES, cmake/hip_backend.cmake:119; the body's
  __gfx1200__ / __gfx1201__ guard, wmma_gemm.cu:363, makes a gfx11 pass compile it empty) and run
  (strata_wmma_gfx12_device(), wmma_gemm.cu:66-81, the dispatch's own arch check's sibling, plus the shape gate)
  - a failed launch returns false through hipGetLastError (the PF dispatch's convention, wmma_gemm.cu:920) so the
  caller falls to hipBLASLt instead of returning garbage. wmma_gemm.cu is compiled for SAGUARO_ENABLE_HIP only
  (CMakeLists.txt:1105-1107), and strata_wmma_gemm_status is defined exactly once per build (real section :504,
  stub section :958-960; header wmma_gemm.h:61-65) - no ODR conflict.
- **Feature OFF unchanged**: the new kernel is reachable only through strata_wmma_gemm_f16 / _bf16, which gemm.cu
  calls only under SAGUARO_WMMA_GEMM set (gemm.cu:1383, 1523) - the dense path's bytes with the switch off are
  identical to the base. The startup lines print only for an ON switch - the gates at generate.cpp:5214 (kql != 0),
  5281 (grid_pad_on) and 5306 (the env reading); the off path's only addition is the device query (finding 3).
  The kql_gu_type / kql_down_type factoring
  (iq_kernels.cu:4616-4624) leaves kql_gu_fits / kql_down_fits' semantics byte-identical (the only in-tree caller,
  native_expert_grouped's gate at :6441, sees the same predicate), and the type IDs check out against
  ggml_type_name (gguf_reader.hpp:56-90: 7 Q5_1, 8 Q8_0, 12 Q4_K, 13 Q5_K - the line's family lists and the
  report's UD-Q4_K_XL claim match). native_expert_kql_pick's why codes 1..5 are kql_gu_fits / kql_down_fits' own
  gate order, and the had_block input mirrors verify.cpp:2599's `f.had_d ? f.had_block` setting
  (generate.cpp:5223). The new KGX lines (iq_kernels.cu:7146-7147) resolve through kernel_geo.hpp:86-96's
  dispatch for both shape copies (scratch/macro_check.cpp re-run rc 0; the functions sit outside the file's
  anonymous namespaces at the same scope the entry points they serve use - iq_kernels.cu:6360-6384, the
  internal-linkage call from native_expert_grouped at :6441 is the existing precedent).
- **Locks / threads / stdout**: no new locks; the new code is startup-only, main-thread, before any graph capture
  or worker spawn (generate.cpp:5191-5324, inside main after the weight load). All six lines go to stderr, the
  window-router's own stream (generate.cpp:5170-5187) - no stdout interleaving. The atomic device caches the
  dispatch touches (wmma_gemm.cu:66-83) are pre-existing.
- **Generated file**: serve/qfn_engine.py is untouched by the diff - and it is the source ("This file is the
  source: edit it directly", serve/qfn_engine.py:3), not a generator product of the edited C++; no generated file
  changed, so the source + generator rule is vacuously satisfied. tools/gen_env_switch_table.py --check rc 0 and
  tools/test_repeatable_switches.py 5 OK (re-run): no new switch names, the WMMA read site
  (generate.cpp:5306-5307) mirrors gemm.cu:1383's reading exactly (set, non-empty, not '0').
- **Tests exercise the change**: the parity test's k_big_shapes meet the new kernel's gates on gfx12 and fall
  through to 64x64_4w on gfx11 (both routes, same 4-ULP bar); the device buffers grow to the new maxima and cover
  them (prefill_wmma_gemm_parity.cpp:297-299: 256 x 256 X, 2048 x 256 W, 256 x (2048 + 16) + 64 Y - I checked
  every big shape's X / W / Y footprint against these). The inputs stay exact binary fractions for K up to 256
  (products multiples of 2^-8, numerator <= 16384 < 2^24, exact in fp32 in any k order), so the bar holds for the
  new kernel's accumulation order - the finding 2 comment is stale, the math is not. Off-card, the index arithmetic
  is the scratch harnesses (re-run, OK); the kernel body itself needs hipcc, which this host lacks - disclosed in
  REPORT §2 / open question 1.
- **No paths outside the repo, no secrets**: the diff contains no absolute path, credential or key (the only
  /opt mentions are the report's own "no /opt/rocm" prose). Commits are per step with named files
  (git add, never -A), no Co-Authored-By / Claude-Session / Assisted-by lines (grep clean), and serve/ is
  untouched.
- **Plan conformance**: step 1's three startup lines exist in the SAGUARO_ROUTE_WIN pattern (ACTIVE with what the
  path takes, or on-but-not-taken with the reason; generate.cpp:5268 / 5288 / 5310 - the report's line numbers
  check). Step 2's reading covers tile sizes, LDS use, bytes a block reads (32 -> 85 FLOP a byte), the gfx12 WMMA
  layout verdict (correct, with the in-tree precedents), and the estimate (kernel_bk64's measured 38.0 -> 41.3
  TFLOPS against tuned hipBLASLt's 25-27 on gfx1151, wmma_gemm.cu:595-598); the verdict "fixable, ~135 lines" is
  under the ~300 bar and implemented. Occupancy (registers per wave) is the one item the report gestures at (12
  staging registers, 8 waves) without a number - kernel_bk64's measured profile on gfx1151 is the evidence, and
  the card A/B prices it; noted, not held against. Step 3's arms (REPORT §4) match the plan's arm list, carry the
  ACTIVE-line bar per ON arm, and put the hipcc build check (arm 1) and every GPU item on the manager.

## GPU tests left to the manager (never run here - no ROCm on this host, per the run brief)

From REPORT §4, in its order: (1) the HIP builds - the gfx1201 and gfx1100;gfx1201 multi-arch strata-qfn targets
and the test targets, -Wall -Wextra clean, no new warnings in generate.cpp / wmma_gemm.cu / iq_kernels.cu;
(2) hip_prefill_wmma_gemm_parity on gfx1201 - gemm_wmma_gfx12_128x256's first execution anywhere (exit 0 not 77,
the full grid AND the six big shapes through the new kernel, then SAGUARO_WMMA_PARITY_EXACT=1 for raw deltas;
watch finding 1's skip case); (3) iq_multi_parity + the SAGUARO_KQ_SPLIT=1 variant; (4-6) the engine A/B arms -
KQL =0 vs =3, GRID_PAD =0 vs =1 (greedy 8/8 IDENTICAL bars), WMMA =0 vs =1 (prompt tok/s + the KL gate,
tools/qfn/kl.py), each ON arm's log showing its ACTIVE line.