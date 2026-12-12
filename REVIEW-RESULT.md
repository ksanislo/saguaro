# REVIEW-RESULT - port-t75-fused-prompt (Turing fused prompt experts), cycle 2

**VERDICT: MERGE-WITH-NITS** - the cycle-1 FIX-FIRST (F-1, the W8 shared-codebook race) and every
other cycle-1 finding (F-2, F-3, F-4, N-5..N-9) are fixed and verified correct in the ten fix commits
on top of the cycle-1 review (`a448254deb`). Two new nit-level findings, both documentation/machine-code
only, no behaviour or correctness impact. Reviewed `git diff cb90505..HEAD` (13 commits: the 3 port
commits, the cycle-1 review, and the 10 fix commits) against PLAN-port-t75-fused-prompt.md,
REPORT-port-t75-fused-prompt.md (uncommitted, working tree) and FIX-REPORT.md. No code edited.

## What I re-ran here (CPU only - no GPU touched, per the run rules)

- `nvcc -std=c++20 -c` of `moe_fused_iq.cu` (Flash-Next TU) and `moe_fused_iq_qwen4.cu` (Qwen4 TU)
  for sm_75 and sm_80 at HEAD (4 combos): all EXIT=0, 0 errors. Only the two pre-existing
  `geo_flash::f16_gu`/`f16_d` "declared but never referenced" warnings (moe_fused_iq.cu:1586,1589);
  the Qwen4 TU is warning-free. This proves the two new `static_assert`s (the W8 even-NS one at
  :574 and the 256-value-block-down one at :634) hold for every instantiated shape in both TUs.
  Compiled against the real llama.cpp `ggml.h` copy in `scratch/ggml_inc/` (stronger than the
  cycle-1 review's stub; the stub's GGML_TYPE-only enum is sufficient here either way).
- `nvcc -ptx` sm_75 of the Flash-Next TU: 171 `bar.sync`/`bar.arrive` instructions - matches the
  FIX-REPORT's post-N-9 count (216 at cycle 1, +18 for F-1's barrier per codebook instance, -63 for
  N-9's removed dead instances). The W8 producer/consumer machinery is real device code.
- `python3 tools/check_pre75.py`: EXIT=0, 184 sources - the W8 barrier asm (moe_fused_iq.cu:534-537,
  `bar.sync`/`bar.arrive`) sits under `#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)` with the
  call sites under `__CUDA_ARCH__ >= 750` (:547), so the pre-Turing gate is clean.
- `python3 -m unittest tools.test_repeatable_switches`: 5 tests OK - the new `getenv` read sites
  (prefill.cpp:1514, moe_fused_iq.cu's `w8_on`) are classified, no list overlap.
- HIP syntax check: still not possible here (no `hipcc` in this environment; `tools/hip_syntax_check.py`
  needs `--rocm`/`--ggml`, neither present). By inspection: the new `__syncthreads` (:587), the sums
  predicate (:876) and both `static_assert`s are inside `native_kernel`'s body under
  `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750` (:547), which a hipcc pass does not define
  (the repo's own `|| defined(__HIPCC__)` patterns, e.g. :242, and the working HIP build of the
  pre-port body confirm this); `g_w8_once`/`w8_fmt`/`w8_on` and the W8 launch branch are under
  `#if !defined(__HIPCC__)` (:1631, :1675); the prefill.cpp changes are host-only (getenv +
  `strata::cc_major_of`/`cc_minor_of` from strata/core/emulate.hpp, already used by dev_info at
  :1523-1524). Not verified by a HIP compile - listed for the manager below.
- No GPU run of any kind (no CUDA/HIP test binary, no engine, no nvidia-smi). The parity test the
  plan names is a GPU test; the card list is at the bottom.

## Cycle-1 findings: fix verification

### F-1 (HIGH, W8 codebook race) - FIXED, correct

`moe_fused_iq.cu:580-588`: a `__syncthreads()` right after the `sgrid` copy, inside the
`if constexpr (grid_bytes(WT) > 0)` block, before the item loop. All 384 W8 threads reach it
uniformly (nothing between kernel entry and it diverges or returns; the barrier is compile-time
selected per instantiation, so no format's threads skip it), so every thread's stores - including
the consumers' share of the grid - land before any producer's first `put`(:710) -> `convert`(:679)
reads them. The five race-affected formats (grid_src :512-518: IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S)
are the only ones that take it; IQ4_XS/IQ4_NL (register `kv`, :589-593) and the K-quant formats
(no codebook) are untouched. No `__syncthreads` exists elsewhere in the W8 path (the item loop's
:662/:664 pair is the non-W8 branch), so for non-codebook formats no thread calls either barrier
form - no mixing deadlock. The non-W8 kernel gains one redundant start-up barrier for the codebook
formats (see nit N-1 below); behaviour unchanged.

### F-2 (MEDIUM, W8 coverage) - FIXED, with one documentation error (nit N-2 below)

1. ctest variant `prefill_fused_iq_test_sm75_w8` (engines/qfn/CMakeLists.txt:2487-2488):
   `--geo=qwen4`, `SAGUARO_PF_FUSED_SM75=1;SAGUARO_PF_FUSED_TILE=128` (pick_ww forced to WW 2,
   moe_fused_iq.cu:1706-1711, so every set-up format takes W8), timing on (the output-bits hash
   prints only there, test :534-539), SKIP_RETURN_CODE 77, TIMEOUT 5400. The default timing set
   (pairs[0],[1],[4],[3], test :738) hashes IQ2_S / IQ2_XXS / IQ3_S / IQ3_XXS - four of the five
   race-affected gate/up formats; the reference part's error budget covers the rest, including
   IQ2_XS/IQ4_NL and the race-affected IQ3_S down (IQ3_XXS/IQ3_S).
2. The one-shot W8 line (moe_fused_iq.cu:1680-1682, `std::call_once` on `g_w8_once` :1668): fires
   exactly when a WW 2 W8 launch is taken, so a matching hash without the line can no longer pass as
   a W8 verification. `g_w8_once` is in the anonymous namespace (opened :54, closed :1716) inside
   `SAGUARO_KGEO_NS`, i.e. per TU/geometry - the engine uses one geometry per model, so at most one
   line per process in practice, as the FIX-REPORT claims.
3. REPORT §5.1 (uncommitted, working tree) now tells the manager to force WW 2, diff the W8=0/1
   hashes, check the one-shot line with `=1`, and repeat per family with `--only=` (K-quant pairs
   first - no codebook). Correct.

### F-3 (LOW, H code-sum write without a switch) - FIXED, correct

`moe_fused_iq.cu:876-877`: the gate/up epilogue's sums condition is now
`has_min(WT) || (kKqDownGeo && WT == T_IQ4_XS && geo.d_type == T_Q4_K)`. Reachability of the new
arm off Turing: on sm_80+ a Q4_K down is not covered (`d_covered` :1602-1611 does not list T_Q4_K;
`d_covered_on`'s Turing arms :1623-1625 need `d.t75`), so `native_supported` (:1754) refuses the
pair and `experts_native`'s own gate (:1770) would exit - an IQ4_XS gate/up kernel never runs with
`geo.d_type == T_Q4_K` on sm_80+. The 9285 pair's dispatch (:1902) is `d.t75`-gated. For every
instance but the Qwen4 IQ4_XS one the predicate folds at compile time (`has_min`/`kKqDownGeo` are
constexpr); the `else` arm (:893-899) is byte-identical to the pre-port epilogue. The H buffer is
byte-identical to the pre-port one on every path but the 9285 pair, as claimed.

### F-4 (LOW, start-up print with the switch off) - FIXED, correct

`prefill.cpp:1513-1521`: `t75_card` now reads `SAGUARO_PF_FUSED_SM75` first (off => silent, as
before the port) and converts both attributes with `strata::cc_major_of`/`cc_minor_of`
(include at :3, header engines/qfn/include/strata/core/emulate.hpp:23-24) - the same functions
`dev_info()` acts on (moe_fused_iq.cu:1523-1524), so a `SAGUARO_EMULATE_CC=75` run, which sets the
kernels up, prints too (the cycle-1 related nit). The print itself (:1522-1531) and its count
(native_supported per non-Hadamard-folded layer) are unchanged.

### N-5 / N-6 / N-8 / N-9 - all FIXED

- N-5: NOTICE.md:75-76 reworded to what is true (source + PRs named in the port's commits; the
  file's inline comments mark the 9285 parts - verified: "PR 9285" inline at moe_fused_iq.cu
  :1539,:1563,:1876,:1902,:1908; 9283 is named in the commits only, and the rewording does not
  claim otherwise).
- N-6: `static_assert(!W8 || NS % 2 == 0, ...)` at moe_fused_iq.cu:574, with the why. The 4-combo
  compile proves it for both shapes (Qwen4 32/8, Flash-Next 40/10 - all even).
- N-8: CHANGELOG.md's W8 bullet now says "measured on their Quadro RTX 6000".
- N-9: the three dispatch sites are behind `if constexpr (kKqDownGeo)` (:1877-1883, :1903-1907,
  :1909-1914 - each runtime condition already implies it, so nothing reachable changes in either
  TU), and the `static_assert` at :634-635 makes a future ungated 256-value-block-down
  instantiation in a non-super-block shape a compile error. The Flash-Next TU no longer
  instantiates them (the sm_75/sm_80 compiles pass with the assert in place).
- N-7: no action, as the cycle-1 review itself concluded (benign, house pattern).

## New findings (this cycle)

### N-1 (NIT): the F-1 barrier is not W8-gated, so the non-W8 kernel's machine code changed

`moe_fused_iq.cu:587`: the new `__syncthreads()` sits in the plain `if constexpr (grid_bytes(WT) > 0)`
block, so every codebook format's non-W8 kernel - on every card, switch or no switch - gains one
start-up block barrier it did not have before the port. Behaviour is identical (all 512 threads
reach it uniformly, no shared state changes between it and the item loop's existing :662/:664 pair,
which already ordered the copy), but the brief's "byte-identical paths" check is satisfied only in
the behavioural sense: the non-W8 machine code is no longer instruction-identical to cb90505's. An
`if constexpr (W8)` around it would keep the old path exact. The FIX-REPORT discloses the extra
barrier ("one extra start-up barrier for the codebook formats"); this is the residual observation.

### N-2 (NIT, documentation): the `_sm75_w8` variant's reference part covers 14 pairs, not "all 21"

`engines/qfn/CMakeLists.txt:2481-2483` and FIX-REPORT.md:39-41 say the variant's reference part
"covers all 21 of the test's pairs under W8". It does not: without `--only`, the test unconditionally
skips the 7 Q4_K/Q5_K gate/up pairs at `prefill_fused_iq_test.cpp:715`
(`only ? ... : p.gu == GGML_TYPE_Q4_K || p.gu == GGML_TYPE_Q5_K` - a skip that predates the port),
so the default `_sm75_w8` run's reference part covers 14 pairs; the K-quant family under W8 runs
only with `--only="_K / Q"` (as `_sm75_kq` does, CMakeLists:2478-2479). The 2nd timeout commit's
rationale ("all 21") is therefore inflated - harmless in the safe direction (TIMEOUT 5400 has
slack; 14 reference pairs + 4 timing pairs x 3 chunks fit easily), and FIX-REPORT §1's actual
card-test instructions are correct (they list the per-family `--only=` runs including
`--only="_K / Q"` with timing on). But the comment could lead a manager to believe the default
variant verified the K-quant pairs' W8 bit-identity when it never launches them - the same
coverage-ambiguity class as the original F-2. One-word comment fix (14, or "the 14 non-K-quant
pairs; the K-quant family via --only").

### INFO (no action)

- The W8 one-shot line prints when the branch is taken, before the launch's success is confirmed;
  a launch failure is caught loudly (`ck(cudaGetLastError(), "experts_native")` at
  moe_fused_iq.cu:1887/:1918), so no silent false pass is possible.
- `g_w8_once` is per-TU (anonymous namespace inside `SAGUARO_KGEO_NS`); with one geometry per model
  that is at most one line per process, as claimed.

## Checklist items that pass (verified this cycle)

- **Feature OFF unchanged (non-Turing):** `d.t75` set only on sm_75 + `SAGUARO_PF_FUSED_SM75=1`
  (:1527-1531); every new host path gated by `d.t75`/`d.kq`/`d.kqd*`/`w8_on()`; F-3's sums arm is
  unreachable off Turing (shown above); F-4's print is switch-gated; the W8 print/`g_w8_once` are
  under `w8_on()` and `#if !defined(__HIPCC__)`. The non-W8 `native_kernel`'s NBW=2 generalisation
  re-checked directly against cb90505's source this cycle: `nb0 = 8*NBW*(cw/WW)` == `16*(warp/WW)`,
  `bq[n>>1][2*(n&1)]` == flat `bq[2*n]` at NBW=2 (same [1][4] layout), the break
  `n > 0 && nb0 + 8*n >= nrows` == `n == 1 && !on1` (`on1 = nb0 + 8 < nrows`), `acc[4][NBW][4]` ==
  `acc[4][2][4]` - the old instances are algebraically identical; the only machine-code deltas are
  N-1's barrier and F-3's folded predicate.
- **Locks:** no nested acquire of `g_mu` - `dev_info()` holds it across `setup_one`/`t75_setup`/
  `setup_ww`/`kq_on`/`sm75_dn_off`, none of which lock or re-enter; `w8_on()` calls `dev_info()`
  from unlocked callers only; the new `std::once_flag`/magic-static switches are thread-safe;
  `std::call_once` at :1680 is race-free by construction.
- **Threads / stdout interleaving:** all new output is single-call `fprintf(stderr, ...)` (the W8
  one-shot :1681, the start-up line prefill.cpp:1529, the K-quant exit :1868); no new threads.
- **W8 barrier re-derivation (independent of cycle 1):** full barriers 1+(s&1): 128 producers
  `w8_arrive`(:713) + 256 consumers `w8_sync`(:741) = 384 = W8_THREADS; empty 3+(s&1): 128 producers
  wait when `qbase+s >= 2`(:700) + 256 consumers arrive when `qbase+s+2 < qtotal`(:839) - every wait
  has a matching arrive (g-2's arrive fires iff g < qtotal, always true for a written stage) and
  vice versa; `qbase` even at every item start (NS even, enforced by :574), so `s&1` stays aligned
  with global stage parity across items; `qtotal` (:606-611) uses the item loop's own continue
  condition; the consumers' `qbase += NS` sits before the `!on0` skip (:845-846), keeping all 384
  threads in lockstep (the report §4.2 adaptation); `srow` is producers'-alone under W8 behind
  barrier 5 (:655-660) and consumers never read it. Balanced and deadlock-free for even NS.
- **Generated file:** `serve/qfn_engine.py` not touched (absent from the whole diff; it is a Python
  driver with no C++ content - the generator rule is not engaged).
- **No paths outside the repo, no secrets:** the full diff scanned - no absolute filesystem paths,
  no credentials (the only external reference is the Strata GitHub URL in NOTICE/commit bodies).
- **Commits/credits:** the 3 port commits carry the MIT credit in their bodies; the 10 fix commits
  touch named paths only (one file each except 971de1aa83's two), no Co-Authored-By/Claude-Session/
  Assisted-by lines (checked each); REPORT/PLAN stay uncommitted (shared info/exclude); FIX-REPORT.md
  and REVIEW-RESULT.md are the house-tracked report files (force-added past the exclude in prior
  cycles; no longer excluded, `git check-ignore` rc=1). CHANGELOG's entry sits under 1.3.6 in user
  words with the card caveat.
- **Tests that exercise the change:** the 21-pair list with the 6 new Turing pairs, `--geo=qwen4`
  (test :659-668, :689-694), the 1.5x RMS / 2x worst-row budget against ggml's own reference, the
  output-bits hash (:534-539), and the three `_sm75_*` ctest variants with skip logic that fails
  loudly for anything but the documented set (:716-732) - re-read this cycle; the `1280 -> 2*FF`
  generalisation is identity at Flash-Next's FF=640. The Q6_K fill's scale-at-block-end change
  (test :102-105) matches `block_q6_K`'s `d` at the block's end in
  engines/qfn/third_party/ggml/ggml-common.h (cycle 1 cross-checked the kernel's Q6_K decode
  against the same header and src/ds4/ds4_q6k.cuh; accepted).

## GPU tests owed (for the manager - none run here)

On a T4 (sm_75), engine test build. In this order:

1. **W8 bit-identity (first, now that F-1 is fixed).** ctest `prefill_fused_iq_test_sm75_w8` with
   `SAGUARO_PF_FUSED_W8=0` then `=1` (inherited from the ctest environment); the timing part's
   output-bits hashes must match, and with `=1` the one-shot line "the fused int8 kernels take the
   W8 form (SAGUARO_PF_FUSED_W8=1)" must appear - no line, no W8 pass claimed. Note (nit N-2): the
   default run's reference part skips the 7 K-quant gate/up pairs; repeat per family with
   `--only=` - the K-quant pairs first (`--only="_K / Q"`, no codebook, with timing on), then
   `--only=IQ2_XS` (the one race-affected format absent from the default hash set), `--only=IQ3_S`,
   `--only=IQ4_XS`, `--only=Q2_0`, `--only=IQ4_NL`.
2. **Parity / error budget (ctest):** `prefill_fused_iq_test_sm75_dn` (`--geo=qwen4 --only=IQ3_S`,
   `SAGUARO_PF_FUSED_SM75=1`) and `prefill_fused_iq_test_sm75_kq` (`--geo=qwen4 --only="_K / Q"`,
   `SM75=1;KQ=1`): the 4 IQ3_S and 7 K-quant pairs against the reference within 1.5x RMS / 2x worst
   row of MMQ's; confirm nothing printed "skipped" that should have run (a silent skip = set-up did
   not fit 64 KB, itself worth knowing). These also regression-check N-9's dispatch gating.
3. **F-3 regression:** `prefill_fused_iq_test --geo=qwen4 --only=IQ4_XS` with
   `SAGUARO_PF_FUSED_SM75=1` (the --only set: IQ4_XS/Q2_0, IQ4_XS/IQ4_NL, IQ3_S/IQ4_XS,
   IQ4_XS/Q4_K): IQ4_XS/Q4_K is the 9285 pair the new sums condition serves; the other three check
   the non-9285 IQ4_XS gate/up leaves the H block as the old kernel did. All four must be unchanged.
4. **Card A/B (the owed one):** fused vs the current sm_75 baseline (MMQ_KQ / DIRECT / KTAIL /
   SWIGLU_Q8 stack), `SAGUARO_PF_FUSED_SM75=1` on and off, on the live Qwen4 pack. With F-4's gate:
   the start-up line "prompt experts: n of N layers ..." appears with the switch on (confirm n) and
   is absent with it off; with `SAGUARO_PF_FUSED_SM75_DN=0` the 9285 downs roll back to MMQ/FP16.
5. **W8 speed on the T4** (the CHANGELOG number is Strata's Quadro - N-8): time the A/B with
   `SAGUARO_PF_FUSED_W8=0/1` at WW 2 (`SAGUARO_PF_FUSED_TILE=128`).
6. **HIP (if a ROCm card/compiler is available):** `tools/hip_syntax_check.py` (needs `--rocm` and
   `--ggml`; neither is in this environment), then `hip_prefill_fused_iq`,
   `hip_prefill_fused_iq_f16`. The fixes changed no HIP-compiled code (verified by inspection
   above), but the shared file changed, so the HIP build should be syntax-checked where a compiler
   exists.

## Process notes (this review)

- REVIEW-RESULT.md is the only file written and committed (it is tracked from the cycle-1 review,
  so no force-add needed this cycle); nothing else edited or committed; no attribution lines; no
  sub-agents; no questions asked; no GPU touched. Command output under `scratch/`
  (`scratch/review_*`). Relative paths only; no `cd`; no `git stash`.