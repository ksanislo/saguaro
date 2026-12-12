# REVIEW-RESULT - port-t75-fused-prompt (Turing fused prompt experts)

**VERDICT: FIX-FIRST** - one real data race in the new W8 path (part 3, opt-in, default off) and a
gap in the card-test instructions that would let that race ship unverified. Parts 1-2 (format set,
pair check, K-quant, PR 9285 downs) are sound and independent of the fix; everything below the
first two findings is nit-level. Reviewed `git diff cb90505..HEAD` (3 commits, 7 files) against
PLAN-port-t75-fused-prompt.md and REPORT-port-t75-fused-prompt.md. No code edited.

## What I re-ran here (CPU only - no GPU touched, per the run rules)

- `nvcc -std=c++20 -c` of `moe_fused_iq.cu` and `moe_fused_iq_qwen4.cu` for sm_75 and sm_80
  (4 combos): all EXIT=0, 0 errors. Only the two pre-existing `geo_flash::f16_gu`/`f16_d`
  "declared but never referenced" warnings (moe_fused_iq.cu:1560,1563) - matches the report.
  Note: llama.cpp's `ggml.h` is not in this worktree (the build fetches it), so I compiled against
  a stub `scratch/ggml_stub/ggml.h` (the GGML_TYPE enum only; block structs and the
  `sizeof(block_q6_K) == 210` static_assert checked against the real
  `engines/qfn/third_party/ggml/ggml-common.h`). The report's own run used the real header.
- `nvcc -ptx` sm_75: 216 `bar.sync`/`bar.arrive` instructions - matches the report's count.
- `python tools/check_pre75.py`: EXIT=0, 184 sources - matches.
- `python -m unittest tools.test_repeatable_switches`: 5 tests OK - matches.
- HIP syntax check: not possible here (no ROCm/hipcc) - the report discloses the same; I verified
  by inspection that every new code path is under `#if !defined(__HIPCC__)` or shared constant
  code (see "Checklist" below). Not verified by a HIP compile.

## Findings by severity

### 1. HIGH (correctness, W8 only): shared-memory codebook data race in the W8 form

`engines/qfn/src/prefill/moe_fused_iq.cu:575-578` copies the IQ codebook into shared memory
(`sgrid`) with **all 384 W8 threads** (stride changed to `W8 ? W8_THREADS : THREADS`). In the
non-W8 kernel the first `__syncthreads()` at :645 orders those stores before the first
`put`/`convert` that reads `sgrid` (:711). In W8 the producers' first barrier is `w8_psync()`
(barrier 5, **128 producer threads only**, :640/:642); the consumers never join any barrier
before the producers' first `put(praw[u], s & 1)` at :693 -> `convert` reads `grid[...]` entries
copied by consumer threads (e.g. IQ2_XXS entries 128-383). A producer can therefore read a
`sgrid` word a consumer has not (yet) stored: undefined behaviour, intermittently wrong decodes
for the five codebook formats (`grid_bytes > 0` at :117-121: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
IQ3_S - gate/up and IQ3_S down). IQ4_XS/IQ4_NL use register `kv` (:579-583) and the K-quant
formats have no codebook, so they are unaffected. In practice the window is small (the producers'
first `put` is delayed by global loads), which makes it worse to ship: the W8=0/1 hash test can
pass by timing luck. Fix is one line of ordering - e.g. a `__syncthreads()` after the copy (all
384 threads reach it uniformly) or have the producers copy the grid themselves and rely on the
 existing first `w8_psync`. This is the kind of thing the report's §7 concedes ("rests on
 matching Strata's ... upstream code") - but the copy stride was adapted here (THREADS ->
 W8_THREADS) and with it the ordering that made the copy safe before the first decode.

### 2. MEDIUM (test adequacy): default knobs exercise W8 for only 1 of the 5 codebook formats

W8 launches only for `ww == 2` (:1650). With the parity test's default knobs, WW 2 arises from:
(a) `t75_ww`'s WW4->WW2 downgrade (:1618-1624) - on Turing only IQ2_S qualifies (its WW 4
instance needs 67840 B > 65536 B; every other `w8_fmt` format's WW 4 instance fits), and
(b) the K-quant formats, which are always WW 2 (no WW 4 instance exists). `pick_ww`
(:1673-1682) returns 4 at the timing part's default E=512 (test :436) for both shapes
(rows/expert = 32/56/128), and `reference_part` (test :317, T=256, E=64) likewise. So a default
`SAGUARO_PF_FUSED_W8=0/1` hash run (report §5.1) compares hashes for pairs[0] IQ2_S/Q2_0 only
(the hash lives in the timing part, test :534-539, whose default set is pairs[0], [1], [4], [3]
at :738; `--no-timing` ctest variants print no hash); IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S - four of
the five race-affected formats of finding 1 -
and Q2_0/IQ4_XS/IQ4_NL/Q5_1/Q8_0 never launch W8 unless `SAGUARO_PF_FUSED_TILE=128` (or
`S20_E=256`) is set. The report's §5.1 note ("W8 only applies when t75_ww returns 2") does not
tell the manager to force WW 2, so "W8 verified" could mean "verified for one format". The fix
is in the card-test notes (below) and/or a ctest variant with `SAGUARO_PF_FUSED_TILE=128`;
consider also a way to see W8 actually ran (the kernel is silent).

### 3. LOW (behaviour with the feature OFF, non-Turing): H code-sum write reachable without any new switch

`moe_fused_iq.cu:851-866`: the gate/up H epilogue now writes the codes' sums to the H block's
spare bytes 72-79 under `has_min(WT) || (kKqDownGeo && WT == T_IQ4_XS)`. `kKqDownGeo` is
compile-time true in the Qwen4 TU, and IQ4_XS gate/up is an old instantiation: on sm_80+ with
the generic `SAGUARO_PF_FUSED=1` opt-in and a Qwen4 model (UD-IQ3_XXS), the Qwen4-TU IQ4_XS
kernel writes those bytes where it previously did not - no new switch needed. Outputs are
unchanged (no non-`has_min` format reads 72-79; the file's own comment at :95-96 says so, and
HIP's `native_w11_kernel` already writes them unconditionally at :1193), but the H buffer is not
byte-identical to the old one. Noted for the brief's "byte-identical paths" check; harmless in
practice.

### 4. LOW (behaviour with the feature OFF, Turing): start-up print fires with the switch off

`engines/qfn/src/prefill/prefill.cpp:1511-1527`: the new "prompt experts: n of N layers on the
fused int8 kernels" line is gated only by `t75_card && lay.native` - on a T4 with
`SAGUARO_PF_FUSED_SM75` unset it prints "0 of 40 ... (the rest MMQ / FP16)", a new stderr line
where the feature-OFF behaviour was previously silent. The plan did ask for the print (it is the
card A/B's readout) and the count matches its comment ("layers the native kernels cover and that
are not Hadamard-folded" - runtime fused use additionally needs a streamed chunk and no peer,
:4940-4942). Consider gating the line on the switch being on, or keep it and accept the extra
line; either way it is a (small) feature-OFF behaviour change. Related nit: `t75_card` tests raw
major/minor, while `dev_info()` uses `cc_major_of` (SAGUARO_EMULATE_CC) - an emulated-CC test
run would set up the kernels but print nothing.

### 5. NIT: NOTICE.md overstates where the source is credited

`NOTICE.md:76` says "the kernel files name their source at the top" - `moe_fused_iq.cu` does not
(name Strata appears nowhere in it; only inline "PR 9285/9283" comments, and the file header
:1-20 is the pre-existing arithmetic note). The plan's actual requirement (credit in NOTICE.md +
commit bodies) is met by all three commits. Reword or add the header line.

### 6. NIT: W8's even-stage assumption is a comment, not an assert

`moe_fused_iq.cu:669` ("the stages a block takes per item are an even count"): the named-barrier
counting balances only when every item's `NS` is even (it keeps each item's `qbase` even, so the
per-item buffer/barrier index `s & 1` stays aligned with the global stage parity; with an odd
`NS` the per-barrier producer-wait/consumer-arrive counts desynchronise across items and the
empty barriers deadlock). Both current shapes are even (Qwen4 32/8, Flash-Next 40/10), but a
`static_assert(!W8 || NS % 2 == 0)` next to the existing one at :569 would make the assumption
enforced rather than relied on.

### 7. NIT: `static bool attr[64]` in `launch()` is an unlocked first-call race

`moe_fused_iq.cu:1652`: benign (double `cudaFuncSetAttribute` with the same value, idempotent)
and consistent with the pre-existing `host_astages()` `per[64]` pattern (:1375); noted only
because the brief asks about threads. No action needed.

### 8. NIT: CHANGELOG states Strata's Quadro RTX 6000 speedup without the card caveat

`CHANGELOG.md` (1.3.6 section, W8 bullet): "bit-identical to the plain form and a few percent
faster (Strata PR #9283)" - the report §7 discloses that Strata's W8 numbers were measured on a
Quadro RTX 6000, not a T4, and the T4 delta is owed. The bullet does say "The card A/B is owed",
so this is borderline; a "(Strata, on their card)" would be more honest.

### 9. NIT: dead kernel instances with wrong addressing exist in the Flash-Next TU

The K-quant dispatch branch (`moe_fused_iq.cu:1831-1853`) references `launch<T_Q4_K/Q5_K/Q6_K/
Q8_0/Q5_1, ...>` unconditionally, so `native_kernel` for those formats is instantiated in both
TUs. In the Flash-Next TU (`kKqDownGeo == false`) the 256-value-block downs' `GU256` is false
(:616-618), so their `unit()` addressing (`wrow + s * BS`) would be wrong for those formats -
harmless today because every set-up/dispatch path is gated by `kKqDownGeo`/`kqd*`, but a future
enablement that forgets the gate would silently corrupt. A comment or a `static_assert` at the
`GU256` definition would defuse it. (Also the source of the +9% sm_80 object size the report
discloses.)

## Checklist items that pass

- **Feature OFF unchanged (non-Turing):** `d.t75` is set only on sm_75 + `SAGUARO_PF_FUSED_SM75=1`
  (:1501-1505); every new host path is gated by `d.t75`/`d.kq`/`d.kqd*`/`w8_on()` (all false
  without the switches), `gu_covered`/`d_covered`/`d_covered_on` additions are gated by
  `dev_info().kq/kqd/t75` or `#if !defined(__HIPCC__)`, and `native_supported`'s early Turing
  return (:1719-1721) is unreachable off Turing. The non-W8 `native_kernel` is behaviourally
  identical for all previously instantiated `(T, GU, WW)`: `NBW=2` reduces the n8 loops, `bq`
  indexing and `ldsm4` addressing to the originals (`nb0 = 16*(warp/WW)`, breaks
  `n > 0 && nb0 + 8*n >= nrows` == `n == 1 && !on1`), `RAW == 5` for the old formats, `GU256`
  and `unit()` unchanged for Q2_0/IQ4_NL, the `has_min`/IQ4_XS-Qwen4 epilogue branch additive
  (else-branch byte-identical to the old code), `on1` had no other use. Only exceptions: findings
  3 and 4 (both additive/informational, no output change).
- **Locks:** no nested acquire of `g_mu` - `dev_info()` holds it while calling `setup_ww`/
  `t75_setup`/`kq_on`/`sm75_dn_off`, none of which lock or call back into `dev_info()`;
  `w8_on()`/`gu_covered`/`d_covered` call `dev_info()` from unlocked callers only. Function-local
  `static const bool` switches are magic statics (thread-safe). `DevInfo` is published under the
  lock (`d.done` set inside it).
- **Threads / stdout interleaving:** all new output is single-call `fprintf(stderr, ...)` (start-up
  line prefill.cpp:1525, K-quant exit :1836, test skip lines); the existing one-shot "prompt
  experts on the fused int8 kernels" line (prefill.cpp:4969-4972) is unchanged. No interleaving
  risk beyond the pre-existing style.
- **Generated file:** `serve/qfn_engine.py` not touched (it is a Python driver; no C++ content).
- **No paths outside the repo, no secrets:** diff scanned - no absolute filesystem paths, no
  credentials; the only external reference is the Strata GitHub URL in NOTICE/commit bodies.
- **Commits/credits:** three commits, one per part, named paths only, no REPORT/PLAN committed,
  no Co-Authored-By/Claude/Assisted-by lines; each commit body carries the MIT credit as the plan
  required. CHANGELOG entry sits under the 1.3.6 section in user words.
- **Tests that exercise parts 1-2:** the six new pairs + `--geo=qwen4` (test :691-694) run through
  the real `fused::experts_native` against ggml's own `to_float` reference with the 1.5x RMS /
  2x worst-row budget (:430, timing :638); ctest `_sm75_dn`/`_sm75_kq` (CMakeLists :2470-2479) select them
  on a Turing card and skip elsewhere; the skip logic (:725-731) keeps other entries failing
  loudly. The `1280 -> 2 * FF` generalisation (test :183-186, :193, :225-230) is identity at
  Flash-Next's FF=640. Q6_K's decode was cross-checked against the vendored
  `ggml-common.h` layout and the in-repo `src/ds4/ds4_q6k.cuh` reference (ql/qh/scales/d offsets,
  the -32 bias, scale-per-16 pairing): correct. The Q5_1/Q8_0 32-value-block `unit()` addressing
  matches HIP's proven `native_w11_kernel` (:1029-1032). W8's barrier counting was re-derived
  (full 1-2, empty 3-4, producers' 5): balanced and deadlock-free for even `NS`, both shapes.
  Finding 2 is the gap.

## GPU tests owed (for the manager - none run here)

On a T4 (sm_75), engine test build. In this order:

1. **W8 bit-identity - after finding 1 is fixed.** Run `prefill_fused_iq_test` (timing on - the
   output-bits hash, test :534-539, is printed only there) with `SAGUARO_PF_FUSED_SM75=1`,
   `SAGUARO_PF_FUSED=1` (the test sets it), `SAGUARO_PF_FUSED_KQ=1`, and `SAGUARO_PF_FUSED_W8=0`
   then `=1`; the hashes must match. **Force WW 2** with `SAGUARO_PF_FUSED_TILE=128` (finding 2):
   without it only IQ2_S/Q2_0 (pairs[0]) and the K-quant pairs take W8, and the hash covers
   pairs[0] only. Repeat per format family (`--only=IQ2_XXS`, `--only=IQ3_S`, `--only=IQ4_XS`,
   `--only=Q2_0`, `--only=IQ4_NL`, ...) - finding 1's race affects IQ2_XXS/IQ2_XS/IQ2_S/
   IQ3_XXS/IQ3_S specifically; a pass there is what proves the fix. K-quant pairs have no
   codebook and are the safest first W8 run.
2. **Parity / error budget (ctest):** `prefill_fused_iq_test_sm75_dn` (`--geo=qwen4 --only=IQ3_S`,
   `SAGUARO_PF_FUSED_SM75=1`) and `prefill_fused_iq_test_sm75_kq` (`--geo=qwen4 --only="_K / Q"`,
   `SM75=1;KQ=1`) - on a T4 these run the 4 IQ3_S pairs and the 7 K-quant pairs (Q4_K/Q5_1,
   Q4_K/Q8_0, Q5_K/Q5_1, Q5_K/Q8_0, Q4_K/Q5_K, Q4_K/Q6_K, Q5_K/Q6_K) against the reference;
   confirm nothing printed "skipped" that should have run (a silent skip = set-up did not fit
   64 KB, which is itself worth knowing).
3. **Card A/B (the owed one):** fused vs the current sm_75 baseline (MMQ_KQ / DIRECT / KTAIL /
   SWIGLU_Q8), `SAGUARO_PF_FUSED_SM75=1` on and off, on the live Qwen4 pack; also confirm the
   start-up print's n (finding 4) and, with `SAGUARO_PF_FUSED_SM75_DN=0`, that the 9285 downs roll
   back to MMQ/FP16.
4. **W8 speed on the T4** (the CHANGELOG's "a few percent faster" is Strata's Quadro number -
   finding 8): time the A/B with `SAGUARO_PF_FUSED_W8=0/1` at WW 2.
5. **HIP (if a ROCm card/compiler is available):** `tools/hip_syntax_check.py` (needs `--rocm` and
   `--ggml`; neither is in this environment), then `hip_prefill_fused_iq`,
   `hip_prefill_fused_iq_f16`. Parts 1-2 changed shared test source; Part 3 changed none (verified
   by inspection: all new code is `#if !defined(__HIPCC__)`-guarded or dead constants under HIP).