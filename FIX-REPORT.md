# FIX-REPORT - port-t75-fused-prompt: the REVIEW-RESULT.md findings, fixed

Every FIX-FIRST finding (F-1, F-2) and every cheap nit (F-3, F-4, N-5, N-6, N-8, N-9) is fixed and
committed - one commit per fix, named paths only, no attribution lines. N-7 needed no action (the
review says so itself). Ten commits on top of `a448254deb` (the review):

| commit | finding | what changed |
|---|---|---|
| `b57a2485f4` | F-1 HIGH | `__syncthreads()` after the sgrid copy |
| `971de1aa83` | F-2 MEDIUM | ctest `_sm75_w8` + the one-shot W8 line + report §5.1 |
| `3f5b2486fc` | F-3 LOW | the IQ4_XS H sums written only behind the 9285 Q4_K down |
| `3faff6b33f` | F-4 LOW | the start-up print gated on the switch, at dev_info()'s compute capability |
| `71244854e8` | N-5 | NOTICE.md reworded |
| `00deefc472` | N-6 | `static_assert(!W8 \|\| NS % 2 == 0)` |
| `191db7f91a` | N-8 | CHANGELOG's card caveat |
| `0cc7032a6e` | N-9 | the dead 256-value-block-down instances gone + the GU256 assert |
| `dc7ed6c39e`, `61c9adc16b` | (F-2 follow-up) | the `_sm75_w8` variant's timeout, for a slow card and all 21 pairs |

No GPU was touched: no CUDA/HIP test binary, no engine, no nvidia-smi. Everything below was run on
the CPU, inside the worktree, one at a time.

## F-1 (HIGH) - the W8 shared-codebook data race: fixed

`engines/qfn/src/prefill/moe_fused_iq.cu`, the review's first suggested fix: a `__syncthreads()`
right after the codebook copy into `sgrid` (the copy loop's `if constexpr (grid_bytes(WT) > 0)`
block, before the item loop). All 384 W8 threads reach it uniformly (nothing before it diverges or
returns), so every thread's stores - including the consumer threads' share of the grid - land before
any producer's first `put` -> `convert` reads them. The five race-affected codebook formats
(IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S gate/up, IQ3_S down) are the only ones that take the
barrier; IQ4_XS / IQ4_NL (register `kv`) and the K-quant formats (no codebook) are untouched. The
plain (non-W8) kernel's behaviour is unchanged - one extra start-up barrier for the codebook formats,
before the `__syncthreads` that already ordered the copy there.

## F-2 (MEDIUM) - "W8 verified" could mean "verified for one format": fixed, three ways

1. **ctest variant** `prefill_fused_iq_test_sm75_w8` (`engines/qfn/CMakeLists.txt`, after
   `_sm75_kq`): `--geo=qwen4` with `SAGUARO_PF_FUSED_SM75=1;SAGUARO_PF_FUSED_TILE=128`, timing on
   (the output-bits hash prints only there), SKIP_RETURN_CODE 77, TIMEOUT 5400 (`dc7ed6c39e`,
   `61c9adc16b`: with the switches on, a Qwen4 T4 sets up and so runs the reference part for **all
   21** of the test's pairs under W8 - the skip logic only touches pairs that are not set up - plus
   the timing part's three chunks; the reference-only `_sm75_dn` / `_sm75_kq` variants' 900 s would
   be tight for that). TILE=128 forces WW 2, so every set-up format takes W8: the default timing
   set's hashes cover IQ2_S / IQ2_XXS / IQ3_S / IQ3_XXS (four of the five race-affected formats) and
   the reference part's error budget runs under W8 too. The manager runs it with
   `SAGUARO_PF_FUSED_W8=0` and `=1` (inherited from the ctest environment) and diffs the hashes;
   `--only=NAME` per format family as well.
2. **A way to see W8 actually ran** (the review's "consider also"): `launch()`'s W8 branch prints one
   line per process - `saguaro: prompt experts: the fused int8 kernels take the W8 form
   (SAGUARO_PF_FUSED_W8=1)` - via `std::call_once` (the house one-shot pattern, native_expert.cpp's
   announcements). It fires exactly when a WW 2 W8 launch is taken, so a matching hash without the
   line can no longer be mistaken for a W8 pass. Gated by `w8_on()`: feature-OFF behaviour unchanged;
   a single-call `fprintf(stderr, ...)`, consistent with the review's interleaving note.
3. **The card-test notes**: `REPORT-port-t75-fused-prompt.md` §5.1 item 1 now tells the manager to
   force WW 2 (TILE=128 or the new ctest variant), to diff the hashes between W8=0/1 runs, to check
   the one-shot line with W8=1, and to repeat per family with `--only=` (K-quant pairs first - no
   codebook). The report stays uncommitted, per the plan (never commit REPORT/PLAN).

## F-3 (LOW) - the IQ4_XS H code-sum write without a new switch: fixed

The gate/up H epilogue's sums condition gained `geo.d_type == T_Q4_K`:
`has_min(WT) || (kKqDownGeo && WT == T_IQ4_XS && geo.d_type == T_Q4_K)`. The 9285 Q4_K down behind an
IQ4_XS gate/up (UD-IQ3_XXS's last 8 layers) is the only non-`has_min` gate/up whose H sums are read
(the `has_min` down's activation load reads the H block's bytes 72-79; no other format reads them),
and that pair runs only on Turing (`d.t75 && kKqDownGeo`), where `geo.d_type` is T_Q4_K exactly when
the sums are needed. Any other IQ4_XS gate/up - including sm_80+ Qwen4 with the generic
`SAGUARO_PF_FUSED=1` opt-in - now leaves the H block's spare bytes as the old kernel left them, so
the H buffer is byte-identical to the pre-port one on every path except the 9285 pair. The
`has_min` gate/up's write is unchanged (those instances are new in this port; their Q5_1 / Q5_K downs
read the sums). For every instance but the Qwen4 IQ4_XS one the predicate folds at compile time, so
no branch is generated for them.

## F-4 (LOW) - the start-up print with the switch off: fixed (gated), print kept

`engines/qfn/src/prefill/prefill.cpp`: the "prompt experts: n of N layers" line's gate now reads
`SAGUARO_PF_FUSED_SM75` first - with the switch off a 7.5 card's start is silent as it was before the
port (the review's feature-OFF behaviour change, gone; the neighbouring `SAGUARO_MMQ_DIRECT` layer
count is gated on its mode the same way). With the switch on the line is the card A/B's readout the
plan asked for, including a genuine `n = 0`. The review offered "gate it or keep it"; gating is the
option that removes the behaviour change, and the plan's readout survives where it is used.

The related nit is fixed with it: the gate converts both attributes with `strata::cc_major_of` /
`cc_minor_of` (the include added at the top), the way `dev_info()` reads the card - so a
`SAGUARO_EMULATE_CC=75` run, which sets the kernels up, prints too (before: raw major/minor, the
kernels set up but nothing printed). The new `getenv("SAGUARO_PF_FUSED_SM75")` read site is already
classified (NEUTRAL) in `tools/test_repeatable_switches.py`; re-run there, 5 tests OK.

## N-5 - NOTICE.md overstated where the source is credited: reworded

`NOTICE.md`'s Turing fused prompt experts entry no longer claims "the kernel files name their source
at the top" (moe_fused_iq.cu names Strata nowhere at the top - its header is the pre-existing
arithmetic note). It now says what is true: the source and the PRs are named in the port's commits
(the plan's actual requirement, met by all three port commits), and the file's inline comments mark
the 9285 parts (verified: "PR 9285" inline at a dozen sites; 9283 is named only in the commits - the
rewording does not claim otherwise).

## N-6 - W8's even-stage assumption: enforced

`static_assert(!W8 || NS % 2 == 0, "W8: the stages a block takes per item are an even count")` next
to the existing W8 instance assert, with the why (the named-barrier counting balances only when every
item's NS is even; an odd NS desynchronises the per-barrier wait/arrive counts across items and
deadlocks the empty barriers). The 4-combo compile run confirms it holds for every instantiated
shape: Qwen4 32 / 8, Flash-Next 40 / 10.

## N-7 - `static bool attr[64]` in launch(): no action

The review: "benign ... and consistent with the pre-existing host_astages() per[64] pattern ... No
action needed." Left as it is. (The new `g_w8_once` from F-2 uses `std::call_once` - no race at all.)

## N-8 - CHANGELOG's Strata speedup without the card caveat: caveat added

The 1.3.6 W8 bullet now reads "a few percent faster (Strata PR #9283, measured on their Quadro RTX
6000)"; "The card A/B is owed" stays the T4 delta's marker (the review's "borderline" bullet, made
honest with the smallest edit).

## N-9 - dead 256-value-block-down instances with wrong addressing: defused, and they are gone

Two parts, as the review's "a comment or a static_assert at the GU256 definition" allows - a bare
static_assert would have broken the Flash-Next build (the dead instances violate it today), so the
instances go first:

- The three dispatch sites that reference the 256-value-block downs' kernels - the K-quant branch's
  `launch<T_Q5_K/Q6_K, false>` (under `kqd_down`, which implies `kKqDownGeo`), `launch<T_Q4_K, false>`
  (under `d.t75 && kKqDownGeo && ...`), and `launch<T_IQ3_S/IQ4_XS, false>` (the pair check sets
  those downs up only under `kT75IqDown`) - are behind `if constexpr (kKqDownGeo)`. Each branch's
  runtime condition already implies `kKqDownGeo`, and every set-up path for those formats was already
  `if constexpr`-gated, so nothing reachable changes in either TU; the Flash-Next copy simply stops
  instantiating kernels whose `unit()` addressing (`wrow + s * BS`) would be wrong for its shape.
- `static_assert(GU || GU256 || (WT != T_IQ3_S && WT != T_IQ4_XS && WT != T_Q4_K && WT != T_Q5_K &&
  WT != T_Q6_K), ...)` at the GU256 definition: a future enablement that references a 256-value-block
  down without the gate in a shape that has no super-blocks is now a compile error, not a silent
  corruption. Gate/up and the 32/64-value-block formats address per stage either way, so the assert
  holds for every instantiation in both TUs (the compile run proves it).

Bonus the review noted: the dead instances were object-size weight - the Flash-Next objects lose
them (measured with `nvcc -std=c++20 -c`, default flags): 3,193,072 -> 2,498,088 B (sm_75) and
2,356,208 -> 1,827,640 B (sm_80); the Qwen4 objects are unchanged (kKqDownGeo keeps every instance
there), as expected.

## What was run here (CPU only, in-worktree, one at a time)

- `nvcc -std=c++20 -c` of `moe_fused_iq.cu` and `moe_fused_iq_qwen4.cu` for sm_75 and sm_80 after
  every kernel-touching fix (six rounds: baseline, F-1, F-2, F-3, N-6, N-9 - baseline first to fix
  the command): all EXIT=0, 0 errors, only the two pre-existing `geo_flash::f16_gu` / `f16_d`
  "declared but never referenced" warnings. Compiled against the stub `scratch/ggml_stub/ggml.h`
  (the GGML_TYPE enum only), as the review did - llama.cpp's ggml.h is not in this worktree; the
  block structs and the `sizeof(block_q6_K) == 210` static_assert were already checked against the
  real `engines/qfn/third_party/ggml/ggml-common.h` there.
- `g++ -std=c++20 -fsyntax-only` of `prefill.cpp` (F-4), with and without the build's
  `SAGUARO_PREFILL_MMQ` / `SAGUARO_PREFILL_FUSED` defines: EXIT=0 both.
- `nvcc -ptx` sm_75 of the Flash-Next TU, to watch the W8 body survive: 216 named/block barrier
  instructions at the review's baseline -> 234 after F-1 (+18: exactly one new `bar.sync` per
  codebook-format instance, 15 gate + 3 IQ3_S-down) -> 171 after N-9 (the dead 256-value-block-down
  instances removed). ptxas assembles all of it (the `-c` runs invoke ptxas and are clean), so the
  W8 producer/consumer machinery is still real device code.
- `python3 tools/check_pre75.py`: EXIT=0, 184 sources - matches the review.
- `python3 -m unittest tools.test_repeatable_switches`: 5 tests OK - matches the review (and covers
  F-4's new read site, already classified NEUTRAL).
- HIP syntax check: still not possible here (no ROCm/hipcc - the report and the review disclose the
  same). By inspection: every changed path is under `#if !defined(__HIPCC__)` (the dispatch gating,
  the W8 print and `g_w8_once`), or inside `native_kernel`'s body under
  `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750`, which hipcc does not define (the new
  `__syncthreads`, the sums predicate and both static_asserts are not compiled under HIP; the kernel
  itself is never instantiated there), or is docs/CMake (the new test sits in the CUDA test block).

## GPU tests owed (for the manager - none run here)

On a T4 (sm_75), engine test build. In this order:

1. **W8 bit-identity - now that F-1 is fixed.** `prefill_fused_iq_test` with
   `SAGUARO_PF_FUSED_SM75=1` and `SAGUARO_PF_FUSED_TILE=128` (forces WW 2 - without it only IQ2_S
   and the K-quant family take W8), run with `SAGUARO_PF_FUSED_W8=0` and then `=1`; the timing
   part's output-bits hashes must match, and with `=1` the one-shot line "the fused int8 kernels take
   the W8 form" must appear - no line, no W8 pass claimed. The ctest variant
   `prefill_fused_iq_test_sm75_w8` is that run (the test sets `SAGUARO_PF_FUSED` / `_KQ` itself; the
   W8 variable is inherited from the ctest environment). The default timing set's hashes cover
   IQ2_S / IQ2_XXS / IQ3_S / IQ3_XXS - F-1's race affected IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS /
   IQ3_S specifically, so repeat per family (`--only=IQ2_XS`, `--only=IQ3_S`, `--only=IQ4_XS`,
   `--only=Q2_0`, `--only=IQ4_NL`, `--only="_K / Q"` with timing on) - a pass there is what proves
   the fix. The K-quant pairs have no codebook and are the safest first W8 run.
2. **Parity / error budget (ctest).** `prefill_fused_iq_test_sm75_dn` (`--geo=qwen4 --only=IQ3_S`,
   `SAGUARO_PF_FUSED_SM75=1`) and `prefill_fused_iq_test_sm75_kq` (`--geo=qwen4 --only="_K / Q"`,
   `SM75=1;KQ=1`): the 4 IQ3_S pairs and the 7 K-quant pairs against the reference within 1.5x RMS /
   2x worst row of MMQ's; confirm nothing printed "skipped" that should have run (a silent skip =
   set-up did not fit 64 KB, itself worth knowing). These also regression-check N-9's dispatch
   gating: the 9285 pairs must still launch and pass on the Qwen4 shape.
3. **F-3 regression.** `prefill_fused_iq_test --geo=qwen4 --only=IQ4_XS` with
   `SAGUARO_PF_FUSED_SM75=1` (the --only set: IQ4_XS/Q2_0, IQ4_XS/IQ4_NL, IQ3_S/IQ4_XS, IQ4_XS/Q4_K):
   IQ4_XS/Q4_K is the 9285 pair the new condition serves - its Q4_K down reads the code sums the
   IQ4_XS gate/up now writes only behind that down - and IQ4_XS/Q2_0 / IQ4_XS/IQ4_NL check the other
   IQ4_XS gate/up path leaves the H block as the old kernel did. All four must be unchanged (no
   output moves); on sm_80+ the H buffer is byte-identical to the pre-port one again on every path
   but the 9285 pair.
4. **Card A/B (the owed one).** Fused vs the current sm_75 baseline (MMQ_KQ / DIRECT / KTAIL /
   SWIGLU_Q8 stack), `SAGUARO_PF_FUSED_SM75=1` on and off, on the live Qwen4 pack. With F-4's gate:
   the start-up line "prompt experts: n of N layers ..." appears with the switch on (confirm n) and
   is absent with it off; with `SAGUARO_PF_FUSED_SM75_DN=0` the 9285 downs roll back to MMQ/FP16.
5. **W8 speed on the T4** (the CHANGELOG number is Strata's Quadro - N-8): time the A/B with
   `SAGUARO_PF_FUSED_W8=0/1` at WW 2 (TILE=128).
6. **HIP (if a ROCm card/compiler is available).** `tools/hip_syntax_check.py` (needs `--rocm` and
   `--ggml`; neither is in this environment), then `hip_prefill_fused_iq`, `hip_prefill_fused_iq_f16`.
   The fixes changed no HIP-compiled code (section above), but the shared file changed, so the HIP
   build should be syntax-checked where a compiler exists.

## Process notes

- Ten commits, one per fix (+ the two timeout follow-ups), each verified by the compile runs above
  before committing; named paths only (`git add` per file, never `-A`); no Co-Authored-By /
  Claude-Session / Assisted-by lines; REPORT/PLAN not committed (the §5.1 note update stays in the
  uncommitted report, per the plan).
- `serve/qfn_engine.py` not touched. No paths outside the worktree; temp files and command output
  under `scratch/` (`scratch/fix_*`).
- This file is committed past the shared info/exclude that names it (line 43, `git check-ignore -v`),
  the house way of the prior REVIEW-RESULT commit.