# REPORT-ci-reds-142 - the five reds of the v1.4.1-rc2 AVX2 / no-GPU laptop

Base `saguaro/q1-int-141l`, branch `saguaro/q1-ci-reds-142`. Dev box: Xeon E5-2660 v2 (Ivy Bridge-EP:
SSE4.2, F16C - no AVX2, no FMA, no AVX-512), so no card, no VNNI, and no fused-mul-add code can be
executed here; where that matters below it is said. Five commits, one per red; every plan-named test
module green here after each: `host_place_test` (3/3), `nemochonk_mm_kquant_test` (101 checks, 0
failed), `nemochonk_moe_ggml_test` (1173 checks, 0 failed), `pool_test` (1/1), plus
`tools.test_spec_trace` 18/18 and `tools.card_tests.rc2_window.test_window` 47/47.

## (a) host_place_test: 10 of 256 checks, all "give log" - `8e547a6ba2`

Ours, a genuine bug in the test. `budget_log_cases()`'s `rig` lambda declared `app::CardBudget b` and
`uint64_t cache` in its own frame and installed `b.give_way` / `b.take_back` capturing `cache`
**by reference**, then returned `std::make_pair(std::move(b), cache)` - the moved-out budget's
`std::function`s outlive the frame and call into a dead `cache`. 5 checks x 2 owner names = exactly
the 10 reported. Whether it misbehaves is slot-reuse luck: the as-written rig reproduces `gave=0 (want
300)` at `-O0` in `scratch/dangle_repro.cpp` and survives at `-O2`/`-O0` on this box's layout, which
is why it ever passed anywhere. Fix: `b` and `cache` live in the loop-body scope (the shape
`budget_floor` already uses); the callbacks and the cache share one lifetime. 256/0 here, and the
fixed shape holds where the as-written one failed.

## (b) nemochonk row dots "not bit-exact vs the generic rows" - the rows are not wrong; the test was too strict - `4ed7e0d567`

**The AVX2 rows are correct.** The test compared our rows against ggml-cpu's generic vec_dot rows -
and the two sides are built for different targets. `ggml-cpu/quants.c` compiles `-O3 -march=native`
(the ARCH_FLAGS in ggml's own CMakeLists); on an FMA machine GCC fuses its mul-into-add sites
(`sums[l] += d*aux32[l]`, `sumf -= dmin*sumi`, `acc += d*bsum`, ...) into one rounding. Our rows are
built without `-march` (verified: no `-march` in our CMake; the 15 `-march=native` lines of
build.ninja are all ggml's), so every mul rounds and every add rounds. Same exact integer products,
one fewer rounding at each fused site. Disassembly of `quants.c` recompiled `-O3 -mavx2 -mfma`:
`vfmadd231ps`/`vfnmadd231ss` in the q4_K and q2_K generic rows - and **no** FMA in q6_K, q3_K, q8_0,
iq3_s, iq2_xxs, mxfp4, iq4_xs under this GCC: which sites fuse varies per function and compiler
version, so bit-exactness across compile targets is not predictable by either side. The decode and
activation-code checks stay bit-exact anywhere: `ggml-quants.c` (to_float, quantize_row_q8_K_ref) and
the x86 `quantize_row_q8_0` (mul then a round intrinsic - no contractible add) are baseline-built or
have no fuseable site.

**How large the difference can be, by the arithmetic.** A fused site moves the row by at most
`u*(|term| + 2*|partial|)`, `u = 2^-24` (one rounding vs two, Higham's form); per row
`<= (1 + 2*N_sites)*u*den` with `den = sum_k |w_dec * a_round|`, and `N_sites` = 9*(in/256) for the
K-quants, 8*(in/256) for Q6_K/Q3_K/IQ4_XS, 2*(in/256) for Q2_K, in/32 for the Q8_0/MXFP4 shape - at
in=4096 the worst case is ~3.4e-5*den. Measured (`scratch/fma_bound`: our rows with `std::fma` at
every fusable site - correctly rounded, i.e. hardware-FMA semantics, runnable here - over the tests'
own distributions, shapes and trials, sanity-checked bit-exact against the linked ggml generic rows
where this box does not fuse): worst **3.6e-8*den**, MXFP4 exactly 0 (power-of-two scales make the
product exact, so fusion is a no-op).

Fix (a stated bound, not a weakened check - test-only, so no switch per ref/RULES.md): the row-dot
comparisons in `mm_kquant_test.cpp` and `moe_ggml_test.cpp` now require
`|ours - ggml's generic| <= 1e-4 * den` - ~3x the analytic worst case, ~2800x the measured worst,
and ~1e4 below what a transcription bug produces (O(den)); the expert checks take the same
`1e-4*mx` form the non-x86 branch already used. Bit-exactness is still counted and printed, and where
ggml-cpu does not fuse (this box, and every function GCC leaves unfused) the rows remain bit-exact -
they measured diff 0 here. Caveat, stated: this box cannot execute the fused build, so the diagnosis
is disassembly plus software-FMA emulation, not a native failing run; the bound is derived so both
compile-target variants pass. The comments in `moe.hpp`, `mm.hpp`, `mm_body.inc` that claimed
bit-exactness against ggml-cpu's rows now state the bound (comment-only edits; `mm_body.inc` is
included by `mm.cu`/`mm_launch.cu`, whose semantics do not change).

## (c) rc2_window: switches.json's GLM_TP_FUSE evidence pointed at a moved line - `f9e9f974cf`

Ours, drift. `default_evidence` was `path:line`; `glm_model.cpp:411` no longer names the switch - the
reader is `fused_tp_switch()` at :254 - so a healthy switch looked unverifiable and loaded both sides.
Per the plan the cites now name functions/markers: `path:marker`, where the env name must appear
within 12 lines of any mention of the marker (`loads.verify_evidence` resolves it; a `path:line` cite
still resolves for the tables' sake). The five shipped cites are now
`mm_il_table.hpp:il_on`, `nc_model.cpp:gdp_fused_env_on`, `nc_model.cpp:NcModel::replay_on`,
`glimmer_linear.cu:glm_mmvq_on`, `glm_model.cpp:fused_tp_switch` - all five verified to resolve
against the tree, GLM_TP_FUSE included. `test_window.py`'s two hardcoded cites updated, the
`layouts.json:1` negative case kept (still fails, "does not name"), a marker-negative test added, and
the README's format docs updated. 47/47.

## (d) trace.py --check exited 2 for a ref file the branch does not carry - `fe5c202daf`

Not a broken tree: `ref/SPEC-saguaro.md` and `ref/DECISIONS.md` are force-added past the shared
`info/exclude`'s `ref/` rule only on the branches that carry them (this one carries neither), so the
CI hook could never pass here. Fix: a missing SPEC or DECISIONS names the file and reports
`spec trace SKIPPED, not passed` with rc 0, in both modes; a missing `spec.lock` - a tracked repo
file, whose absence IS a broken tree - still exits 2. `test_missing_files` updated to pin both
behaviours. 18/18; on this branch `trace.py --check` now exits 0 with the skip line.

## (e) pool_test needed a model pack - `8cda65637d`

Ours. An absent or truncated `pack/full/experts.bin` (a build artefact, not in the repo) said
`cannot read` and exited 2 - a FAIL for something absent. It now names the reason and reports
`pool test SKIPPED, not passed` / `pool: 0 failures, 1 SKIPPED`, rc 0 - the same shape as the
file's no-VNNI skip. This box stops at the no-VNNI skip (rc 0, unchanged), so the new branch was
exercised via `scratch/pool_skip_repro.cpp` carrying the code verbatim: missing pack -> SKIPPED rc 0,
truncated pack -> SKIPPED rc 0, valid pack -> reads. `expert_parity`'s CMake registration guard is
left as it is: its comment records why an absent registration (not a silent skip) is the visible
answer there, and the plan named only pool_test.

## GPU tests left for the manager

None of the five fixes touches GPU code: (a), (d), (e) are test/tool-only; (b) changes tests and
comments only; (c) changes the window tool's citation format and its table. The only files a GPU
build compiles that were touched are `moe.hpp`, `mm.hpp`, `mm_body.inc` (included by `mm.cu` /
`mm_launch.cu`) - comment-only. This build has no CUDA/HIP configured, so no GPU test is registered
or was run here. The card machine's standing suite, for the record: the family's device-kernel
golden parity (nemochonk mm device parity on the card), `iq_mmvq_parity_test`, `glm_moe_rows_test`,
the glimmer linear device parity, the ds4 EP family, `exl3_hip_scalar_policy_test`; and
`expert_parity` stays unregistered wherever `pack/full/experts.bin` is absent, by design.