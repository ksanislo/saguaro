# FIX-REPORT-port-route-win

Fixes for REVIEW-RESULT.md (verdict FIX-FIRST) against `482bf006..d8b1970f35`. Every finding is fixed; each
fix is its own commit. Off-card throughout: no GPU of any kind touched (no CUDA/HIP test binary, no engine,
no card query); everything runnable here ran here, everything card-side is listed at the end for the manager.

| finding | commit | what changed |
|---|---|---|
| H1 (startup line) | `c91356c97e` | see below |
| N1 (Metal wording) | `0a52e814ae` | REPORT corrected |
| N2 (device 0) | `abd9f4655c` | current device queried |
| N3 (trailing newline) | `cdbf58ba72` | newline added |
| N4 (parity provenance) | `df41e16abe` | REPORT clause added |
| (accompanying) | `df657db530` | REPORT's item-1 line description updated to the fixed line's |

## H1 - the startup proof line (`c91356c97e`)

The review's diagnosis held on every point: the line computed `fits` from `kCompiledGeometry` (always equal
to what `native_router_geo_fits` compares against, so `fits` was true for any `--native-router` run
whatever the model), printed the compiled shape's counts, ignored `SAGUARO_DEC_BATCH`, and its reason chain
fell through wrong for `--native-bf16`-without-`--native-router`. What changed:

- `engines/qfn/include/strata/core/route_window.hpp`: new pure predicate `route_window_status_of(win_on,
  dec_batch, native_bf16, native_router_fits, route_per_token, n)` returning `route_window_status`
  (`kSwitchOff` / `kDecBatchOff` / `kNativeRouterFits` / `kNoNativeBf16` / `kPerToken` / `kOneRow` /
  `kActive`), in verify.cpp's branch order (the native multi-row branch needs no projections flag, so
  `kNativeRouterFits` precedes `kNoNativeBf16`). `kActive` is exactly
  `win_on && dec_batch && route_window_batched(...)`. The stale "cannot drift" claim on
  `route_window_batched` is gone; the drift-proof now lives on the status predicate, which the startup line
  and the test share.
- `engines/qfn/src/program/generate.cpp` (the startup line): `fits` is now the verify router's own predicate
  on the MODEL's runtime geometry - `native_router_enabled() && native_router_geo_fits(g.n_expert, K)` with
  `g`/`K` the in-scope runtime geometry (a pruned Coder's fewer experts no longer misreport); `dec_batch`
  mirrors verify.cpp's `SAGUARO_DEC_BATCH` read; the ACTIVE line prints the model's counts (`g.n_expert`,
  `K`), not the compiled shape's; the reason chain follows the status, with `--native / --native-bf16 set
  them` fixing the "only --native sets them" error, and a `SAGUARO_DEC_BATCH=0` reason for the previously
  silent misreport (d). `n = 2` remains the stand-in (the smallest window the batched path takes; a one-row
  window falls back to per-token inside `moe_route_window`) - now stated in the comment and covered by the
  test's `kOneRow` case.
- `engines/qfn/tests/core/route_window_test.cpp`: the startup path is pinned - one case per status, the
  order cases the review's consequences (a)-(d) turn on, and an exhaustive 32-combination check that
  `kActive` agrees with `route_window_batched` under `win_on && dec_batch`, so the line and the gate cannot
  drift again.

Effect on the review's consequences, all with `SAGUARO_ROUTE_WIN` on: (a) the pruned Coder `--native` run
now prints ACTIVE (fits is false on the model's geometry, the batched path runs); (b) `--native-bf16`
without `--native-router` prints ACTIVE (the batched path runs); (c) the counts are the model's; (d)
`SAGUARO_DEC_BATCH=0` prints "not taken - SAGUARO_DEC_BATCH=0 ...", and the fits reason no longer claims
"multi-row routing runs instead" when dec_batch is off (that case now reports dec_batch first, which is
what actually runs).

Not changed, disclosed: the line still cannot know the runtime window's row count or a loaded router LoRA
(verify.cpp's `has_gate_l` branch outranks everything at run time); the comment states the n = 2 stand-in,
and the ACTIVE text describes what the batched path does per layer.

## N1 - the report's Metal claim (`0a52e814ae`)

REPORT-port-route-win.md's "the gate falls back to the per-token calls whatever the switch says" was wrong
(the gate has no Metal condition; the batched kernels are stop-the-engine stubs, not a fallback). Replaced
with the reachable-unreachable truth the review gave: `--native` itself does not run on Metal
(`bf16_gemv_fp32_mmvf` is a stub, `metal/src/engine/stubs.cpp:137`), so a --native Metal run halts long
before verify; and were the batched path ever reached, `bf16_gemv_fp32_mmvf_cols` / `router_top10` are
stubs too (`stubs.cpp:138, 317`) and the engine halts with "missing ...". Line references re-checked
against `stubs.cpp` before writing.

## N2 - the card query (`abd9f4655c`)

`cudaGetDeviceProperties(&rp, 0)` became `cudaGetDevice(&dev)` + properties for `dev` - the engine's
current device (`SAGUARO_PRIMARY_DEVICE`'s `cudaSetDevice` runs earlier in main), so the printed card is
the card doing the verify in a multi-GPU run.

## N3 - trailing newline (`cdbf58ba72`)

`route_window.hpp` now ends with a newline.

## N4 - `route_window_parity` provenance (`df41e16abe`)

REPORT's parity-test paragraph now says what it is: pre-existing and unchanged (present at the base
`482bf006` - re-verified with `git cat-file -e 482bf006:engines/qfn/src/kernels/route_window_parity.cpp` -
from the subtree import `4f780fe714`, re-verified with `git log -1 4f780fe714`), exercising the batched
kernels' numerics, not the new gate or the `verify.cpp` / `generate.cpp` integration; the new code's only
CPU test is `route_window_test.cpp` (now also the startup predicate).

## Accompanying report consistency (`df657db530`)

The H1 fix changed the line's contract, so REPORT's item-1 description (the ACTIVE format, the "not taken"
reason list, the line's generate.cpp range) and the "one expectation to set for the card test" paragraph
(the pruned Coder now prints ACTIVE, not "not taken") were updated to match. Not a review finding; done
because the report is the manager's document and would otherwise describe a line that no longer exists.

## Tests run here (off-card, CPU-only)

- `route_window_test`: rebuilt standalone (g++ -std=c++17 -Wall -Wextra) plain and with
  `-DSAGUARO_HIP_GFX906=1` - both rc 0, "route_window_test: ok" (the new status cases included).
- `-fsyntax-only` on `engines/qfn/src/program/generate.cpp` (stub `cuda_runtime.h` under `scratch/stub`,
  `-std=c++20 -DSTRATA_VERSION='"dev"'`): rc 0, after each code commit.
- No other module re-run: nothing else in the diff changed (the H1 fix touches no generated file, no
  `serve/`, no `docs/`; the review's own runs of those stand).

## GPU tests left to the manager (none run here)

- `route_window_parity` on CUDA and HIP builds (`ctest -R route_window_parity`) - pre-existing, unchanged.
- The plan's one mortar load: Qwen4-35B-A3B greedy, `SAGUARO_HIPBLASLT_TABLE=on` in both arms,
  `SAGUARO_ROUTE_WIN=0` vs `=1`, byte-equal + decode/reads - and the ACTIVE arm on a pruned Coder. H1 is
  fixed, so the pruned-Coder arm's proof line now reads ACTIVE (the review's caveat is resolved); on stock
  Qwen4 the `=1` arm reads "on but not taken - the native router takes the model's shape", as before.
- The startup line itself on a card: with the fix, a `--native` run on a pruned variant must print
  `route window: ACTIVE - SAGUARO_ROUTE_WIN, <model> (<model's experts>, top-<model's k>), <card>` - the
  counts are the model's, and a `SAGUARO_DEC_BATCH=0` run must print the new "not taken - SAGUARO_DEC_BATCH=0"
  line.
- The tuner run (item 2's recipe) -> `tools/hip/gfx1201-hipblaslt-100100.txt`, then the load repeated with
  the table in place.
- `route_window_test` and `tuning_header_arch_family_test` under ctest (run here standalone, rc 0, but not
  via ctest).
- `hip_prefill_hipblaslt_gemm` (the table load path).
- The T4 arm: `route_window_parity` on the T4 build; the ROUTE_WIN 0/1 byte-equal A/B if the T4 box runs
  Qwen4 with `--native`.

## Constraints kept

Worktree-only (relative paths, scratch/ for binaries); no sub-agents; no GPU touched; one commit per fix;
`serve/qfn_engine.py` not touched (the fix does not reach it); no `git add -A`, no stash, no Co-Authored-By
/ Claude-Session / Assisted-by trailers.