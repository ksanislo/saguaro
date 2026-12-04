# Code review - S1 P40 Q8_0 batched int8 mat-vec rows (`3191ad330..HEAD`)

Verdict: **MERGE-WITH-NITS** - the four findings of the prior in-range review (`eb50c1e75`, FIX-FIRST) are all
fixed and independently re-verified here; the two build blockers are gone. The feature's own device-build and
P40 card validation still cannot run in this sandbox (no nvcc/hipcc, no GPU) and correctly stays with the
manager - that is an expected hand-off, not a defect. One comment nit (non-blocking).

Reviewed `git diff 3191ad330..HEAD` (11 files: the change, the CPU pin, the bench, the docs, and the prior
round's `REVIEW-RESULT.md`/`FIX-REPORT.md`) against `PLAN-s1-p40-qfn-rows.md` / `REPORT-s1-p40-qfn-rows.md`.
CPU-only runs, one at a time, all re-run at HEAD:
- `q8il_rows_test` rebuilt with `g++ -std=c++17` **and** `-std=c++20`, `-O2 -ffp-contract=off -Wall -Wextra` ->
  **OK**, warning-free, 70 IL-vs-per-row walk cases bitwise + 1e6 dot-vs-scalar pairs; the two runs are
  byte-identical (`cmp`). This TU also proves the header's no-`__CUDA_ARCH__` (ref) branch compiles standalone
  with **no `__dp4a` in scope** - the exact condition fix 2 relies on.
- Branch selection checked toolchain-free with `g++ -E`: with `__CUDA_ARCH__` undefined -> `STRATA_Q8IL_DP4A`
  expands to `strata_q8il_dp4a_ref` (no `__dp4a`); `__CUDA_ARCH__=610` -> `__dp4a`; `=600` -> the vmad
  `strata_dp4a`. Confirms fix 2 (HIP/host never names `__dp4a` from this header) and the sm_61 native path.
- `python tools/check_pre75.py` (plan-named): **clean**, 167 Pascal-tier sources.
- `python tools/check_hip_compat.py`: **clean** (static, no ROCm; the tool's own pre-existing `SyntaxWarning`
  is unrelated). Its premise matches `dp4a.hpp:17` ("a HIP build never takes either fallback: `__CUDA_ARCH__`
  is undefined there").

## Findings

### Nit - `q8il.hpp` include comment names the wrong reason for the include
- `engines/qfn/include/strata/kernels/q8il.hpp:27` - `#include "strata/kernels/f16_bits.hpp" // f32_from_f16
  (host and device)`. The header body never calls `f32_from_f16`; it includes f16_bits for the `STRATA_HD`
  macro (`f16_bits.hpp:29`), which `q8il_dot` and `strata_q8il_dp4a_ref` do use. `f32_from_f16` is used by the
  consumer (`q8il_rows_test`) and reached transitively. The include is correct and necessary; the comment
  reason is just imprecise. No code change wanted - reword to "STRATA_HD (and f32_from_f16 for consumers)" if
  touched.

### Non-blocking, expected hand-off (not defects)
- Device builds and the P40 card runs are unverifiable here: `q8il_dot`'s device-callability (fix 1) is a
  property nvcc confirms, and `strata_spin_pause` in `dp4a.hpp:47` is bare `__device__` (a real CUDA keyword),
  so the `__CUDA_ARCH__` branch cannot be compiled by plain g++ in this sandbox. Everything checkable off-card
  has been checked; the rest is the manager's list at the bottom.

## Re-verified fixed (the prior round's findings)
- **1 blocker** - `q8il_dot` is now `STRATA_HD` (`q8il.hpp:64`), so `IlQ8_0::apply`'s `__device__` call site
  (`native_mmvq.cu:1699`) is legal in a CUDA device pass. `strata_q8il_dp4a_ref` is `STRATA_HD` too
  (`q8il.hpp:47`), which a HIP device pass needs to compile it.
- **2 high** - the device branch is now `#if defined(__CUDA_ARCH__)` alone (`q8il.hpp:41`), so hipcc's device
  pass (which `dp4a.hpp:17` documents as leaving `__CUDA_ARCH__` undefined) takes the `__dp4a`-free ref form.
  Verified by `-E` and by the clean host build (no `__dp4a` declared). The IL kernel and `IlQ8_0` live inside
  `#if !defined(__HIPCC__)` (`native_mmvq.cu:1543`..`1830`), so HIP never compiles the device call site - it
  only compiles the now-`STRATA_HD` dot, which is fine.
- **3 low** - the contraction comment is now split into the dot's real guarantee (int32 sum, mul-mul, no f32
  add) vs the two consumers (`native_mmvq.cu:1226` fuse-able mul+add; `:1737` materialized `acc += o[c]`),
  pointing the bitwise claim at the card gates. Comments only.
- **4 nit** - `q8il_note()` (`native_mmvq.cu:3600`) names the card from `il_cc()`: byte-identical
  `saguaro q8 rows sm61:` on cc 6.1 (so `docs/SETTINGS.md:2330` and the CHANGELOG bullet stay exact, correctly
  not edited), `cc<N>` + "a test's ... not this card's table" elsewhere. Counter/period/one-stderr-fprintf
  unchanged.

## Checked clean (no finding)
- **Feature OFF byte-identical**: `SAGUARO_SM61_Q8IL` default-on but table-gated - type 8 rows come only from
  cc 61's tables (`kIlRows_61` Q8_0 row `native_mmvq.cu:3375`; `kIlRows58_61` `:3425`, registered only for cc
  61 at `:3431`); `kIlArch` has no type 8 in `kIlRows_60`/shared, so P100/sm_7x/8x/12x never take it. With the
  switch off, `native_mmvq_il_rows_for` returns 0 for type 8 (`:3513`, `:3531`) -> `native_mmvq_il_supported`
  false (`:3619`) -> the engine's unchanged `else` (`verify.cpp:1492`) calls `native_mmvq`, exactly pre-diff.
  `kIl1Rows_61` untouched. The only ways type 8 runs with `=0` are the documented test levers (`il_env_rows()`
  `:3520`, parsed before the gate; `native_mmvq_il_tune`).
- **Exactness (re-read against the kernels, not only the test)**: `q8il_dot` (`q8il.hpp:65-67`) is
  `small_q8_dot(Q80Block*)`'s chain (`native_mmvq.cu:763`, `d0*d1*float(sumi)` at `:767`) ==
  `SmallTraits<Q80Block,8>::apply` (`:1117-1126`); `IlQ8_0::apply` feeds `r.v[0]/r.v[1]/r.d0` and
  `x.u(kby,iqs/iqs+1)`/`x.scales(kby)` in that order, same `F::load`, `KBY=1`. The IL walk (`SUB=8`
  `:1708/:1728`, per-v accumulators summed v0..v3 `:1746-1749`, `warp_sum` `:1750`) is the exact per-row walk's
  per-lane kbx (`8w + l/4 + 32m`, `:1190/:1216`, `BPI=32`) + warp-order cross-warp partials (`:1263`) + xor
  tree, with `w=v`. The test's `bm/dl` indexing (`((b*8+p)*cp+c)`, `d[b*cp+c]`) matches the real reader
  `Q81Il<NC,false>::u/scales` (`q8_1_il.cuh:24/:45`) and `cp_of` == `native_q8_1_il_cp`. So the CPU pin is a
  faithful model of both kernels' reduction; the whole-call bitwise gate is `mmvq_il_parity` on the card.
- **Reachability without engine edits**: `g_mmvq_il()` default-on (`verify.cpp:172`); `il_arch_ok()` opens
  sm_61 via `sm61_table_on()` default-on (`native_mmvq.cu:3579/:3590`); the `mm`/head paths gate purely on
  `native_mmvq_il_supported(native_type, n, n_out)` (`verify.cpp:1486/:2430`), so Q8_0 windows and the head
  ride IL on a P40; `xil_` sized `native_q8_1_il_bytes(max_in, max(4,T))` (`:950`) covers up to 8 columns;
  `validate_shape` switches to Q8_0's 32-value block for type 8 (`:3633`); single-column calls never take
  type-8 IL. The engine's row-cap lever (REPORT open Q1) is untouched - reachable, not forced.
- **Locks/threads/stdout**: no locks added (nothing nested); `g_q8il` is a `std::atomic` relaxed `fetch_add`
  with a single `fprintf(stderr)`+`fflush` per message (`native_mmvq.cu:3602-3613`, the house idiom); the
  switch statics are thread-safe C++11 function-local statics. No stdout use in the new code.
- **Generated file**: `git log --name-only 3191ad330..HEAD -- serve engines/qfn/serve` is empty ->
  `serve/qfn_engine.py` and `engines/qfn/serve/server.py` both untouched, so no re-extraction is owed;
  `tools/saguaro/extract_qfn_engine.py` not needed.
- **Tests/bench wiring**: `q8il_rows_test` is the `bf16_bits_test` host pattern (`CMakeLists.txt:1767-1770`);
  `mmvq_il_parity.cpp` Q8_0 cases carry the right geometry (type 8, 32 elems / 34 bytes, scale at byte 0) and
  the `r=0` arm exercises the shipped sm_61 table; `check_tables` (`:308`) pins Q8_0 cells to cc 61 alone and
  the small-matrix zeros; `emit_table`'s `ntypes` change keeps the five old rows' output identical.
- **Docs/paths/secrets**: the SETTINGS Pascal row and CHANGELOG bullet match the code (default on sm_61, `=0`
  opt-out, `SAGUARO_SM61_TABLE=0`/`SAGUARO_MMVQ_IL_WIDE=0` interlocks, INFO line, retune path); the diff adds
  only repo-relative content - no absolute paths outside the worktree, no secrets.

## The manager's GPU list (could not run here - no nvcc/hipcc, no GPU; nothing here was committed by them)
1. Builds: engines/qfn CUDA **sm_61** (the feature), **sm_75** / **sm_86** / **sm_120** regression, and the
   **HIP** build (the two new IL stubs + the now-`STRATA_HD` dot). These are what fix 1/2 actually gate on.
2. ctest per card: `q8il_rows_test` (host) and `mmvq_il_parity` Q8_0 cases **bitwise** (r=0 = shipped sm_61
   table; r 1/2/4 via the tune arm), plus the folder's suite.
3. P40 card work: `mmvq_il_parity --bench --emit-table` at the Q8_0 shapes -> retune `kIlRows_61` /
   `kIlRows58_61` (the shipped cells are design defaults); engine A/B with the token-identity gate
   (`SAGUARO_SM61_Q8IL=0` byte-identical vs `=1`/unset, `SAGUARO_Q8_SM60` kept on, solo / 2 chats / MTP) with
   `native_mmvq_sm61_q8il_taken() > 0` and the `saguaro q8 rows sm61:` line as proof;
   `tools/test_settings_doc`; `tools/check_hip_compat.py` on a ROCm box.
