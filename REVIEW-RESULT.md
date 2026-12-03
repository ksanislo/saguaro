# Code review - S1 P40 Q8_0 batched int8 mat-vec rows (`3191ad330..HEAD`)

Verdict: **FIX-FIRST** - the design and the off-card exactness hold up (re-verified below), but the new
header cannot compile in any CUDA device pass and in the HIP pass too: the manager's first sm_61 build
stops before any card test runs. Both fixes are one line in `include/strata/kernels/q8il.hpp`.

Reviewed `git diff 3191ad330..HEAD` (9 files, the ones the REPORT names) against
`PLAN-s1-p40-qfn-rows.md` / `REPORT-s1-p40-qfn-rows.md`. CPU runs here, one at a time: `q8il_rows_test`
rebuilt and run, g++ `-std=c++17` and `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra` - OK, no warnings,
70 walk cases bitwise + 1e6 dot pairs; `python tools/check_pre75.py` - clean, 167 Pascal-tier sources.
No GPU touched; the diff was read against the kernels it calls (nothing here trusts the test alone).

## Findings

### 1. Blocker - `q8il_dot` has no execution-space qualifier: every CUDA build of native_mmvq.cu fails
- `engines/qfn/include/strata/kernels/q8il.hpp:48` - `inline float q8il_dot(...)`, plain `inline`: nvcc
  gives an unqualified function `__host__` even in the device pass (the rule the whole house follows:
  `dp4a.hpp:28` and `q8_1_finite.hpp:18` mark their bodies `__device__`; `f16_bits.hpp:29` defines the
  `STRATA_HD` `__host__ __device__` macro exactly because a header shared by kernel and CPU test needs it).
- It is called from `__device__` code: `engines/qfn/src/kernels/cuda/native_mmvq.cu:1699`, inside
  `IlQ8_0::apply` (`__device__`, :1692), instantiated by `native_mmvq_il_kernel<IlQ8_0, N, R>` (:1705).
  The device compilation fails with nvcc's standing error "calling a host function from a
  __device__-qualified function is not allowed" - on the sm_61 build (the whole feature) and on the
  sm_75/sm_86/sm_120 regression builds alike. The header's own line 1 ("host and device") says what was
  intended; the qualifier is what is missing.
- Not visible here (no nvcc in this sandbox, and `q8il_rows_test` is host-only), which is exactly why it
  survived four commits: the plan's CPU gate pins the arithmetic, not the compilation. The fix is the
  `f16_bits.hpp` pattern (`STRATA_HD inline float q8il_dot...`) or `__device__` + a host twin; the body's
  arithmetic and order are correct as written (verified against `small_q8_dot`, native_mmvq.cu:756-768).

### 2. High - the HIP device pass takes the same branch and hits `__dp4a` before hip_compat declares it
- `q8il.hpp:27` branches on `defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)`, so hipcc's device
  pass takes it; :31 maps the dot to dp4a.hpp's `STRATA_DP4A`, which in a HIP pass is `__dp4a(...)`
  (`dp4a.hpp:41-43`, and dp4a.hpp's own comment says HIP's `__dp4a` "hip_compat/intrinsics.hpp provides").
  But hipcc has no `__dp4a` name until the hip_compat shim lands: `strata_hip.h:247` `#define __dp4a
  strata_dp4a`, reached only through the shimmed `<cuda_fp16.h>`/`<cuda_runtime.h>` that
  `native_mmvq.cu` includes at :39-40 - *after* q8il.hpp at :28. `q8il_dot` (:49-50) is non-template, so
  the lookup is at definition: the HIP build of native_mmvq.cu fails ("__dp4a" not declared in this scope).
- The REPORT's guard claim (REPORT-s1-p40-qfn-rows.md:68-69, "the new header guards its device branch like
  f16_bits'") does not carry: f16_bits never names a device-only intrinsic, so its guard pattern does not
  cover this.
- IL is CUDA-only by design (`native_mmvq.cu:3648` `#else // HIP: no interleaved path`): qualify the
  branch `defined(__CUDA_ARCH__)` alone, or make the header self-sufficient under HIP. This is separate
  from finding 1 - fixing the qualifier does not fix the HIP name visibility.

### 3. Low - the header's no-contraction comment overstates what the CPU test can prove
- `q8il.hpp:16-17` - "the only float operations are the two multiplications, which --use_fast_math cannot
  fuse": true of the dot itself (a mul-mul chain cannot re-associate), but the two *consumers* differ:
  the per-row kernel does `tmp[j][i] += F::apply(...)` (`native_mmvq.cu:1226`) - a mul+add pair nvcc's
  default `-fmad=true` can fuse - while the IL kernel adds `acc[v][i][c] += o[c]` (:1737) through a
  materialized `float o[NC]` array. Whether both fuse identically is the compiler's choice; the CPU pin
  (`q8il_rows_test.cpp`, built `-ffp-contract=off`, and its two walks are shape-identical so any host
  fusion hits both alike) cannot see the card question. The real gates for it are on the manager's list
  already (`mmvq_il_parity` Q8_0 cases bitwise; the engine's identity gate) - the claim is defensible
  only through them, so the comment should not read as a standalone proof.

### 4. Nit - the INFO line names sm_61 even when the kernel was forced on another card
- `native_mmvq.cu:3638` calls `q8il_note()` for any type-8 IL launch, including a test naming type-8
  rows elsewhere via `SAGUARO_MMVQ_IL_ROWS` (:3472-3502) or `native_mmvq_il_tune` (:3563); the line at
  :3603-3606 then says "saguaro q8 rows sm61:" on a non-61 card. Cosmetic.

## Checked and clean (no finding)
- **Feature OFF byte-identical**: `SAGUARO_SM61_Q8IL=0` answers rows 0 for type 8 in both branches
  (`native_mmvq.cu:3513` 5..8, `:3531` 2..4), so `native_mmvq_il_supported` (:3611-3615) is false and the
  call falls back to `native_mmvq` (:3620-3622) exactly as pre-diff. Non-61 cards take nothing: the
  Q8_0 rows exist only in cc 61's tables (`:3375` `kIlRows_61`, `:3424` `kIlRows58_61` registered at
  :3431), and the new `kIl58Arch` entry adds only type 8 - K-quant/IQ4_XS 5..8 lookups are unchanged
  (`kIlRows58_61` has no other type; cc 61 not being in the list before answered 0 anyway). The only
  ways type 8 runs with `=0` are the documented test-only `SAGUARO_MMVQ_IL_ROWS` (parsed before the
  gate, :3520) and `native_mmvq_il_tune` - named in the hpp contract (native_mmvq.hpp:170-176).
  `kIl1Rows_61` (:3439-3443) untouched: one-column decode keeps its kernels.
- **Exactness of the shipped wiring (re-read against the kernels, not just the test)**: `q8il_dot`
  (q8il.hpp:49-51) is `small_q8_dot(Q80Block..)`'s own chain and order (dp4a(w0,u0,0), dp4a(w1,u1,·),
  `d0 * d1 * float(sumi)`, native_mmvq.cu:756-768) and matches `SmallTraits<Q80Block,8>::apply`
  (:1117-1126) with the same words and `r.d0`/`__low2float` scales; `IlQ8_0::apply` passes them in that
  order (:1694-1699) from `x.u(kby, iqs/iqs+1)`/`x.scales(kby)` on the same block (`KBY = 1`, :1107).
  The IL walk (`SUB = WARP/T = 8`, :1708; `kbx = SUB*(m0+v) + lane/T`, :1728; per-v accumulators summed
  v0..v3, :1746-1749; `warp_sum`, :1750) is the exact multi kernel's per-row walk (kbx = 8w + l/4 + 32m,
  :1190/1216 with `NW = WARPS` in the exact layout, :1506-1524; cross-warp partials added in warp order,
  :1263) with w = v; the test emulates both over the interleave writer's very indexing (:1798-1800 =
  `Q81Il<NC,false>::u/scales`, q8_1_il.cuh:23-46; cp = 2/4/8 = `native_q8_1_il_cp`, native_mmvq.hpp:166).
- **Engine reachability without engine edits**: core/verify.cpp:1486/1527/1761/2430 gate IL purely on
  `native_mmvq_il_supported(w->native_type, n, n_out)`, so Q8_0 windows and the head ride the path on a
  P40; `xil_` is sized for up to 8 columns (verify.cpp:950); `validate_shape` switches to Q8_0's 32-value
  block for type 8 (native_mmvq.cu:3625); single-column calls never take type-8 IL from the tables.
  The engine's own row-cap lever (REPORT open question 1) is indeed untouched - reachable, not forced.
- **Locks / threads / stdout**: no locks added (nothing to nest); the counter is a relaxed atomic
  fetch_add with a single `fprintf(stderr)` per message (:3599-3608, the house idiom, cf. :1288), and the
  new switch/magic-statics (:3460) are thread-safe C++11 statics. No stdout use in the new code.
- **Generated file**: `git log --name-only 3191ad330..HEAD -- serve engines/qfn/serve` is empty -
  `engines/qfn/serve/server.py` and the generated `serve/qfn_engine.py` are both untouched, so the
  REPORT's "no re-extraction owed" holds (extractor `tools/saguaro/extract_qfn_engine.py` not needed).
- **Tests/bench wiring**: `q8il_rows_test` follows the `bf16_bits_test` host pattern
  (engines/qfn/CMakeLists.txt:1768-1770); it compiles the header's host branch and its 1e6 dot pairs pin
  the host dp4a emulation. `mmvq_il_parity.cpp` Q8_0 cases carry the right geometry (type 8, 32 elems /
  34 bytes / scale at byte 0, :74-81); the r = 0 arm exercises the shipped table only where the card has
  one, r 1/2/4 ride `native_mmvq_il_tune` (:142-148), which is how non-61 cards still exercise IlQ8_0;
  `check_tables` (:306-313) pins the Q8_0 cells to cc 61 alone and the small-matrix zeros, matching the
  class boundaries at :3508; `emit_table`'s `ntypes` change (:211, 235, 249, 263) keeps the five old
  rows' output identical. Note (for the manager): the parity FAIL line will fire on every Q8_0 case if
  finding 1's compile fix is skipped - the build fails first, so the suite cannot be the discovery point.
- **Paths/secrets**: the diff adds only repo-relative content; no absolute paths, no secrets; the
  SETTINGS.md row and CHANGELOG bullet match the code (default on sm_61, `=0` opt-out, counters,
  retune path, `SAGUARO_SM61_TABLE=0`/`SAGUARO_MMVQ_IL_WIDE=0` interlocks).

## The manager's GPU list (unchanged from the REPORT, plus the build gate)
Blocking the rest: engines/qfn CUDA builds sm_61 (and sm_75/sm_86/sm_120 regression) and the HIP build
all fail today on findings 1-2; fix q8il.hpp first. Then as the REPORT lists: ctest (`q8il_rows_test`
host, `mmvq_il_parity` Q8_0 cases bitwise, r=0 arm on sm_61), the P40 solo / 2 chats / MTP A/B with the
token-identity gate (`SAGUARO_SM61_Q8IL=0` vs unset, `SAGUARO_Q8_SM60` kept on, `taken() > 0` proof),
`mmvq_il_parity --bench --emit-table` retune into `kIlRows_61`/`kIlRows58_61`, `tools/test_settings_doc`,
`tools/check_hip_compat.py` on a ROCm box.
