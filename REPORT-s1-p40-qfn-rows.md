# S1 - P40 (sm_61): QFN batched int8 mat-vec rows - report

Plan: `PLAN-s1-p40-qfn-rows.md` (Saguaro 1.2.9/1.2.10). Branch `saguaro/q1-s1-p40-qfn-rows` from dev `3191ad330`.
Four step commits + this report. No GPU touched, no path outside the worktree; every run below is CPU-only.

## The finding (plan step 1: find the sm_61 decode mat-vec / expert paths)

The verify window is where the plan's "2..8 rows (the decoding chats + MTP draft rows)" live: `core/verify.cpp`
runs a window's `n` rows through the projections and the head, and when `native_mmvq_il_supported` answers true it
builds the interleaved q8_1 copy and calls `native_mmvq_il` (the IL family: one weight-block load, one dp4a chain
per column). What the sources showed on sm_61 (P40), cross-checked against `ref/SURVEY-single-card-20261203.md`
and the A2 audit (`git show da5717d9e`):

| sm_61 decode mat-vec path | batched-row state before this work |
|---|---|
| IQ3_S/IQ2_S/... experts (`iq_kernels.cu iq_mmvq`) | multi-column decode-once kernels (`mmvq_multi_kernel`, Split load/apply) already load each weight block once per block of rows and are on for the Split types; grouped experts run the P40-measured mode 8 (tokens inside the k loop) |
| K-quant / IQ4_XS dense (`native_mmvq.cu IL family`) | on by default on 6.1 via `kIlRows_61` - but only for 2..4 columns; the 5..8-column IL table (`kIlRows58_*`) existed only for sm_120 |
| **Q8_0 dense projections + head** (the P40 QFN model's dense type - Unsloth files keep attention, SSM and the shared expert Q8_0) | **not in the IL family at all**: 2..8-row window calls fell to `native_mmvq`'s multi kernel, each column re-reading its activation words per weight row, while single-column decode rides the packed `q8sm60` kernel (`SAGUARO_Q8_SM60=1`, what the setup writes for all-sm_6x PCs) |

So the missing piece the plan asks for is the Q8_0 multi-row dp4a kernel (and its 2..8-column sm_61 table cells).

## What changed (commits)

1. `161ac12f0` - `engines/qfn/include/strata/kernels/q8il.hpp`: the Q8_0 per-column dot (`q8il_dot`), `small_q8_dot`'s
   own expression (two `__dp4a`, the int32 chain, `d0 * d1 * float(sumi)`), host and device (host: the byte-wise
   signed form dp4a.hpp references; fp16 via `f16_bits.hpp`'s exact `f32_from_f16`; no f32 add, so no contraction
   difference). `engines/qfn/src/kernels/q8il_rows_test.cpp` (CPU, ctest-wired): emulates the IL kernel's walk and
   the exact multi kernel's walk (lane-strided `kbx`, warp-order partials, xor tree) over the interleave copy's very
   indexing, per column 2..8, and requires bitwise equality; the dot against a byte-wise scalar reference.
   `engines/qfn/CMakeLists.txt`: `q8il_rows_test` as a host-only ctest (the `bf16_bits_test` pattern).
2. `e3c77549a` - the kernel and wiring (`engines/qfn/src/kernels/cuda/native_mmvq.cu`,
   `include/strata/kernels/native_mmvq.hpp`): `IlQ8_0` (SmallTraits<Q80Block,8> load + `q8il_dot` per column),
   `native_mmvq_il_supported`/`native_mmvq_il` take type 8 (n_in validated by its 32-value block), `kIlRows_61`
   gets the Q8_0 row (2 rows a warp from `n_out >= 2048`, small matrices 0) and the new `kIlRows58_61` its 5..8
   -column cells. Switch `SAGUARO_SM61_Q8IL`: unset = on on cc 6.1 (arch-kernels rule; the tables carry Q8_0 rows
   for 6.1 only, so no other card takes the kernel), `=0` byte-identical opt-out, `=1` forces the choice (tests can
   name rows elsewhere via `SAGUARO_MMVQ_IL_ROWS` / `native_mmvq_il_tune`). INFO counters: `saguaro q8 rows sm61:`
   on the first take and every 8192, `native_mmvq_sm61_q8il_enabled()/taken()`. HIP: stubs (IL stays CUDA-only).
   The table cells are design defaults, commented as such: every cell is bitwise (so they are speed alone), and the
   P40 `mmvq_il_parity --bench --emit-table` run retunes them.
3. `1067b3a76` - the bench (plan's "bench tool on CPU-side shapes" - host-generated shapes, no model):
   `engines/qfn/src/kernels/mmvq_il_parity.cpp` gets eight Q8_0 cases at the engine's shapes (2560x10240,
   2560x12288, 6144x2560, 2560x6144, 2560x2560, 2560x512, head 2560x151936, odd 2560x2051), bitwise-checked for
   T 1..8 x rows 0/1/2/4 (r = 0 exercises the shipped table), timed by `--bench`, table-printed by `--emit-table`;
   `check_tables` pins Q8_0 cells to cc 61's tables alone.
4. `8da09d7bf` - `docs/SETTINGS.md` (Pascal block row) + CHANGELOG 1.2.9 draft bullet.

`engines/qfn/serve/server.py` untouched, so **no `serve/qfn_engine.py` re-extraction is owed**.

## Exactness design

Bitwise per row by construction, not by tolerance: `q8il_dot` is the expression `small_q8_dot` and
`SmallTraits<Q80Block, 8>::apply` already use (same dp4a chain order, same `d0 * d1 * float(sumi)`); the IL
kernel's k-order (SUB=8 chunks, `acc[v]` added in warp order, xor tree) is the same per-lane walk and cross-warp
grouping as the exact multi kernel's (warp w, lane l: `kbx = 8w + l/4 + 32m`, partials w0+w1+w2+w3) -
`q8il_rows_test` emulates both walks and compares float bits for columns 2..8 x blocks-per-row {1,7,31,32,33,65,
100,128,129,256} (guarding partial chunks and short rows) plus 1e6 dot pairs. On the card `mmvq_il_parity`'s
Q8_0 cases pin the real kernel, and the engine's own A/B gate (greedy identity) rides the sweep.

## Tests run here (CPU only, one at a time)

- `q8il_rows_test`: g++ -std=c++17 and -std=c++20, -O2 -ffp-contract=off -Wall -Wextra -Iengines/qfn/include -
  70 IL-vs-per-row cases bitwise, dot == scalar reference, **OK** (warning-free; re-run after the final commit).
- `python tools/check_pre75.py` (the tool the plan names): **clean** - 167 Pascal-tier sources, the modified
  native_mmvq.cu among them (the kernel adds `__dp4a` only, sm_61's own; run before the last commit and again
  after - docs-only in between).
- Not run here (plan does not name them; on the manager's list): `tools/test_settings_doc`-style SETTINGS checks,
  any ctest/CMake build.
- Correction after the review, in place of this report's first claim about the new header's guard: it did *not*
  guard its device branch like f16_bits' - taking f16_bits' `|| __HIP_DEVICE_COMPILE__` handed hipcc's device pass
  dp4a.hpp's `__dp4a` before hip_compat declares it (q8il.hpp is included at native_mmvq.cu:28, the shimmed
  `cuda_fp16.h`/`cuda_runtime.h` only at :39-40), and `q8il_dot` was plain `inline`, i.e. host-only in every CUDA
  device pass: both builds of native_mmvq.cu failed. Fixed in the review-fix commits - `afbacc28f` (the
  `STRATA_HD` qualifier) and `f59701e32` (the branch is CUDA's `__CUDA_ARCH__` alone, the byte-wise fallback
  `STRATA_HD` so a HIP device pass can compile it); HIP compiles only the IL stubs, as it always did.
  `tools/check_hip_compat.py` was run after the fix (it reads sources and needs no ROCm): clean.

## The manager's list (no nvcc in this sandbox - all GPU work stays with the manager)

Builds: engines/qfn CUDA **sm_61** (P40 box, CUDA 12.x - the whole point), **sm_75** and **sm_86/120**
regression (nothing changes there by default; `mmvq_il_parity` on those cards exercises IlQ8_0 only via the tune
arm), **HIP** (the two new stubs must compile). ctest on each: `q8il_rows_test` (host), `mmvq_il_parity`
(Q8_0 cases bitwise; on sm_61 the r=0 arm exercises the shipped table), plus the folder's suite.

Card tests on the P40 (the plan's: solo / 2 chats / MTP):
1. `mmvq_il_parity` + `--bench --emit-table` at the Q8_0 shapes; paste the measured rows into `kIlRows_61` /
   `kIlRows58_61` (the shipped cells are design defaults).
2. Engine A/B with the token-identity gate: `SAGUARO_SM61_Q8IL=0` (must be byte-identical to the pre-worktree
   build), `=1`/unset (greedy identity + tok/s, solo / 2 chats / MTP), and with `SAGUARO_Q8_SM60=1` kept on - the
   window's Q8_0 calls then run IL while single-column decode rides the packed kernel, which is the shipped
   combination; also the IL-off/`Q8_SM60`-off arm for reference. `native_mmvq_sm61_q8il_taken() > 0` and the
   `saguaro q8 rows sm61:` line prove the kernel ran (since the review's nit fix `9ba927231` the line names the card
   that took it, so a test forcing type-8 rows on another card prints `cc86`-style instead of `sm61`).
3. `tools/test_settings_doc`, `tools/check_hip_compat.py` on a box with ROCm.

## Open questions

1. The engine's batched-row cap ("about 1 here, ~4 on the T4s" in the survey): this work makes 2..8-row Q8_0
   mat-vecs efficient on the P40, but a per-family row cap is an engine-policy lever the plan does not touch -
   if the window never exceeds one row on sm_61, the kernel waits for that lever.
2. Which wins on the P40 between IL-Q8_0 and the packed `q8sm60` kernel is card-measured territory (they overlap
   as `SAGUARO_SM61_Q8ROWS1` does; the SETTINGS row and this report say so).
3. The shipped Q8_0 cells and the 5..8-column `kIlRows58_61` are design defaults (R=2 from the K-quant 2048+
   classes) - the card run retunes; if it says off everywhere, `=0` or zeroing the cells is the answer.
4. One-column Q8_0 IL (`kIl1Rows_61`) deliberately untouched - small shapes and a different copy cost; the bench's
   T=1 rows now show whether it is worth its own step.
5. K-quant 5..8-column cells for 61 stay 0 (no P40 measurement exists; the emitted table can fill them later).
