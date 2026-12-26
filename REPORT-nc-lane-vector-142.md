# REPORT — nc-lane-vector-142: Q8_K vector rows in the CPU lane

Base `saguaro/q1-nc-ram-experts-142`, CPU only, no GPU run. Commits: steps 1–2
`df85651fe6`, step 3 `c606957ef1`, step 4 `4a075408d9`.

## What changed

- `models/nemochonk/moe/moe_cpu_lane.cpp:47-51,64-72` — `ggml_table_f32_f16` provided
  at file scope, weak, filled once from `moe.hpp`'s `f16_to_f32` (ggml-cpu is not linked
  into `nemochonk_moe`; `kq_avx1.cpp`'s `h2f` reads it); `iq256_gather_setting` /
  `cpu_gather_fast_here` probes for `iq_avx2.cpp` (conservative `false` — the lane calls
  only the plain `iq256_rows_v(0, …)` form; `expert_layout.cpp` itself is not compiled,
  its other entry points pull hadamard / q2_0 / act_quant TUs).
- `models/nemochonk/moe/moe_cpu_lane.cpp:190-196` — the shared AVX1 include
  `include/saguaro/kernels/cpu/iq_avx1_kern.inc` (GCC/Clang x86 only).
- `models/nemochonk/moe/moe_cpu_lane.cpp:252-318` — `vector_tier_for` (highest tier ≤
  requested with a kernel for the type, else scalar; Q3_K scalar on all tiers) and
  `vector_rows`: packs the lane's `ac`/`ad` into one scratch `block_q8_K` array per call
  (`bsums` derived from the codes), runs the QFN rows, applies `relu2_one` after the raw
  dot. QFN rows write absolute rows, so a full-size scratch is used when `r0 != 0`
  (copy-back gated off for the window-relative AVX1 include). `NEMOCHONK_LANE_VECTOR`
  (default on, `0` forces scalar, read once, one log line when explicitly set) gates it.
- `models/nemochonk/moe/moe_cpu_lane.cpp:342` — `rows_tier`'s Q8_K branch takes the
  vector rows first, scalar `qrow_dot` as fallback.
- `models/nemochonk/CMakeLists.txt:70-84` — `engines/qfn`'s `iq_avx2.cpp`,
  `iq_avx512.cpp`, `kq_avx2.cpp`, `kq_avx1.cpp` compiled into `nemochonk_moe`
  (x86 GCC/Clang only), per-file ISA flags as `engines/qfn/CMakeLists.txt`
  (`SAGUARO_AVXVNNI=0` on iq_avx2, `-ffp-contract=off` on iq_avx512). No second copy of
  any kernel. MSVC / non-x86: scalar rows.
- `models/nemochonk/moe/moe_cpu_lane.hpp` — docs: MXFP4 bit-identical, Q8_K vector rows
  within a float-order bound.
- `models/nemochonk/tests/moe_cpu_lane_test.cpp:171-173,231-237,272-288` — `q8k_close`
  bound (`2e-3 * max(1, |want|)`) for vector tiers vs scalar/core; MXFP4 and the scalar
  tier stay bit-for-bit. Also fixed a latent test bug: `yup`/`ydp` filled for all 8 slots
  from `nt`-sized vectors (loop bound `nt` now).
- `models/nemochonk/tests/moe_cpu_lane_test.cpp` (step 4) — `vs_core` at `in 768` for all
  12 Q8_K types; `unaligned()` per type: weights one byte into a padded buffer, outputs
  one float in, odd window `[1, 127)`, vector tiers vs scalar.

Coverage: Q2_K AVX1; Q3_K scalar; Q4_K/Q6_K AVX2 `kq256` / AVX1 `kq128` (in ≤ 8192);
Q5_K AVX1; IQ2_XXS/XS, IQ2_S, IQ3_XXS, IQ3_S AVX-512 `iq512x` / AVX2 `iq256x` / AVX1;
IQ1_S AVX1; IQ4_XS AVX2 `iq256` plain / AVX1.

## Tests

- `nice -n 10 ctest --test-dir scratch/build -R "^nemochonk_moe_cpu_lane_test$"`: **100%,
  5446 checks, 0 failed** (CPU here: Xeon E5-2660 v2, tiers scalar + AVX1).
- ASan build (`scratch/build-asan`) clean after the window/copy-back fix (511 FAILs
  before the bound landed were the expected float-order mismatches, not memory errors).
- Accuracy (step 3, AVX1 tier vs scalar, in 256..2048, nt 1..8, full and sub windows):
  max |diff| 0.0097 at in 2048 (rel ≤ 1.1e-3), ≤ 0.0015 at in 512; integer sums exact
  throughout. Q3_K bit-for-bit (scalar).
- Timing (one measurement, `nice -n 10`, scratch probe, in = out = 1024, nt = 8, down,
  20 reps): AVX1 0.64–1.11 ms vs scalar 7.3–15.1 ms per type; Q3_K unchanged
  (19.4 vs 20.0 ms, scalar-only).

## Still needs another machine (not a card — no GPU was involved)

- AVX2 / AVX-512 execution: this PC has AVX only, so those TUs were compile/link-checked
  only. Run `nemochonk_moe_cpu_lane_test` on an AVX2 and an AVX-512 CPU (the bound test
  exercises `iq256x` / `iq512x` / `kq256` there; `tier_identity` and `vs_core` then cover
  those tiers), and re-measure the `q8k_close` bound there first: on AVX1 the bound has
  only ~1.8x headroom over the worst measured diff, and AVX2 / AVX-512 float order is
  unmeasured here. The AVX-512 TU's `-ffp-contract=off` is the lane's own (not QFN's) and
  the `iq512x_supported` VPOPCNTDQ check is QFN's, unchanged.
- `kq128` on AVX1 for in > 8192 falls back to scalar by design (QFN's `kq128_supported`
  limit); only matters for very long contexts.
