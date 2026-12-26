# FIX-REPORT — nc-lane-vector-142 review fixes

Review: `REVIEW-RESULT.md` (diff `cffda11047..bdfe2566f7`, FIX-FIRST). Every finding
fixed, one commit each; CPU-only work, no GPU used at any point (no engine, no
CUDA/HIP test binary, no `nvidia-smi`).

| # | Finding | What changed |
|---|---------|--------------|
| 1 (High) | AVX-512 detection too weak for the kernels now dispatched (F+BW only; `iq512x_rows`/`iq512_rows` need VBMI/VNNI/F16C, `iq512x_supported()` only checks VPOPCNTDQ); AVX2 path missing F16C | `models/nemochonk/moe/moe_cpu_lane.cpp:124-192` — split the gates: `Cpu` now carries `vec_avx1/vec_avx2/vec_avx512` alongside the MXFP4 `avx1/avx2/avx512`. `detect()` requires for the vector tiers: AVX1: SSSE3+SSE4.2; AVX2: AVX2+FMA+F16C (QFN `cpu_avx2_ok()`); AVX-512: F+BW+VL+ECX VNNI+VBMI+F16C+ZMM state (QFN `cpu_avx512_ok()` + `iq_avx512.cpp`'s F16C `h2f`). VPOPCNTDQ is deliberately not a gate — `iq512x_supported()` re-checks it and the non-x fallback needs no popcount. `vector_tier_for()` now uses the new `vector_tier_ok()` instead of `tier_ok()`, so an F+BW-only CPU falls through to AVX2/AVX1 instead of faulting. MXFP4 tiers keep their weaker, correct gate. Commit `52b93fc4e3`. |
| 2 (High) | Plan item 4 unmet for Q2_K/IQ3_S (no `vs_core` at `in 768`, no `unaligned()`); report overstated coverage | `models/nemochonk/tests/moe_cpu_lane_test.cpp:482,485,504-505` — added `vs_core(Q2_K/IQ3_S, 768, 256)` and `unaligned(Q2_K)` / `unaligned(IQ3_S)`. All 12 Q8_K types now get `in 768` and `unaligned()`; the report's "all 12 / per type" claim is now true, so the report needed no correction on this point. Commit `468477576c`. |
| 3 (Medium) | `q8k_close` headroom overstated ("about 10x the measured worst") | `models/nemochonk/tests/moe_cpu_lane_test.cpp:163-172` — restated with the measured numbers: ~1.8x headroom over the 1.1e-3 rel worst at `in 2048`, ~1.3x over the absolute floor at `in 512`; tight on AVX1 and unmeasured for AVX2/AVX-512, re-measure there before trusting it. The bound value (`2e-3 * max(1, \|want\|)`) is unchanged. Also added the re-measure note to `REPORT-nc-lane-vector-142.md:59-66`. Commit `2ad98fe32d`. |
| 4 (Medium) | Relaxed assertion applied where the scalar row actually runs (Q3_K, fall-throughs) | Exposed the real dispatch: `vector_tier_for(int, uint32_t, size_t)` declared in `models/nemochonk/moe/moe_cpu_lane.hpp:42-48`, defined at lane scope in `models/nemochonk/moe/moe_cpu_lane.cpp:392-404` (was anonymous-namespace only). Tests now gate `q8k_close` on `vector_tier_for(...) != kScalar` — separately for up (`in`) and down (`out`) contractions in `vs_core`, and in `tier_identity` (loop and default-tier check) and `unaligned`. Scalar fall-throughs (Q3_K, `kq128` `in > 8192`, `NEMOCHONK_LANE_VECTOR=0`) are again bit-for-bit enforced. Verified with `NEMOCHONK_LANE_VECTOR=0`: 5738 checks, 0 failed. Commit `6da560191b`. |
| 5 (Low) | Duplicate-symbol hazard: lane's `iq256_gather_setting` / `cpu_gather_fast_here` strong vs `expert_layout.cpp`'s | `models/nemochonk/moe/moe_cpu_lane.cpp:66,74` — both lane definitions are now `__attribute__((weak))`, so a link taking both `nemochonk_moe` and `strata_kernels_cpu` resolves to QFN's strong versions. Verified with `nm`: both symbols show as `W`. Commit `d40abaeb77`. |
| 6 (Low) | Misattributed flag: `-ffp-contract=off` "as the root maya_kernels_cpu build does" (QFN's `strata_kernels_cpu` does not set it); "plain form: same bits" wording | `models/nemochonk/CMakeLists.txt:63-70` — flag kept (harmless/conservative, prevents mul+add contraction in that TU) but the comment now says it is the lane's own choice, not QFN's; the plain-form comment now says the plain form matches the plain (non-EX) `iq256_rows`, not ggml's order (`iq256x_rows`). Same loose "same bits" wording fixed at `models/nemochonk/moe/moe_cpu_lane.cpp:321`. Commit `5445ced73a`. |

No finding was declined. No other nits were left open: the benign
`extern`+initializer warning at `moe_cpu_lane.cpp:47` pre-dates this review and is
unrelated to the findings (the `extern "C"` weak table must keep its initializer to
be filled before `main`); left as-is.

## Verification (CPU only, this worktree)

- `cmake --build scratch/build --target nemochonk_moe_cpu_lane_test -j6` — clean
  (pre-existing `ggml_table_f32_f16` warning only).
- `nice -n 10 ctest --test-dir scratch/build -R "^nemochonk_moe_cpu_lane_test$"` —
  **5738 checks, 0 failed** (was 5446; +292 from Finding 2), tiers `scalar avx1`
  on this Xeon E5-2660 v2, both with vector rows on and with
  `NEMOCHONK_LANE_VECTOR=0`.
- CUDA (build only, no GPU run): `cmake -B scratch/build-cuda
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75`, then `cmake --build scratch/build-cuda
  --target nemochonk_moe -j6` — built and linked.
- HIP: not run — no file changed by these fixes (or by the branch) has a HIP part
  (`git diff --name-only bdfe2566f7..HEAD`: `REPORT-nc-lane-vector-142.md`,
  `models/nemochonk/CMakeLists.txt`, `moe_cpu_lane.{cpp,hpp}`,
  `tests/moe_cpu_lane_test.cpp` — no `.cu`/`.hip` file), so there is nothing to
  syntax-check.

## Left for the manager (other machine, not a card)

- Run `nemochonk_moe_cpu_lane_test` on AVX2 and AVX-512 CPUs — the AVX2/AVX-512
  rows are compile/link-checked only here (this PC has AVX only). Finding 1's
  gate is right by inspection against QFN's `cpu_avx2_ok()` / `cpu_avx512_ok()`,
  but it has not executed there; run it before trusting the dispatch, and
  re-measure the `q8k_close` bound there first (Finding 3).
- AVX-512 VPOPCNTDQ-only CPUs (no VL/VNNI/VBMI) will now fall through to AVX2
  for IQ types by design, matching QFN's own gate — confirm that is acceptable
  when the first AVX-512 run happens.
