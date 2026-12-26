FIX-FIRST

# Review — nc-lane-vector-142 (diff cffda1104728706b68efd5270685da7674bfe411..HEAD)

Rules checked: D-069 (no card product-name dispatch — none in the diff); SPEC-saguaro.md is not present in this worktree, so no other SPEC rule ids are citable here.

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Reuse QFN vector rows, no second copy, repo-only code | done (df85651fe6) — `models/nemochonk/CMakeLists.txt:69-83` compiles QFN's `iq_avx2.cpp`/`iq_avx512.cpp`/`kq_avx2.cpp`/`kq_avx1.cpp`; `models/nemochonk/moe/moe_cpu_lane.cpp:195-197` includes the shared `iq_avx1_kern.inc` |
| 2 | AVX1 / AVX2 / AVX-512 chosen at run time; scalar fallback | missing — dispatch exists, but `detect()` gating is insufficient for the AVX-512 (and AVX2/F16C) kernels it now selects (Finding 1) |
| 3 | Bit-for-bit where integer sums allow; float-order difference stated and bounded in a test | done — `q8k_close` bound, `models/nemochonk/tests/moe_cpu_lane_test.cpp:171-173`; AVX1 measured (report step 3). AVX2/AVX-512 float order unmeasured, but those levels do not run on this PC |
| 4 | Tests: every type, odd lengths, unaligned rows, all levels this PC can run, vs scalar; small `nice`d timing per type stated as one measurement | missing — Q2_K and IQ3_S get neither `vs_core(..., 768, ...)` nor `unaligned()` (Finding 2); timing numbers are in the report only (probe not committed) |
| — | Finish with REPORT-nc-lane-vector-142.md | done (028ea61ba3), but it overstates coverage ("all 12" / "per type" for `unaligned` — Finding 2) |

## Findings

### High

1. **AVX-512 detection is too weak for the kernels now dispatched — illegal-instruction risk.** `models/nemochonk/moe/moe_cpu_lane.cpp:161-162` sets `avx512` from only AVX-512F + AVX-512BW (EBX bits 16, 30) plus the ZMM OS state. QFN's own gate, `engines/qfn/src/kernels/cpu/expert_layout.cpp:72`, additionally requires VL (EBX 31), VBMI (ECX 1) and VNNI (ECX 11). The lane's AVX-512 path (`moe_cpu_lane.cpp:298-300`) calls `iq512x_rows` whenever `iq512x_supported()` passes — that predicate checks only VPOPCNTDQ, `engines/qfn/src/kernels/cpu/iq_avx512.cpp:581-582` — but `iq512x_rows` uses `_mm512_dpwssd_epi32` (VNNI) and `_mm512_permutexvar_epi16` (VBMI), `iq_avx512.cpp:309,339,53`; the fallback `iq512_rows` also uses `_mm512_permutexvar_epi16` (`iq_avx512.cpp:53`). On a real F+BW+DQ CPU without VBMI/VNNI/VPOPCNTDQ (e.g. Skylake-X), `vector_tier_for` (`moe_cpu_lane.cpp:256`) selects `kAvx512` and the first Q8_K row faults with SIGILL instead of falling through to AVX2/AVX1. Same class, smaller: `detect()` (`moe_cpu_lane.cpp:145-160`) never checks F16C (leaf 1 ECX 29, required by QFN's `cpu_avx2_ok()`, `expert_layout.cpp:129`), yet `iq_avx2.cpp:51` and `kq_avx2.cpp:34` use `_mm_cvtph_ps`. Fix: gate the vector tier (not necessarily the MXFP4 `avx512f,avx512bw` tier) on the full QFN ISA sets, or strengthen `detect()` accordingly. Untested here — this PC has no AVX-512 — which is exactly why the dispatch must be right by inspection.

2. **Plan item 4 is not met for 2 of 12 Q8_K types, and the report says it is.** `main()` calls `vs_core` at in 256/512 only for Q2_K and IQ3_S (`models/nemochonk/tests/moe_cpu_lane_test.cpp:473-476`), the `768` geometry only inside the `kq[]` loop (`:486-490`), and `unaligned()` only over `kq[]` (`:492-494`) — `kq[]` (`:482-485`) excludes Q2_K and IQ3_S. `REPORT-nc-lane-vector-142.md:36-38` nevertheless claims `vs_core` at `in 768` for "all 12 Q8_K types" and `unaligned()` "per type". Q2_K/IQ3_S do take the AVX1 include (`moe_cpu_lane.cpp:248-249`), so the missing coverage is the unaligned/odd-window exercise of that kernel, not an untested type. Add them to the `768` and `unaligned()` loops (or split the lists) and correct the report.

### Medium

3. **The bound's headroom is overstated, and AVX2/AVX-512 order is unbounded by measurement.** `moe_cpu_lane_test.cpp:168-170` claims the `2e-3 * max(1, |want|)` bound is "about 10x the measured worst", but the report's own AVX1 numbers (`REPORT-nc-lane-vector-142.md:50-52`) are max rel 1.1e-3 at in 2048 (~1.8x headroom) and ≤0.0015 absolute at in 512 (~1.3x against the `max(1, …)` floor). The bound is therefore tight on AVX1 and extrapolated, not measured, for the AVX2/AVX-512 kernels; if those fail on another machine the first question will be the bound, not the kernels. State the true headroom and, when an AVX2/AVX-512 run happens, re-measure before trusting it.

4. **The relaxed assertion is applied where the scalar row actually runs.** `vs_core` (`moe_cpu_lane_test.cpp:231`) and `tier_identity`/`unaligned` (`:272, :320`) relax to `q8k_close` for any non-scalar tier of any `act_q8_K` type, including Q3_K (scalar on every tier, `moe_cpu_lane.cpp:226-232`) and any `vector_tier_for` fall-through to scalar (e.g. Q4_K/Q6_K with in > 8192). The comments (`:165-170, :249`) claim Q3_K "stays bit for bit", but the test no longer enforces it. Gate the relaxation on the tier actually selected for the type, or accept the weaker claim in the comments.

### Low

5. **Duplicate-symbol hazard, latent.** `moe_cpu_lane.cpp:63-73` defines `strata::kernels::cpu::iq256_gather_setting` and `cpu_gather_fast_here` as strong symbols; `expert_layout.cpp:211,242` defines the same two. No target in `models/nemochonk` links `strata_kernels_cpu` today, so nothing breaks now, but the first executable linking both `nemochonk_moe` and `strata_kernels_cpu` will fail to link. Make the lane's copies weak, or document the constraint where the probes are defined.

6. **Misattributed flag.** `models/nemochonk/CMakeLists.txt:77-78` adds `-ffp-contract=off` to `iq_avx512.cpp` "as the root maya_kernels_cpu build does", but `engines/qfn/CMakeLists.txt:2998-2999` (the `strata_kernels_cpu` build) does not set it. The flag itself is harmless and conservative; the comment should not cite a source that does not have it. Similarly, `CMakeLists.txt:64-66`'s claim that the `iq256_rows_v(0, …)` plain form keeps "the same bits" is only true against the plain (non-EX) form — `iq256x_rows` (EX) is the ggml-order one (`engines/qfn/include/saguaro_qfn/kernels/cpu/iq_avx2.hpp:26-28`); the lane's choice is fine, the wording is loose.

## Checked, no finding

- Feature OFF: `NEMOCHONK_LANE_VECTOR=0` (`moe_cpu_lane.cpp:234-243`) returns `kScalar` before any kernel; the scalar loop at `:344-351` is the base code unchanged. Ran the test binary with it set: 5446 checks, 0 failed.
- No second copy of any kernel; `ggml_table_f32_f16` provision (`moe_cpu_lane.cpp:46-55`) is weak and filled from `f16_to_f32` before `main`; `bsums` packing (`:290-294`) matches `moe.hpp`'s derivation.
- No locks, threads, or stdout interleaving added; `vector_on()` is a thread-safe function-local static, one stderr line only when the env var is explicitly set. `serve/qfn_engine.py` untouched; no secrets; no paths outside the repo (CMake uses `PROJECT_SOURCE_DIR`).
- D-069: no card product-name dispatch in the diff.

## Verification run (this worktree, CPU only, no GPU)

- `cmake --build scratch/build --target nemochonk_moe_cpu_lane_test --clean-first -j6` — clean, all four QFN TUs compile and link (one benign `extern`+initializer warning at `moe_cpu_lane.cpp:47`).
- `ctest -R "^nemochonk_moe_cpu_lane_test$"` and direct runs with and without `NEMOCHONK_LANE_VECTOR=0` — 5446 checks, 0 failed, tiers "scalar avx1".
- CUDA build of the changed target: `cmake -B scratch/build-cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` then `cmake --build scratch/build-cuda --target nemochonk_moe -j6` — built and linked (sm_70 is rejected by CUDA 13.1, hence 75; build only, no GPU run).
- HIP check: not run — the diff touches no `.cu`/HIP file (`git diff --name-only` shows only `models/nemochonk/CMakeLists.txt`, `moe_cpu_lane.{cpp,hpp}`, `tests/moe_cpu_lane_test.cpp`, and the report), so no file has a HIP part to syntax-check.

## GPU / other-machine work left for the manager

- Run `nemochonk_moe_cpu_lane_test` on AVX2 and AVX-512 CPUs (the AVX2/AVX-512 rows are compile/link-checked only here), after Finding 1 is fixed, and re-measure the `q8k_close` bound there.
