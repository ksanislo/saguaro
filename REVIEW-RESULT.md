MERGE

# Review — nc-lane-vector-142 (diff cffda1104728706b68efd5270685da7674bfe411..HEAD, re-review after FIX-FIRST fixes)

Rules checked: none touched
D-069: no card product-name dispatch in the diff (checked separately; SPEC-saguaro.md is not present in this worktree, so no other SPEC rule ids are citable here).

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Reuse QFN vector rows, no second copy, repo-only code | done (df85651fe6) — `models/nemochonk/CMakeLists.txt:70-84` compiles QFN's `iq_avx2.cpp`/`iq_avx512.cpp`/`kq_avx2.cpp`/`kq_avx1.cpp`; `models/nemochonk/moe/moe_cpu_lane.cpp:219-223` includes the shared `iq_avx1_kern.inc` |
| 2 | AVX1 / AVX2 / AVX-512 chosen at run time; scalar fallback | done (df85651fe6, gate fix 52b93fc4e3) — `vector_tier_for` at `models/nemochonk/moe/moe_cpu_lane.cpp:392-401` falls through tiers to the scalar row; `vec_*` gates at `:138-178` now require the full QFN ISA sets (Finding 1, verified below) |
| 3 | Bit-for-bit where integer sums allow; float-order difference stated and bounded in a test | done — `q8k_close` at `models/nemochonk/tests/moe_cpu_lane_test.cpp:173-175`, headroom restated truthfully (fix 2ad98fe32d); AVX1 measured in the report, AVX2/AVX-512 re-measure noted as other-machine work, not a GPU item |
| 4 | Tests: every type, odd lengths, unaligned rows, all levels this PC can run, vs scalar; small `nice`d timing per type as one measurement | done (fix 468477576c) — all 12 Q8_K types get `vs_core(..., 768, 256)` (`:482, 485, 498`) and `unaligned()` (`:503-505`); timing in `REPORT-nc-lane-vector-142.md:53-55` |
| — | Finish with REPORT-nc-lane-vector-142.md | done (028ea61ba3, bound note corrected 2ad98fe32d) |

## Previous FIX-FIRST findings — re-verified

1. **AVX-512/AVX2 detection too weak** — fixed. `detect()` (`moe_cpu_lane.cpp:158-178`) now gates `vec_avx512` on F+BW+VL (EBX 31) + VNNI (ECX 11) + VBMI (ECX 1) + F16C + ZMM state, matching `engines/qfn/src/kernels/cpu/expert_layout.cpp:42-86`'s `cpu_avx512_ok()` plus F16C for `iq_avx512.cpp`'s `_mm_cvtph_ps`; `vec_avx2` requires AVX2+FMA+F16C, matching `cpu_avx2_ok()` (`expert_layout.cpp:111-130`). VL also covers the 256-bit popcount in `iq512x_rows`, which `iq512x_supported()` (`iq_avx512.cpp:581-583`) itself does not check. MXFP4 keeps its weaker `tier_ok()` gate; dispatch uses `vector_tier_ok()` (`:186-194`). Bit positions verified against CPUID leaf 7.
2. **Plan item 4 missing for Q2_K/IQ3_S** — fixed: `vs_core(..., 768, ...)` and `unaligned(...)` added for both (`moe_cpu_lane_test.cpp:482, 485, 504-505`); all 12 types covered.
3. **Bound headroom overstated** — fixed: comment at `moe_cpu_lane_test.cpp:163-172` now states ~1.8x (in 2048) / ~1.3x (in 512) and that AVX2/AVX-512 order is unmeasured; report updated the same way (`REPORT-nc-lane-vector-142.md:59-66`).
4. **Relaxed assertion where scalar row runs** — fixed: `vector_tier_for(int, uint32_t, size_t)` is public (`moe_cpu_lane.hpp:42-48`, defined `:392-401`) and `vs_core` (`:237-238`), `tier_identity` (`:279, 296`) and `unaligned` (`:327`) gate `q8k_close` on the tier actually selected, per up/down contraction. Q3_K and fall-throughs stay bit-for-bit.
5. **Duplicate-symbol hazard** — fixed: lane's `iq256_gather_setting` / `cpu_gather_fast_here` are weak (`moe_cpu_lane.cpp:66, 74`); `nm` on the built archive confirms both as `W` (and `ggml_table_f32_f16` as `V`). Semantics match `expert_layout.cpp:211-262` (conservative `false` for the gather probe).
6. **`-ffp-contract=off` misattributed** — fixed: `models/nemochonk/CMakeLists.txt:63-70` now states it is the lane's own conservative choice, not QFN's; plain-form wording corrected at `:64-66` and `moe_cpu_lane.cpp:321`.

## Checked, no finding

- Feature OFF: `vector_on()` (`moe_cpu_lane.cpp:259-268`) returns `kScalar` before any kernel; the scalar loop at `:359-367` is the base code unchanged. Ran the test binary with `NEMOCHONK_LANE_VECTOR=0`: 5738 checks, 0 failed.
- No second copy of any kernel; `ggml_table_f32_f16` provision (`:47-55`) is weak and filled from `f16_to_f32` before `main`; `bsums` packing (`:307-311`) matches `moe.hpp`'s derivation.
- No locks, threads, or stdout interleaving added; `vector_on()` is a thread-safe function-local static, one stderr line only when the env var is explicitly set. `serve/qfn_engine.py` untouched; no secrets; no paths outside the repo in the diff (CMake uses `PROJECT_SOURCE_DIR`).

## Verification run (this worktree, CPU only, no GPU)

- `cmake --build scratch/build --target nemochonk_moe_cpu_lane_test --clean-first -j6` — clean (one benign `extern`+initializer warning at `moe_cpu_lane.cpp:47`, as before); direct run: **5738 checks, 0 failed** (tiers `scalar avx1`); `NEMOCHONK_LANE_VECTOR=0`: 5738 checks, 0 failed.
- CUDA build of the changed target (build only, no GPU run): `cmake -B scratch/build-cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, then `cmake --build scratch/build-cuda --target nemochonk_moe -j6` — built and linked.
- HIP: no changed file has a HIP part (diff is `.cpp`/`.hpp`/`.txt`/reports only; `moe_gpu.cu` unchanged). Configured once via `tools/hip_syntax_check.py`'s own `prepare`/`run_configure` (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, 678-entry `compile_commands.json`) and ran `-fsyntax-only` with the recorded flags on the only changed-file entry, `models/nemochonk/moe/moe_cpu_lane.cpp` — exit 0. The full 668-file sweep was not run, per instructions.

## Other-machine work left for the manager (not a card)

- Run `nemochonk_moe_cpu_lane_test` on AVX2 and AVX-512 CPUs (those TUs were compile/link-checked only here), and re-measure the `q8k_close` bound there first (~1.8x headroom on AVX1; AVX2/AVX-512 float order unmeasured).
