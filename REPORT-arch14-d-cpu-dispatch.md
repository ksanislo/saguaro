# REPORT — arch14-d-cpu-dispatch (1.4 phase 1 design: runtime CPU dispatch)

**Task:** carry out `PLAN-arch14-d-cpu-dispatch.md` — design docs/design/arch14/D-cpu-dispatch.md (runtime CPU
dispatch so one x86-64 binary serves AVX1..AVX-512/VNNI/VBMI: function multiversioning vs per-ISA TUs +
dispatch table, cpuid probe once, the affected kernels, how tests cover every path, Windows (clang-cl) +
Linux + macOS). DESIGN ONLY per the plan: no builds, no GPU runs, commit the doc.

**Base:** `saguaro/dev` @ `ec20e9978` (branch `saguaro/q1-arch14-d-cpu-dispatch`).

## What changed

One new file, `docs/design/arch14/D-cpu-dispatch.md` (438 lines), committed at a named path
(`12a7ce3d7`). No code, no build files, no tests touched. The design's shape:

- **§3 mechanism choice:** per-ISA TUs + one dispatch table (the existing P1/P2 hybrid, generalised) over
  compiler function multiversioning (`target_clones`/IFUNC). FMV rejected on four grounds: IFUNC is
  Linux/ELF-only (no macOS, no Windows COFF; MSVC/cl has no FMV at all), the Windows host-compiler story
  (cl + icx `/clang:` fixups, ROCm clang++), the dispatch policies a load-time resolver cannot express
  (DS4 MX's measured `pick_tier()`, the per-core `cpu_gather_fast_here()` CPUID 0x1Ah check), and
  auditability (`check_isa_guard.py`'s static proof that wide code is gated).
- **§4 D-2:** one `cpu_caps` singleton — CPUID read once (leaves 0/1/7/7.1/0x1Ah + one XGETBV), env caps
  (`SAGUARO_FORCE_ISA`, `SAGUARO_FORCE_AVX2`) applied at init, the six existing parallel probe families
  (maya/qfn `expert_layout.cpp`, `iq_isa`, `detect()`/`pick_tier()`, `tier_mask()`, `isa_level()`) become
  projections of it; `SAGUARO_FORCE_ISA` widened from qfn-only to maya + the model engines; the per-core
  gather check and the arm64 cpuid-shim behaviour stay as they are.
- **§5 D-3:** the tier ladder (scalar / SSE4.2+POPCNT / AVX1 / AVX2+FMA+F16C / AVX-512 F,BW,VL,DQ / +VNNI(+VBMI))
  with VNNI-256, VBMI2, VPOPCNTDQ, BMI2, F16C as feature bits; measured picks may land below the CPUID
  maximum, never above it.
- **§6 affected kernels:** every family from the cpu-simd inventory (shared `maya_kernels_cpu`, qfn
  `strata_kernels_cpu`, DS4/Hy4/MM3/IK2/Ling rows, aarch64/Metal) with its 1.4 handling; `native_expert.cpp`
  (`pick_rows():106`) named as the dispatch model both roots generalise.
- **§7 the work:** the two unprobed gaps (MM3 `mm3_host.cpp:11-56` AVX2+FMA assumed, no scalar rung; DS4
  `ar_host_sum` `ds4_host_ar.cpp:63-82` no probe, its scalar loop a tail handler not a fallback), the E2
  folds (`SAGUARO_AVXVNNI`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT` → runtime selection), the MSVC
  empty-`target()` path (neutral between cl-per-TU and clang-cl, pending 1.1/A1), `MAYA_CPU_X86` compile-in,
  and the ggml-cpu decision kept outcome-neutral (pending A2/E6).
- **§8 knob table:** retire `SAGUARO_ISA_FLOOR`/`SAGUARO_PORTABLE`/`MAYA_PORTABLE`/`GGML_NATIVE`/
  `win_cpu_guard` from release builds; keep the per-file ISA flags as "this TU is tier N" encodings; keep and
  widen the env override channel.
- **§9 test coverage:** what already covers every rung (the per-family parity herd, `isa_guard_check`,
  SDE `hsw`/`adl`, env forcing, the trapped host-only tests 1.2 frees), what the design adds (`cpu_caps_test`,
  `dispatch_table_test`, a per-tier FORCE_ISA CI job on the 1.2 vehicle, an AVX-512 SDE chip, the two gap
  regressions), and the manager's list (§9.3).
- **§10** a 7-step implementation order with hour estimates matching SUMMARY E1–E3 (~75–120 h); **§11** six
  open questions (OQ-1..OQ-6, each tagged to the 1.1 decision it waits on); **§12** what the design
  deliberately does not do.

## Files

- `docs/design/arch14/D-cpu-dispatch.md` (new, committed `12a7ce3d7`).
- `REPORT-arch14-d-cpu-dispatch.md` (this file; force-added past the shared git-dir exclude that names
  `REPORT-arch14-*.md`, the house way — the exclude was consulted via `git check-ignore --no-index`, not read).

## Tests run and their results

None. The plan is design-only ("No builds, no GPU runs") and names no test module, so per the run rules none
was run. Nothing was built; no GPU command of any kind (no CUDA/HIP binaries, no engine, no nvidia-smi).
Verification was source reads in this worktree plus git reads of the inventory branches
(`saguaro/q1-arch14-cpu-simd`, `-build-flags`, `-gpuless-ci`, `-summary`, `-plan-draft`); the design's
load-bearing citations were re-checked against the tree where practical (root `CMakeLists.txt:2079-2090,
2125-2160, 2182-2200, 2219-2250, 2660-2671`; qfn `CMakeLists.txt:38-52, 1655-1665, 1830-1845, 1848-1871,
1936-1970, 2640-2667`; both `expert_layout.cpp` probe layers; both `native_expert.cpp` dispatch ladders;
`mm3_host.cpp:10-56`; `ds4_host_ar.cpp:60-85`; `generate.cpp:4245-4275, 4455-4466`;
`check_isa_guard.py`; `hip_backend.cmake:117-120`). The cpu-simd inventory's own review (MERGE-WITH-NITS)
covers the rest of its citations.

## GPU tests left to the manager (listed, never run here)

From the design's §9.3, all CPU-or-GPU verification that needs cards or the manager's boxes:

1. Per-tier expert-lane throughput before/after the implementation: `tests/ds4_cpu_bench.cpp`,
   `ds4_lane_bench.cpp`, `ds4_iq_avx1_bench.cpp`, `ds4_mx_bench.cpp` and `glm_cpu_bench` (cited by
   `src/kernels/cpu/native_expert.cpp:112-114`) on ≥1 AVX-512 box, ≥1 AVX2 box, ≥1 older box, forced with
   `SAGUARO_FORCE_ISA`/`SAGUARO_FORCE_AVX2` — no regression on any tier (PLAN-DRAFT phase 1's card list).
2. The GPU-gated parity herd that exercises the same kernels through the engines: `native_expert_parity_*`
   (`engines/qfn/CMakeLists.txt:2458-2513`), the top-level GPU block's `*_parity` set
   (`CMakeLists.txt:690-2075`), `dequant_bf16_test` (38 GB model, qfn `:2546-2550`).
3. Optional: SDE emulated-tier runs inside the GPU pipeline (SDE itself is CPU-only).

(Design tasks generate no new GPU obligations beyond the manager's existing per-tier measurement duty; the
list above is what the implementation steps will owe.)

## Open questions

The design's §11 carries six (OQ-1..OQ-6); they are decisions 1.1 owes, not gaps in this design:

- OQ-1 (1.1/A1): do the model engines build on MSVC/cl? Gates the §7.5 encoding shape; the design is neutral.
- OQ-2 (1.1/A2): ggml-cpu in scope or replaced? Gates §7.7/step 6's ggml half; the table interface is
  outcome-neutral.
- OQ-3: keep the AVX1/SSE rungs on MSVC (`iq_avx1.cpp:20` false today) or drop them on Windows?
- OQ-4: measured tier pick as house standard or pure CPUID? Design default: CPUID gates, measured stays
  where it exists and must intersect the ladder.
- OQ-5: aarch64 compute layer — ggml-cpu NEON (today) or a shared NEON core (none exists)? Out of scope
  beyond the probes' rejection.
- OQ-6: namespace/include-tree for the shared `cpu_caps` — the existing probe names are the migration
  surface so the answer lands late without rework.

One process note: the plan line "never commit REPORT/PLAN files" conflicts with the run instruction to commit
this report; the house pattern on the sibling arch14 task branches (every one committed its REPORT, force-added
past the shared exclude; dev later dropped them — `6138a04be`, `cdbbb08c7`) is what this commit follows.