# REPORT — arch14-cpu-simd

Task: `PLAN-arch14-cpu-simd.md` — inventory every CPU SIMD path (AVX1/AVX2/AVX512/NEON/F16C) and how it is selected
today (`#ifdef` / per-file ISA flag vs runtime CPUID), per engine; mark which need runtime dispatch for one x86-64
binary and which already dispatch. INVENTORY ONLY for the 1.4 rework (one binary + one shared core/platform layer +
nothing machine-specific at build time).

Result: **done.** The inventory is written and committed. No source code was changed, nothing was built, no test was
run, and no GPU was touched — the plan is inventory-only by its own terms ("No code changes, no builds, no GPU runs").

---

## What changed

- Created `docs/design/arch14/cpu-simd.md` (new, 254 lines): the inventory. It documents
  - the three selection mechanisms in use today (P1 per-file ISA flag + runtime CPUID gate; P2 per-function
    `target(...)` + runtime probe; P3 build-time ISA selection),
  - the runtime CPUID probe layer (every `cpu_*_ok` / `iq_isa` / `detect` / `tier_mask` / `isa_level` with file:line),
  - per-area tables (shared/maya kernels; the QFN/Strata engine; the DS4/Hy4/MM3/IK2/Ling model engines;
    aarch64/NEON/Metal; the MSVC `target()` gap; the build-time ISA knobs),
  - a verdict separating what is **already runtime-dispatched** for one x86-64 binary from what **needs work**,
  - open questions for the 1.4 design.
- No other file was touched. `serve/qfn_engine.py` was not touched (and none was needed).

## Files

| file | change | commit |
| --- | --- | --- |
| `docs/design/arch14/cpu-simd.md` | added (the inventory) | `540cb9806` |
| `REPORT-arch14-cpu-simd.md` | added (this report; force-added past the shared `REPORT-*.md` exclude, the house way) | this commit |

## Tests run and their results

**None.** The plan names no test modules and is explicitly inventory-only ("No code changes, no builds, no GPU runs").
There was nothing to build and nothing to test, so no CPU-only test and no GPU test was run. Per the run constraints
("Run ONLY the test modules the plan names, one at a time"), and since the plan names none, none were run.

For reference (NOT run here — listed only so the manager knows what exists in the CPU-SIMD area if 1.4 later changes
it): the repo's CPU-lane parity/bench tests that exercise these kernels include `ds4_iq_avx1_rows_test`,
`ds4_iq512_rows_test`, `ds4_lane_bench`, `native_split_test`, `mm3_lane_test`, `hy4_lane_bench`, `ik2_cpu_test`,
`ds4_markov_q8_test`, and the QFN engine's `*_parity` / `kq_cpu_bench` / `tq_cpu_parity` targets. They are CPU-only
and were not built or run for this task.

## GPU tests left to the manager

**None from this task.** It changed no code and ran no GPU binary; the plan forbids GPU runs. Nothing in the
inventory requires a GPU to act on — it is a read-only survey of CPU SIMD selection. (The engines themselves are
GPU-gated — `MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP` — but their *CPU lanes*, which is what this inventory covers, are
host code; still, no build or run was performed.)

## Key findings (short form)

- **Most of the CPU SIMD is already runtime-dispatched** and single-binary compatible on x86-64 (GCC/Clang):
  - Shared `maya_kernels_cpu` (GLM + native experts): per-file `-m`/`/arch` flags + `cpu_avx512_ok`/`cpu_avx2_ok`/
    `cpu_avx1_only` gates; `src/kernels/cpu/native_expert.cpp` (`pick_rows`/`pick_rows1`) is the dispatch model.
  - QFN/Strata engine: same pattern plus AVX-VNNI and trellis rungs; `SAGUARO_ISA_FLOOR` only changes ggml-cpu and a
    startup check — the engine's own kernels stay in the binary behind runtime probes.
  - DS4/Hy4/IK2/Ling: per-function `target(...)` + runtime probes (`iq_isa`, `detect`/`pick_tier` — DS4 MX even picks
    its tier by *measurement*), with scalar/ggml fallbacks. Hy4 and Ling delegate to the DS4 rows.
  - aarch64/NEON: no hand-written NEON; the arm64 `<cpuid.h>` shim makes every probe false so x86 kernels are never
    picked, and ggml-cpu's NEON does the compute.
- **Gaps for "one binary + nothing machine-specific at build time":**
  1. `src/mm3/mm3_host.cpp` — AVX2+FMA assumed with **no CPUID probe and no scalar fallback** (clearest gap).
  2. `src/ds4/ds4_host_ar.cpp:64` — `target("avx2,f16c")` all-reduce with **no probe**.
  3. MSVC: P2 `target()` macros expand to nothing; the model engines' MSVC path is unconfirmed (the `MAYA_IQV_SPLIT`
     split-file workaround is build-time).
  4. ggml-cpu's SIMD level (`GGML_NATIVE`/`GGML_AVX*`/`GGML_CPU_ARM_ARCH`/`win_cpu_guard`) is machine-specific at
     build time (external, but in scope of the 1.4 goal).
  5. Build-time arch split (`MAYA_CPU_X86`, `portable.cpp`): x86 kernels are not compiled on an aarch64 build.
  6. Compile-gated SIMD copies (`SAGUARO_AVXVNNI`, `MAYA_CPU_VNNI_EMULATE`, `MAYA_IQV_SPLIT`) could fold into the
     existing runtime probes.
  7. No AVX1 rung on MSVC (`src/kernels/cpu/iq_avx1.cpp:20` returns false).

## Open questions (for the 1.4 design — carried from the inventory, §10)

- Is ggml-cpu (external) in scope for "nothing machine-specific at build time", or does 1.4 replace its CPU lane with
  the shared core layer?
- Are the model engines (DS4/Hy4/IK2/MM3/Ling) expected to build on MSVC, or are they GCC/Clang-only? (Determines
  whether the MSVC `target()` gap is real.)
- Should the per-file ISA flags (P1) become per-function `target()` (P2) everywhere, or is P1 acceptable because each
  TU is still in the one binary?
- Does 1.4 want a *measured* tier pick (as DS4 MX `pick_tier()` already does) as the house standard, or pure CPUID
  gating?
- aarch64: keep ggml-cpu NEON as the compute layer, or write a shared NEON core? (There is no hand-written NEON
  today.)
- Confirm the two no-probe spots (MM3 host helpers, DS4 all-reduce) are genuinely unreachable on a sub-AVX2 CPU, or
  whether a universal binary must add probes/fallbacks there.

## Constraints honoured

- Stayed inside the worktree; only relative paths used; temp/output kept under `scratch/` (none needed — no builds).
- No GPU binary, engine, or `nvidia-smi` load run; no build performed.
- No sub-agents started; every step done directly.
- `git add` named the changed files only (the report was force-added past the shared `REPORT-*.md` exclude, the house
  way); no `git add -A`, no stash, no attribution lines.