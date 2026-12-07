# REPORT — arch14-kernel-libs

## What changed

The plan (`PLAN-arch14-kernel-libs.md`) is inventory-only: no code changes, no builds, no GPU runs.
One file was added:

- `docs/design/arch14/arch14-kernel-libs.md` (new) — the inventory: per-engine `.cu` sources and their
  arch floors/filters, the `libstrata_kq*` / `strata_mmq*` / `ik2_kernels` library set with sizes, the
  HIP `gfx` target classes (wave32 / wave64 / gfx906 compat), the PTX/JIT situation (none embedded —
  real SASS only, run-time device checks as the safety net), the arch-specific build and run-time
  defaults (all arch kernel options on by default except `SAGUARO_MMQ_TAB`/`SAGUARO_ORCA_Q4KS_MMQ`),
  and four open questions for the rework. Every claim carries a `file:line`.

Commit: `01f2238ca` "arch14: kernel-libs inventory - per-arch .cu sources, libstrata_kq*, HIP gfx
targets, PTX/JIT absence, arch defaults" (the plan's single step; named path, no attribution lines).

## Key findings (summary)

- No `.hip` files exist: HIP builds relabel the `.cu` sources (`cmake/hip_backend.cmake:137-143`).
- Arch selection is duplicated: root `CMakeLists.txt` (`native` default + per-engine filters
  mm3 sm_70+, ik2 sm_60+/90a, ling sm_61+) vs `engines/qfn/CMakeLists.txt` (default 120), wired
  together by the `qfn_engine` ExternalProject (arch list computed twice, `CMakeLists.txt:2560`).
- The `libstrata_kq` / `libstrata_kq_tab` split (CUDA-only; strata_kq ~3.8 MB VRAM, kq_tab +15 MB
  binary / 36-38 MiB VRAM on sm_86) is already the shape 1.4 wants: ABI-versioned, dlopen'd, opt-in.
- No PTX/JIT fallback anywhere; a binary runs only on the archs it was built for.
- `SAGUARO_MMQ_KQUANTS`, `SAGUARO_Q6K_EXPERTS`, `SAGUARO_MMQ_TQ_OVERLAY` default ON; run-time
  per-arch default tables exist for sm_86 / sm_75 / sm_60 / sm_61 (`engines/qfn/src/core/nv_defaults.cpp`).

## Tests run and results

None. The plan names no test modules and forbids builds and GPU runs; this step added a Markdown
file only. Nothing in `scratch/` was needed beyond the directory itself.

## GPU tests left to the manager

None required — no code was built or changed. For reference, the inventory's claims are verifiable
without a GPU by reading the cited `file:line`s; the only GPU-dependent checks in the area
(configure-time arch messages, `tools/check_pre75.py`, `tools/check_hip_compat.py`) were not run.

## Open questions

Listed in the doc's section 7: duplicated kernel sources across engines (src/hy4/ds4 vs src/ds4 and
the per-engine defines), strata_kq's static-runtime isolation vs a shared core, making "which archs
does this lib cover" declarative data, and the vision helpers' `native` build flag.