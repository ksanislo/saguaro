# FIX-REPORT - docs-amd-136 (REVIEW-RESULT fixes)

The review's verdict was FIX-FIRST on M1 and M2, with L1 and L2 as nits and INFO-1 / INFO-2 as carried disclosures. All three commits below sit on top of the review commit (`213510667`); each is a named-path commit of the two docs only, no attribution lines, no code, no generated file (serve/qfn_engine.py untouched), nothing outside the worktree read or written, no GPU of any kind (no CUDA/HIP test binaries, no engine, no nvidia-smi/rocm-smi). The docs-only rewordings were re-verified against the cited sources in this tree and the cited branches before each edit, not taken on trust.

## Findings, one by one

### M1 - the docs claimed a log line that does not exist: FIXED (`4795f54bf`)

Both places said a `gfx1103` / `gfx1152` card "runs the portable F32 kernel and the log says so once". No such line exists: the exact-list fix (`e8ffe319f`, on `saguaro/q1-hip-arch-select-audit`, not merged here) adds a source comment only, `tc_ok()` caches the answer per device and returns a bool, and the F32 `set_kernel` dispatch prints nothing. Re-verified in this tree: the only prints in `src/ds4/ds4_iq.cu` and `src/hy4/ds4/ds4_iq.cu` are the "light sets' scratch" failure and the MMQ / fused-prompt failure lines; no arch / WMMA / fallback line exists anywhere in `src/ds4/` or `src/hy4/`. The audit's "one line saying why" (`71dd4ff54` §4) is that code comment - the docs had turned it into a user-visible log claim, which would have sent a TROUBLESHOOTING reader looking for a string that never appears.

Changed, per the review's fix (drop the claim, say the pick is silent):

- `docs/AMD_SAGUARO.md:372` - "... runs the portable F32 kernel; the pick is silent."
- `docs/TROUBLESHOOTING.md:99` - "... such a card runs the portable F32 kernel; the pick is silent."

### M2 - the refusal message attributed to the wrong engine, and the scenario contradicted the refusal: FIXED (`08abc485e`)

Two errors in the same two sentences (`docs/AMD_SAGUARO.md:374-375`, `docs/TROUBLESHOOTING.md:99-100`):

- The quote `this build has no kernels for ...` is Inkling 2's only (`src/ik2/ik2_main.cu:11116`, re-verified in this tree). QFN (Qwen3.8 / Flash-Next) refuses such a start with different words: "GPU N (name, arch) is not an architecture this Strata engine was compiled for (...); compile it for this card ..." (`engines/qfn/src/core/device.cu:53-62`, `arch_problem`, thrown at `:307`, also checked at `device_main.cpp:59` and `generate.cpp:4006` - re-verified). In a troubleshooting doc where every other entry quotes the real log string, the wrong quote sent Qwen3.8 users hunting a string not in their log.
- The refusal holds only when the card's gfx is outside the build's arch list (audit `71dd4ff54` §7.3: "QFN and ik2 refuse to start when the card's gfx is not in the build"). The TROUBLESHOOTING entry's own scenario - a hand-set `CMAKE_HIP_ARCHITECTURES` list carrying a WMMA arch beside gfx1103/gfx1152 - puts those parts inside the list, where both engines accept the card and run safely (ik2's RDNA kernels gated by the `__GFX11__` / `__GFX12__` family macro, audit §3 row 4; QFN's guards match their bodies' exact lists, rows 1-2). The claim is true in the common configuration (setup never builds for those parts, audit §2) but the scenario contradicted it as written.

Changed, per the review's fix (attribute the quote, give QFN's wording, pin the refusal with one clause):

- `docs/AMD_SAGUARO.md:374-376` - "The Hy4 engine shares the pick; the Qwen3.8 / Flash-Next and Inkling 2 engines refuse such a start when the build's arch list lacks the card's gfx - Inkling 2 with `this build has no kernels for ...`, Qwen3.8 with `GPU N (name, arch) is not an architecture this Strata engine was compiled for ...`."
- `docs/TROUBLESHOOTING.md:99-102` - the same clause and both quotes, keeping the entry's `[AMD_SAGUARO.md](AMD_SAGUARO.md)` link convention.

### L1 - "hosts of two or more NUMA nodes registered as always" understated the HIP change: FIXED (`da6f75a28`)

A cheap nit, and the review handed over the exact clause. The wording was exact for CUDA but not HIP (the glm branch's own nits pass, `f0449fc65` L2/I1, records it and corrected the CHANGELOG bullet via `891e5850d`, while AMD_SAGUARO.md kept the "as always" phrasing). Re-verified against `saguaro/q1-glm-mortar-slowload`: the gate is `tier_registers` (`glm_memory.hpp:296-299`) - `SAGUARO_GLM_NUMA=0` refuses, else `nodes >= 2 || (hip && nodes == 1)` - and the CUDA-only `cudaDevAttrCanUseHostPointerForRegisteredMem` check (this tree's `src/core/glm_fast_path.cu:613`) is compiled out under `MAYA_USE_HIP` on the branch (`glm_fast_path.cu:664-671`; ROCm answers the attribute as unsupported), so 2+ node AMD Linux hosts now take the registered path where they previously fell to `hipHostMalloc`.

Changed, per the review's clause (`docs/AMD_SAGUARO.md:84-87`): "hosts of two or more NUMA nodes register too - on HIP that path is new as well - and NVIDIA builds are unchanged." NVIDIA behavior is untouched by the gate (2+ nodes registered, single node on the allocator, on CUDA).

### L2 - the 91 GB vs 96 GB box figure: NOT FIXED (deferred to the manager, as the review itself directs)

`docs/AMD_SAGUARO.md:91` says "an RX 9070 XT box with 91 GB of RAM" (following the mm3 note / `89efb0a05` CHANGELOG source) while the GLM table row (`:10`) and the Inkling / QFN sections (`:280`, `:321`) say 96 GB for the same card and the DS4 section says 91 GB (`:354`). The review is explicit: "The report's open question 5 discloses the split and defers it to a future docs pass; not owed here, noted so the manager can decide." Both figures trace to real sources, and picking one unilaterally would preempt the manager's decision and the disclosed open question - so this pass leaves the split exactly as disclosed, for the manager to settle in a future docs pass.

### INFO-1 - the documented behaviour lives on unmerged branches: NO ACTION (carried disclosure)

The GLM single-node registered-tier gate + heartbeat (`saguaro/q1-glm-mortar-slowload`: `c11adb414`, `eec44daf5`) and the DS4/Hy4 exact-list fix (`saguaro/q1-hip-arch-select-audit`: `e8ffe319f`) are not ancestors of this branch; the docs state them as 1.3.6 behaviour, which is the plan's stated target. The report's open question 2 records the revisit obligation if a branch does not land, and the ik3 paragraph is safe either way (the fix shipped in 1.3.3, `970e24439`, an ancestor of tag v1.3.3). Nothing for this fix pass to change.

### INFO-2 - the CARD-BATCHES.md substitution: NO ACTION (carried disclosure, sound)

The plan's `/data/llm/logs/opencode-dev/plans/q1/CARD-BATCHES.md` is outside the worktree, which the run rules forbid reading; the report discloses up front that the entry set came from the plan's own enumeration of the six AMD/HIP entries plus the branches' in-repo records, and the review re-checked all six dispositions correct. If the file surfaces with entries beyond the six, the docs pass needs one more look (the report's open question 1) - not this pass's call.

## Tests

None run - the plan names no test module, and the run rules admit only plan-named modules (the review ran none either; its verdict was reading, grep and git history, which is the right check for a docs diff). The rewordings were verified by reading the cited sources instead: both refusal strings (`src/ik2/ik2_main.cu:11116`, `engines/qfn/src/core/device.cu:53-62` + throw site `:307`), the absence of any arch/fallback print in `src/ds4/ds4_iq.cu` / `src/hy4/ds4/ds4_iq.cu`, the trap at `src/ds4/ds4_iq.cu:1238` in this tree, `e8ffe319f`'s comment-only diff, and the branch's `tier_registers` gate and attribute skip. The strings and links `tools/test_docs_new_engines.py` asserts are untouched by these edits: the "16-23 GB RDNA 3 / 4" assertion string (`docs/AMD_SAGUARO.md:16`) is intact (count 1), and both edited entries keep their `[AMD_SAGUARO.md](AMD_SAGUARO.md)` links (the link check asserts existence only for the HY4 / INKLING / hy4 / MODELS.md / README.md keys anyway, and the target exists).

## GPU tests left to the manager

None added by these fixes - they reworded docs and changed no code, so nothing new is runnable; the carried list from the docs report and the review is the complete set (verified sensible against each branch's own review there):

1. glm-mortar-slowload's HIP build, mortar A/B re-run and the 2+ node AMD / single-node NVIDIA / Windows regressions with the I1 note (the registered path on 2+ node HIP hosts is NEW), the optional `SAGUARO_GLM_START_HEARTBEAT_S=0` A/B, and the not-run CPU modules.
2. hip-arch-select-audit's `tools/hip_syntax_check.py` on the two ds4 files for gfx1201 + gfx1100 (no runs) and the cherry-pick / merge-target confirmation.
3. ik2-hip-moe-combine's mortar HIP build with -DMAYA_BUILD_TESTS=ON, the ik2_kernels_test run and the greedy A/B.
4. ik3's optional re-run as a witness only.
5. ple-auto-hip-lowram's low-RAM AMD box items and ple_auto_test in the tests-on tree.
6. hip-build-warnings' mortar HIP build by the report's §2 recipe.

## Hygiene

- Commits, each a named-path commit of only the files it names, on top of the review commit `213510667`: `4795f54bf` (M1, docs/AMD_SAGUARO.md + docs/TROUBLESHOOTING.md), `08abc485e` (M2, same two files), `da6f75a28` (L1, docs/AMD_SAGUARO.md), and this report's commit. No `git add -A`, no stash, no attribution lines (no Co-Authored-By, Claude-Session or Assisted-by).
- This file is force-added past the shared info/exclude line that names FIX-REPORT.md - the house way the REPORT-docs-amd-136.md and REVIEW-RESULT.md commits used. PLAN-docs-amd-136.md stays uncommitted and ignored, as before.
- Working tree clean at the end; single author; no task names, no absolute paths, no secret-shaped strings in the added lines; nothing under serve/, engines/, src/, tests/ or any CMakeLists.txt touched; no path outside the worktree read, listed or written; no temp files needed (scratch/ unused); no GPU command of any kind run.