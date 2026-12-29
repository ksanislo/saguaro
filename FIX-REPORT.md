# FIX-REPORT-host-options-audit-144: the review's findings, fixed

Review: REVIEW-RESULT.md against PLAN-host-options-audit-144.md (diff 5cb18e6436..e3f2bbfcd9 at review time).
One FIX-FIRST finding; the review names no nits, so there were none to take. No blocked step - no BLOCKED.md.

## Finding 1 (FIX-FIRST) - the ds4 CPU-lane load line printed bytes where it said GB

**What it was.** models/ds4/ds4_runtime.cpp:256-258 (added by a1fdee7f42, plan step 4) printed
`tiers.cpu_blob * (double) tiers.cpu` with `%.1f GB`. `tiers.cpu_blob` is the AVERAGE BYTES of one CPU-lane
expert (src/ds4/ds4_model.hpp:575-577; set at src/ds4/ds4_model.cu:30398 as `cb / t.cpu`), so the product is the
lane's total in BYTES - the line read e.g. "1200000000.0 GB" for 1.2 GB at every load with experts off the card.

**What I changed.** The one division the review asked for: `tiers.cpu_blob * (double) tiers.cpu / 1e9`
(models/ds4/ds4_runtime.cpp:258), matching the engine's own describe(), which divides the same figure by 1e9
(src/ds4/ds4_model.cu:11156/11160/11163), and tiers()'s own `t.ram_gb = t.ram * t.cpu_blob / 1e9`
(src/ds4/ds4_model.cu:30406). Nothing else touched. Committed as e84d2eba4d.

## Checks run after the fix (no GPU touched)

- CUDA, the target the change touches: `nice -n 10 cmake --build scratch/build-ds4 --target maya-ds4 -j 6`
  (configured with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) - clean: ds4_runtime.cpp recompiled with
  no warning, saguaro-ds4 relinked (scratch/ds4-build-fix.log).
- HIP: the changed file carries no HIP-specific code (plain host C++, no device code, no MAYA_USE_HIP branch),
  but it is a HIP-build translation unit, so -fsyntax-only was run on it rather than only said: via
  scratch/hip_changed.py (tools/hip_syntax_check.py's own database, scratch/hip-syntax/configure, arch gfx1201,
  the one entry for models/ds4/ds4_runtime.cpp of 755) - OK (scratch/hip-syntax-fix.log). The full 668-file
  sweep was not run; the integration runs it once. No other file changed, so no other file needed a HIP check.
- Tests: the plan names no test module, so none was run. The ds4 family's CPU tests (ds4_spec_test,
  ds4_pack_test - models/ds4/CMakeLists.txt:16,50) do not compile models/ds4/ds4_runtime.cpp, and bind() needs
  a card, so no CPU test can reach the changed line.

## GPU tests left to the manager (none run here)

- saguaro-model with a DS4 config, at the bind: either "[ds4] the CPU lane has no work: every routed expert is
  on the card" where the plan's cache_slots hold every routed expert, or "[ds4] the CPU lane: N routed experts
  off the card (X GB), computed on the host's cores" with X now the experts' total size in GB (single-digit
  range) - then the 1.4.0 soak (ref/RULES.md).
- If open questions 1 or 2 of REPORT-host-options-audit-144.md (the GLM profile source; the GLM start's
  EAGER modules) are taken up: the GLM decode runs named at REPORT-host-options-audit-144.md:162-168, on the
  4xT4, 2xT4, P40 and RX 9070 XT targets - none may lose.