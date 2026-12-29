# REVIEW-RESULT-host-options-audit-144

FIX-FIRST

Reviewed `git diff 5cb18e6436a375f582ec4a90285335e0de0490b9..HEAD` (a1fdee7f42 the ds4 load line; 1d37d5e894 the
REPORT) against PLAN-host-options-audit-144.md and REPORT-host-options-audit-144.md, with REVIEW-BRIEF.md's checks.

## What I ran myself (no GPU touched)

- CUDA build of the changed target: `cmake --build scratch/build-ds4 --target maya-ds4 -j 6` with
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` - clean, saguaro-ds4 relinked; the full 103/103 build of
  this tree is in scratch/ds4-build.log (models/ds4/ds4_runtime.cpp compiled at 95/103 with no warning; the only
  warnings are the pre-existing ones in src/core/weights.cpp, src/kernels/cuda/glm_ffn.cu, exl3.cu, ds4_kernels.cu).
- HIP check of the changed file: configured once through tools/hip_syntax_check.py (scratch/hip-syntax/configure,
  755 database entries; the full 668-file sweep NOT run - the integration runs it once), then `-fsyntax-only` on
  the one entry for models/ds4/ds4_runtime.cpp with ROCm clang, arch gfx1201 - **clean**. (The file carries no
  HIP-specific code, but it is a HIP-build translation unit, so I checked it rather than only saying so; the
  report's claim at REPORT-host-options-audit-144.md:157-159 is conservative but sound.)
- Tests: the plan names no test module, so none was run. Verified the report's claim that the ds4 CPU tests do not
  cover the change: models/ds4/CMakeLists.txt:16 (ds4_spec_test compiles only tests/ds4_spec_test.cpp) and
  models/ds4/CMakeLists.txt:50 (ds4_pack_test compiles tests/ds4_pack_test.cpp + store.cpp) - neither compiles
  models/ds4/ds4_runtime.cpp, and bind() needs a card, so no CPU test can reach the new line.
- GPU tests left to the manager (listed per the run rule): a saguaro-model run with a DS4 config must show, at the
  bind, either "[ds4] the CPU lane has no work: every routed expert is on the card" where the plan's cache_slots
  hold every routed expert, or "[ds4] the CPU lane: N routed experts off the card (X GB)" with X the experts'
  total size in GB (single digit range - see finding 1 for what it prints today), then the 1.4.0 soak
  (ref/RULES.md). The report's own card-run list (REPORT-host-options-audit-144.md:162-168) stands; the GLM runs
  named there are wanted only if open questions 1 or 2 are taken up.

## Findings

### FIX-FIRST (correctness)

1. **models/ds4/ds4_runtime.cpp:256-258 - the new line prints bytes where it says GB.** `tiers.cpu_blob` is the
   AVERAGE BYTES of one CPU-lane expert (src/ds4/ds4_model.hpp:575-577's comment; set at src/ds4/ds4_model.cu:30398
   as `cb / t.cpu` with `cb` the summed bytes), so `tiers.cpu_blob * (double) tiers.cpu` is the lane's total size
   in BYTES, printed with `%.1f GB` and no division. The engine's own prints divide: describe()'s CPU-lane line at
   src/ds4/ds4_model.cu:11156/11160/11163 uses `hb_ / 1e9`, and tiers() itself converts at src/ds4/ds4_model.cu:30406
   (`t.ram_gb = t.ram * t.cpu_blob / 1e9`). On any load with experts off the card (the common case on a card that
   cannot hold them all) the line reads e.g. "1200000000.0 GB" for 1.2 GB - a wrong figure at every such load, in
   the very line the plan's step 4 exists to make trustworthy. Fix: divide by 1e9 as describe() does (the coder can
   fix this in one line; nothing here is blocked - no BLOCKED.md).

### Checked, nothing found

- Behaviour with the change inert: the diff is one log block in bind(); no output, memory or speed path touched;
  the added stderr line is what plan step 4 itself requires, so ref/RULES.md:7's "output bit-identical" clause is
  met in the only way the plan allows (the line says what runs; ref/RULES.md:7's switch rule governs behaviour
  changes, and this is the plan's mandated load line, log-only).
- Threads / locks / interleaving: one fprintf per branch at bind time, single-threaded, same stream (stderr) and
  same pattern as the four load lines above it (models/ds4/ds4_runtime.cpp:216-248); no lock touched; the line is
  one call, so no interleaving.
- Correctness of the branch logic: `tiers.cpu == 0` -> the no-work line; else count + size - matches tiers()'s
  contract (src/ds4/ds4_model.cu:30386-30415); `tiers()` is called after a successful load (engine.load checked at
  models/ds4/ds4_runtime.cpp:199) and is a public const getter (src/ds4/ds4_model.hpp:585). "computed on the host's
  cores" is accurate: Options::cpu_threads stays 0 and the engine resolves it (src/ds4/ds4_model.cu:11300's auto
  rule, tune_lane at 11343) - the report's ds4 table (REPORT-host-options-audit-144.md:24) is right.
- Generated file: serve/qfn_engine.py untouched by the diff; no new SAGUARO_* read (config/env_reads_allow.txt
  untouched - verified the diff touches only the two files).
- No paths outside the repo, no secrets in the diff or the report.
- The report's factual claims, spot-checked at the cited lines and all accurate: ds4 (startup_env
  src/ds4/ds4_main.cpp:5359, startup_profile 5531, arch_defaults/reserve 5590/5594; profile_readonly
  models/ds4/ds4_runtime.cpp:173, documented serve/families/ds4.py:81); GLM (expert-profile refusal
  serve/families/glm.py:54 "a later unit"; CUDA_MODULE_LOADING=EAGER src/program/generate.cpp:5942-5951; profile
  ranking and the expert_counts.txt fallback src/core/glm_fast_path.cu:2130-2162; saguaro.py:8243-8244 passes
  --expert-profile; models/glm/glm_model.cpp:315-323, 353 as cited); HY4 (hy4_lane.cpp:398-399 resolves threads<0
  to one a physical core but the caller's; hy4_model.hpp's cpu_threads -1 default and external_refusal;
  models/hy4/hy4_family.cpp:68, 88, 139-147); IK2 (the host re-enters engine_main with the cited arguments
  src/ik2/ik2_main.cu:18967-18975, threads default 8 at 12464, the placement lines at 13309-13310, the cache line
  at 15350, lane_init at 15371-15373; serve/families/ik2.py:38 "no CPU lane yet"; the quiet refill
  models/ik2/ik2_model.cpp:119-123; saguaro.py:17202-17203); LING (ling_model.cu:1174 default_cpu_threads, the
  LING_PROFILE / data fallback at 2187-2191; models/ling/ling_host.cu:158-177, 209; serve/families/ling.py:329-335);
  mm3 (the -2 resolution at src/mm3/mm3_main.cpp:2839, the profile setting at models/mm3/mm3_spec.hpp:77).
- The two GLM open questions (REPORT-host-options-audit-144.md:120-136) are the plan's own escape clause at work,
  not deferrals: plan step 3 says "where the right value is unclear: do not guess, write it in the report". Q1's
  right source is genuinely unclear (shipped repo profile vs the pack's learned one vs a config key), wants a new
  switch OFF until measured (ref/RULES.md:7) and a card to measure on (the plan is CPU-only); Q2's fix belongs in
  the host's start, outside the plan's models/<fam>/ scope, and needs a card. Both are left to the manager, as the
  plan directs.
- D-069 (REVIEW-BRIEF.md): no decision by a card's product name anywhere in the diff - the code reads only
  tiers(). The report's mention of "4xT4, 2xT4, P40 and RX 9070 XT targets" (REPORT-host-options-audit-144.md:167-168)
  names the manager's card-run targets; that is not a code decision by product name, so no violation.

## Plan conformance

| PLAN item | status |
|---|---|
| 1. every Options field of ds4, glm, hy4, ik2, ling: old main() vs host, plus the after-load calls | done (1d37d5e894 - the report's five tables; claims spot-checked at the cited lines, above) |
| 2. for each NOT SET: what the engine does then (file:line) and whether speed/memory/answers differ | done (1d37d5e894 - the tables' verdict columns; the engine-side cites verified) |
| 3. fix each speed/behaviour loss in models/<fam>/, old program unchanged; CPU test where testable; unclear values written in the report, not guessed | done (1d37d5e894 - no sentinel-loss fix was needed beyond step 4's line; the two GLM gaps are written in the report per the plan's own clause; no loss fix existed, so no CPU test was owed; the ds4 CPU tests' non-coverage of bind() verified above) |
| 4. the host says at the load what the CPU lane runs, one plain line, and why when it is off | committed (a1fdee7f42) but defective - finding 1: the GB figure is bytes; FIX-FIRST until the division is added |
| commit per engine | done (a1fdee7f42 - ds4 was the only engine needing a code change; glm/hy4/ik2/ling documented as no-change in the report) |
| REPORT-host-options-audit-144.md: the table per engine, the fixes, what is open | done (1d37d5e894) |

Rules checked: D-069 (the only rule text present in this worktree - plans/arch-next/SPEC-saguaro.md is not here;
REVIEW-BRIEF.md carries D-069 itself) - no violation, see above. ref/RULES.md:7 read alongside (the plan's step 4
mandates the load line; the change is log-only).

## Verdict rationale

One FIX-FIRST finding: the diff's single code change misprints the CPU lane's size (bytes labelled GB) at every
load with experts off the card - models/ds4/ds4_runtime.cpp:256-258. Everything else in the two commits is sound:
the audit is thorough and its cites check out, the CUDA target builds and the changed file passes HIP
-fsyntax-only, and the plan's items are all done except the defective line. The fix is one division; no manager
action, no blocked step - no BLOCKED.md.