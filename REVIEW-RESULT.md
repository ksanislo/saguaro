# REVIEW-RESULT-host-options-audit-144 (re-review after the fix)

MERGE

Reviewed `git diff 5cb18e6436a375f582ec4a90285335e0de0490b9..HEAD` (a1fdee7f42 the ds4 load line; 1d37d5e894 the
REPORT; e3f2bbfcd9 the prior REVIEW-RESULT; e84d2eba4d its fix; b07ce130f6 the FIX-REPORT) against
PLAN-host-options-audit-144.md and REPORT-host-options-audit-144.md, with REVIEW-BRIEF.md's checks. This is the
re-review of the prior FIX-FIRST: the fix (e84d2eba4d) is present and correct; no new findings.

## The prior FIX-FIRST, verified fixed

- The finding (prior REVIEW-RESULT, finding 1): the ds4 CPU-lane load line printed
  `tiers.cpu_blob * (double) tiers.cpu` with `%.1f GB` - total BYTES labelled GB.
- The fix (e84d2eba4d, models/ds4/ds4_runtime.cpp:258): `tiers.cpu_blob * (double) tiers.cpu / 1e9`. Verified
  against the engine: `cpu_blob` is the AVERAGE BYTES of one CPU-lane expert (src/ds4/ds4_model.hpp:575-577's
  comment; set at src/ds4/ds4_model.cu:30398 as `cb / t.cpu`), so the product over `tiers.cpu` is the lane's
  total in bytes, and the division matches the engine's own describe(), which prints `hb_ / 1e9` for the same
  figure (src/ds4/ds4_model.cu:11156/11160/11163) and tiers()'s own `t.ram_gb = t.ram * t.cpu_blob / 1e9`
  (src/ds4/ds4_model.cu:30406). describe() and tiers() both skip the mtp layers (ds4_model.cu:30390's
  `if (l.mtp) continue;` and describe()'s loop), so the host's figure and the engine's agree. The fix touched
  nothing else: the commit's diff is that one line.
- FIX-REPORT.md's account of the fix and its checks matches what is in the tree (the commit ids, the line, the
  CUDA and HIP runs - re-verified below).

## What I ran myself (no GPU touched)

- CUDA build of the changed target: `nice -n 10 cmake --build scratch/build-ds4 --target maya-ds4 -j 6`, the
  build directory configured with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`
  (-DCMAKE_CUDA_ARCHITECTURES=75) - after touching models/ds4/ds4_runtime.cpp to force its recompile, the file
  compiled with no warning and saguaro-ds4 relinked clean (scratch/review-cuda-build2.log; the prior pass is in
  scratch/review-cuda-build.log). No .cu file changed, so no CUDA target beyond maya-ds4 was touched.
- HIP check of the changed file: models/ds4/ds4_runtime.cpp is the branch's only changed source file. It carries
  no HIP-specific code (no device code, no MAYA_USE_HIP / hip / cuda includes - grep clean), so per the rule it
  needs no HIP check and I say so here; but it is a HIP-build translation unit with a database entry, so I ran
  `-fsyntax-only` on it anyway rather than only saying so: through tools/hip_syntax_check.py's database
  (scratch/hip-syntax/configure, 755 entries; the full 668-file sweep NOT run - the integration runs it once),
  ROCm clang, arch gfx1201 - OK (scratch/hip_check_review.py, scratch/review-hip-check.log).
- Tests: the plan names no test module, so none was run. Verified the report's non-coverage claim: the ds4
  family's CPU tests compile only tests/ds4_spec_test.cpp (models/ds4/CMakeLists.txt:16) and
  tests/ds4_pack_test.cpp + the runtime sources (models/ds4/CMakeLists.txt:50) - neither compiles
  models/ds4/ds4_runtime.cpp, and bind() needs a card, so no CPU test can reach the changed line. The change is
  one log block; no behaviour path is testable on CPU.
- GPU tests left to the manager (listed per the run rule): a saguaro-model run with a DS4 config must show, at
  the bind, either "[ds4] the CPU lane has no work: every routed expert is on the card" where the plan's
  cache_slots hold every routed expert, or "[ds4] the CPU lane: N routed experts off the card (X GB), computed on
  the host's cores" with X now the experts' total size in GB (single-digit range) - then the 1.4.0 soak
  (ref/RULES.md). The report's card-run list (REPORT-host-options-audit-144.md:162-168) stands; the GLM runs
  named there are wanted only if open questions 1 or 2 are taken up.

## Findings

None. The prior review's FIX-FIRST is fixed (above); it named no nits, and this re-review of the full
base..HEAD diff found none either:

- Behaviour with the change inert: the diff's only code change is one log block in bind()
  (models/ds4/ds4_runtime.cpp:249-258); no output, memory or speed path touched. The line is what plan step 4
  itself mandates, log-only, so ref/RULES.md:7's switch rule is met in the only way the plan allows.
- Threads / locks / interleaving: one fprintf per branch at bind time, single-threaded, same stream (stderr) and
  the same one-call pattern as the four load lines above it (models/ds4/ds4_runtime.cpp:216-248); no lock
  touched; one call per line, so no interleaving.
- Branch logic vs the engine: `tiers.cpu == 0` -> the no-work line, else count + size - matches tiers()'s
  contract (src/ds4/ds4_model.cu:30386-30415); tiers() is a public const getter called after the successful load
  (engine.load checked at models/ds4/ds4_runtime.cpp:199); "computed on the host's cores" is accurate (Options::
  cpu_threads stays 0, the engine's own auto rule, src/ds4/ds4_model.cu:11300, tune_lane 11343).
- Generated file: serve/qfn_engine.py untouched by the diff (verified: the diff's file list is the four .md files
  and models/ds4/ds4_runtime.cpp only); no new SAGUARO_* read (config/env_reads_allow.txt untouched - verified).
- No paths outside the repo, no secrets in the diff or the report.
- The report's factual claims were spot-checked at the cited lines by the prior review and are unchanged here;
  the two GLM open questions (REPORT-host-options-audit-144.md:120-136) remain the plan's own escape clause at
  work ("where the right value is unclear: do not guess, write it in the report"), not deferrals: Q1 wants a
  source decision and a new switch OFF until measured (ref/RULES.md:7) plus a card; Q2's fix belongs in the
  host's start, outside the plan's models/<fam>/ scope, and needs a card. Both are the manager's, as the plan
  directs.
- D-069: no decision by a card's product name anywhere in the code - the diff reads only tiers(). The report's
  mention of "4xT4, 2xT4, P40 and RX 9070 XT targets" (REPORT-host-options-audit-144.md:167-168) names the
  manager's card-run targets, not a code decision by product name; no violation.

## Plan conformance

| PLAN item | status |
|---|---|
| 1. every Options field of ds4, glm, hy4, ik2, ling: old main() vs host, plus the after-load calls | done (1d37d5e894 - the report's five tables; the prior review's line-by-line spot-check stands, nothing since changed them) |
| 2. for each NOT SET: what the engine does then (file:line) and whether speed/memory/answers differ | done (1d37d5e894 - the tables' verdict columns; engine-side cites verified) |
| 3. fix each speed/behaviour loss in models/<fam>/, old program unchanged; CPU test where testable; unclear values written in the report, not guessed | done (1d37d5e894 - no sentinel-loss fix existed beyond step 4's line; the two GLM gaps are written in the report per the plan's own clause; no CPU test was owed, the ds4 CPU tests' non-coverage of bind() verified above) |
| 4. the host says at the load what the CPU lane runs, one plain line, and why when it is off | done (a1fdee7f42, fixed by e84d2eba4d - the line now prints the correct GB figure, verified against describe() and tiers(); the prior FIX-FIRST is resolved) |
| commit per engine | done (a1fdee7f42 - ds4 was the only engine needing a code change; glm/hy4/ik2/ling documented as no-change in the report) |
| REPORT-host-options-audit-144.md: the table per engine, the fixes, what is open | done (1d37d5e894) |

Rules checked: D-069 (the only rule text present in this worktree - plans/arch-next/SPEC-saguaro.md is not here;
REVIEW-BRIEF.md carries D-069 itself) - no violation, see above. ref/RULES.md:7 read alongside (the plan's step 4
mandates the load line; the change is log-only).

## Verdict rationale

The prior review's single FIX-FIRST (the GB figure printed as bytes, models/ds4/ds4_runtime.cpp:256-258) is fixed
by the one division it asked for (e84d2eba4d), verified against the engine's own describe() and tiers() arithmetic;
the CUDA target builds clean with the required nvcc and the changed file passes HIP -fsyntax-only; every plan item
is done and committed; the audit's open questions are the plan's own "do not guess" clause, left to the manager
with their card runs named. MERGE. No BLOCKED.md - nothing here is blocked on a manager action, a missing tool or
file, or a scope decision.