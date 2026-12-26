MERGE-WITH-NITS

Review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (2 commits,
`docs/design/PORTS-ROADMAP.md` 178 lines + `REPORT-ports-ready-142.md` 71 lines)
against PLAN-ports-ready-142.md. Docs only: no code, generated file, or
`serve/qfn_engine.py` touched, so no CUDA build, HIP syntax check, or test
module was owed or run; no GPU used. Load-bearing claims re-verified at this
base and at the cited branch tips.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | What is in the tree already (`models/<family>`) | done - PORTS-ROADMAP.md:15-20, 89-164; `models/` has only `ds4`, `glm` (+ qfn/nemochonk/glimmer/fake), verified |
| 2 | What finished `saguaro/q1-p7-*` branches hold beyond it (git log, their REPORTs) | done - PORTS-ROADMAP.md:15-20, 93-164; tips re-checked: `p7-ds4-port-2` and `p7-mm3-port-2` FIX-FIRST, `p7-glm-kernels-merge-2`/`p7-hy4-port-1` no REVIEW-RESULT at tip, `p7-ik2-port-1` fix pass unre-reviewed |
| 3 | What is still absent, per engine | done - PORTS-ROADMAP.md:15-20, 98-164 |
| 4 | Features the host lacks | done - PORTS-ROADMAP.md:63-87; `saguaro-model` links only `nemochonk_model glimmer_model qfn_model` (CMakeLists.txt:3728), `ReadPipeline` only a comment (include/saguaro/model/model.hpp:287), `serve/legacy_driver.py` imported by neither `serve/server.py` nor `serve/model_host.py` |
| 5 | Size of the work in agent jobs | done - PORTS-ROADMAP.md:15-20, 100-164, cross-checked vs ref/PLAN-migration.md:328-350 |
| 6 | Which machines can test it (README table) | done - PORTS-ROADMAP.md:15-20, 101-164; matches README.md:43-51 |
| 7 | Users affected | done - PORTS-ROADMAP.md:15-20, 101-164 |
| 8 | Proposed order, one per release after Qwen, easiest/most used first, with reason | done - PORTS-ROADMAP.md:22-45 (explicitly a reordering of the P7 table, labels unchanged) |
| 9 | Which ONE could honestly make 1.4.2, or none | done - PORTS-ROADMAP.md:47-61: none; P5=1.4.2 at ref/PLAN-migration.md:272 verified |
| 10 | Write `docs/design/PORTS-ROADMAP.md`: one table on top, one short section per engine | done - table at PORTS-ROADMAP.md:13, six engine sections at :89-164 |
| 11 | Finish with REPORT-ports-ready-142.md: the short version | done - REPORT-ports-ready-142.md, commits `c709af6514`, `8acd9f77a3` |

No required item missing or deferred; no test changed or weakened (none exist
in this diff); no secrets, no out-of-repo paths in the diff; no D-069
product-name decision (T4/9070/P40 appear only as test-machine/user facts).

## Findings

- Nit - REPORT-ports-ready-142.md:56 cites `ref/PLAN-migration.md:284-290`
  for the P7 exit list; those lines are P5's exit. The P7 exit list is at
  ref/PLAN-migration.md:341-347. Cosmetic.
- Nit - docs/design/PORTS-ROADMAP.md:19 and :149 say `ik2_main.cu` is
  "44k lines"; it is 17,787 lines (src/ik2 total is ~39k). Same class of
  slip at PORTS-ROADMAP.md:135: `src/hy4` is ~26k lines, not ~32k. The other
  four engine counts check out (core 39,274; ds4 62,492; mm3 25,721; ling
  17,893). Fix the two numbers or drop the counts.
- Nit - docs/design/PORTS-ROADMAP.md:15 "(no P40 cell)" for GLM is true of
  the README "Tested on" table but may mislead: docs/MODELS.md:39 records
  P40 measurement. Qualify as "no P40 cell in README's table" if kept.

## GPU work left to the manager

As listed in REPORT-ports-ready-142.md:55-61 (P7 exit gates G2/G3/G4/GM/GS,
Windows build, allowlist removal, plus each branch's owed card runs). The
REPORT's citation for that list is the wrong line range (see Nit 1); the
list itself is complete.

Rules checked: none touched (docs-only survey; no SPEC rule behaviour
changed; plans/arch-next/SPEC-saguaro.md is absent from this worktree, as in
the cited branch reviews).
