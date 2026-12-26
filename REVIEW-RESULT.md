# REVIEW-RESULT — ports-look-143

VERDICT: MERGE-WITH-NITS

Reviewed `git diff f0959635efeb1d864c56d20c3069cdae64cb9e9d..HEAD` (commits 4969a1aa33, a25e7b9a01) against
PLAN-ports-look-143.md and REPORT-ports-look-143.md. The diff adds exactly two files:
docs/design/NEW-FAMILY.md (191 lines, under the plan's 200 cap) and REPORT-ports-look-143.md. No code,
CMake, config or generated file changed (serve/qfn_engine.py untouched; `git diff --name-status` confirms).

Rules checked: none touched (the change is docs-only; plans/arch-next/SPEC-saguaro.md is not in this worktree)

## Build / HIP / CUDA / GPU

The change touches no compilable file: both added files are markdown. There is no CUDA target to build
and no HIP file to syntax-check (no HIP part — nothing to compile), so no build was run here, per the
brief's own condition ("when the change touches such code"). No GPU was used at any point in this review.
No GPU tests were added or changed, so none are left to the manager beyond the existing `<family>-device`
labels. The plan names no test module to run; none was run.

## Brief checks

- Correctness bugs: the deliverable is a guide; its ~120 file:line citations were spot-checked against
  the code (model.hpp, host_main.cpp, host_loop.cpp/.hpp, host_plan.hpp, both families' CMakeLists,
  register.cpp, glm_spec.hpp, nc_spec.hpp, glm_model.{hpp,cpp}, nc_model.{hpp,cpp}, nc_step.inc,
  saguaro.py, serve/, families/, tools/, docs/). All resolve and support the statements, except N1 below.
- Behaviour with the feature OFF: not applicable — no code path changed.
- Locks / threads / stdout interleaving: not applicable — no code changed. (The doc's thread claims
  were checked: host_loop.hpp:17-19 io-in vs run() thread; encoder thread host_loop.cpp:1100,1106-1138.)
- Generated file: serve/qfn_engine.py unchanged.
- Tests exercising the change: none exist or are needed for a markdown guide; the plan names no test module.
- Paths outside the repo / secrets: none. The doc cites repo-relative paths only; no secrets.
- D-069 (no decision by a card's product name): clean — the doc names no card product (grep for
  T4/P40/RTX/9070 finds nothing in docs/design/NEW-FAMILY.md).

## Findings

### Nits (no action required to merge)

- N1. docs/design/NEW-FAMILY.md:186 (section 7 item 8) cites `nc_spec.hpp:20-23` for nemochonk's state
  parts; the parts are described at models/nemochonk/model/nc_spec.hpp:16-18 (lines 20-23 are
  `#pragma once` and includes). The statement itself is correct against :16-18.
- N2. docs/design/NEW-FAMILY.md:7 says "ref/ holds RULES.md only"; ref/ also holds forced-paul.out and
  gguf-headers-nemochonk.md (REPORT-ports-look-143.md:32-34 lists all three correctly).

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Write docs/design/NEW-FAMILY.md, at most 200 lines | done (4969a1aa33; 191 lines) |
| 2a | Every file a family has and why | done (doc section 2, table with both families' files) |
| 2b | Every method of include/saguaro/model/model.hpp: when the host calls it, on which thread, what it must never do | done (doc section 3; every method :474-:530 covered, call sites and threads cited and verified) |
| 2c | The order of start, plan, bind, read, step, save, give-way, stop | done (doc section 4; all eight named steps present, plus the describe+plan pairing as step 2) |
| 2d | Where a family is named outside its folder (CMake, app/model_host, families/, serve/, saguaro.py, tools/, configs/, docs/) as a checklist with file:line | done (doc section 5; every named location checked, all citations resolve) |
| 2e | The tests each family must have | done (doc section 6; 10 items, each cited to both families' CMakeLists and verified) |
| 3 | Check each statement against the code | done (this review re-verified the citations; one line-range nit found, N1) |
| 4 | List what the two families do differently without a reason | done (doc section 7; 11 differences, no reasons attributed, as the plan requires) |
| 5 | Finish with REPORT-ports-look-143.md | done (a25e7b9a01) |

No required item is missing or deferred. No test changed from answered to refused; no assertion weakened.
Plan constraints honoured: review and docs only (no code changed), CPU only (no GPU use), ref/RULES.md
binds (commit per piece — two commits; no push, correctly, pushing is the manager's job).

The REPORT's four open questions are manager calls, not blockers; the report correctly wrote no BLOCKED.md.

## Verdict

MERGE-WITH-NITS — the guide is accurate and complete against the plan; the two nits are a mis-cited line
range (N1) and an imprecise statement about ref/'s contents (N2), neither affecting any technical claim.