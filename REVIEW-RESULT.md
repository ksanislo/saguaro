MERGE-WITH-NITS

Review of `git diff 1fd4a8b8b3fb16f515cc7abd86b7534ea5347a71..HEAD` (2 commits, docs only: `docs/research/RECORDED-STEPS.md`, `REPORT-recorded-steps-audit-142.md`). Reading-only change: no code, build, card, or GPU test was involved, so no CUDA/HIP build was triggered and no GPU tests are owed.

## Plan conformance

| # | Required item | Status |
|---|---|---|
| 1 | Reading only: no code change, no build, no card run | done (1f28b5290c, dd1f5d1b61 — docs only) |
| 2 | Engines ds4, ik2, ling, mm3, hy4, glm, qfn each audited | done (docs/research/RECORDED-STEPS.md:47-131) |
| 3 | Every recorded/captured step and buffer address it holds; movement / give-way / regrow / failed-alloc analysis; what drops the recording, with file:line | done (per-engine tables, docs/research/RECORDED-STEPS.md:47-131) |
| 4 | `docs/research/RECORDED-STEPS.md`, at most 200 lines, faults first with concrete failure case, inferred claims marked | done (150 lines, faults at :8-43, 8 `[INFER]` marks) |
| 5 | `REPORT-recorded-steps-audit-142.md`, 10 lines | done (dd1f5d1b61, 10 lines) |

## Findings

### Minor (nits)

- F1 trigger under-specified: `docs/research/RECORDED-STEPS.md:14-19` says prepared stages "still match" when `ws_gen` is unbumped, but `prepare` also requires `p.m == m` and `p.splits` (`models/glimmer/glm_model.cpp:2226`). The concrete replay is a later step at the *old* shape: `ensure_lanes` early-returns at `:2346`, then `prepare` replays the freed `step_logits` address baked at capture (`glm_model.cpp:2128,2167`). The verdict stands; spelling out the old-shape step would make F1 self-contained.
- F1's `grow` note (`docs/research/RECORDED-STEPS.md:20-22`) is a direct-walk hazard, not a recording one: `++ws_gen` at `models/glimmer/glm_model.cpp:1264` precedes `owned()`, so prepared stages are invalidated even when `p[]` goes stale. The audit says this, but grouping it under the same fault heading invites misreading.
- F2 (`docs/research/RECORDED-STEPS.md:32-36`) and F3 (`:43`) have no proven concrete case, by the audit's own admission; both are correctly marked `[INFER]` and the report carries the F2 follow-up as open. Acceptable for a reading-only audit; do not present either as proven.

### Verified

- F1 core mechanism: `DevBuf::ensure` frees before allocating (`models/glimmer/glm_model.cpp:117-124`); `dev_alloc` throws via `ok` (`models/glimmer/glm_mem.cu:18-22,46-50`); `ensure_lanes` bumps `ws_gen` only after `step_logits.ensure` (`glm_model.cpp:2345-2352`); `begin_step` calls it outside the `try` (`:2427` vs `:2430`). Correct.
- F2: `graphs_refill` checks kernel/arg count/sizes/grid/block/smem and re-feeds only `dyn` sites; pointer bytes are debug-only, "never refused" (`src/ds4/ds4_model.cu:26193-26252`). Correct.
- F3: `CK` throws (`src/ling/ling_model.cu:39-44`); both capture sites call `EndCapture`/`Instantiate` under `CK` with no capture reset (`:3936-3940`, `:6262-6266`). Correct as inferred.
- hy4 has no graph capture (grep of `src/hy4/` clean); ds4/ik2/mm3/glm-5/qfn citations spot-checked against source and accurate. No generated file (`serve/qfn_engine.py`) touched; no feature-OFF / lock / thread / stdout concerns apply to a docs-only diff; no paths outside the repo, no secrets, no D-069 product-name decisions.

Rules checked: VER-6, D-069 (no `plans/arch-next/SPEC-saguaro.md` in this worktree; reading-only docs change touches no other SPEC rule)

GPU tests owed: none — no code changed; the report's card-check of a future F1 fix is a post-fix step, not a plan item.
