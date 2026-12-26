FIX-FIRST

Meta-review of `f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD` (be678243ef review doc + fefe39fc15 report) against PLAN-mac-shortslot-review-142.md, verifying the prior reviewer's findings against the underlying `9445873157..saguaro/q1-mac-shortslot` (1071ad8ec, 9 files). The prior reviewer's fix-first verdict on the underlying change stands; the review document itself is not mergeable as written, because its headline fault is misdiagnosed.

## Findings

- HIGH - Fault 1's mechanism is wrong (docs/research/MAC-SHORTSLOT-REVIEW-142.md:7-15, REPORT-mac-shortslot-review-142.md:5). The queued call at generate.cpp:20947 (shortslot) does pass `ram=true` - it is the 6th argument of the `persist_slot` signature at generate.cpp:19280 - and the outer guard at generate.cpp:20935 is `sdir || conversations.enabled()`, so the early `return true` at generate.cpp:19282 cannot be vacuous there: with `ram=true` and either store enabled, the save is attempted. The "no --session-dir, ram=false" concrete case cannot happen. The real defect is narrower and still data-loss: the return is discarded, so a busy/failed save (generate.cpp:19332-19335, 19352-19355) still falls through to `window_kv_take` at generate.cpp:21090 and the first step clamps `used` (window.cpp:3847). The prescribed fix "pass ram=true" is already done; only abort-on-`false` is missing. The fast lane's extra `light=true` (read_beat.hpp:237-238) is a different, non-blocking shape.
- MEDIUM - Fault 2's resize claim is imprecise (review:20-21). `kv_take_cap(262144, 151001, ...)` returns 196608 (runtime/mem/platform/mac_facts.hpp:249-256), and `kv_trim_cap` keeps 196608 (window.cpp:3842, engines/qfn/metal/src/engine/kv_grow.hpp:78); the resize does not discard 150K-200K. The loss is real but via `used = min(used, from)` at window.cpp:3847 plus the new prompt overwriting from its 150K resume - the unsaved tail beyond the checkpoint is gone, the checkpoint alone survives. Substance stands, numbers do not.
- LOW - read_beat.hpp:182 cited for image exclusion; the `r.img` check is at read_beat.hpp:180.
- LOW - The abort-leaves-stale-note nit (review:31-34) is unproven: after an abort the slot is idle, and the next admission calls `window_kv_take` (generate.cpp:21090 / read_beat.hpp:249), overwriting `shrink_to`/`taken` before any step on that slot. No path to a step consuming the stale note is shown.

## Checked and sound

- CUDA/HIP: verified by inspection against the shortslot tree - `CudaStep::window_kv_take` is the shared CUDA/HIP seat and empty (engines/qfn/src/core/step_cuda.cpp:194), the new calls dispatch virtually (generate.cpp:21090, read_beat.hpp:249), the `window_kv_taken` drain hook sits inside `#if defined(SAGUARO_GPU_METAL)` (generate.cpp:23271, call at :23393), and `kv_take_cap`/`kv_trim_cap` callers are Metal-only. No CUDA build / HIP syntax check was run: this diff is documentation only and PLAN-142 forbids builds; the underlying branch is not HEAD, so a build here would not exercise it. No GPU tests run; none named by the plan.
- Continuation protection, new-test gating on new symbols with no cut/abort/ram coverage, and the drain `kv_gave` claim (unified_drain.hpp:319) check out.
- No decision by card product name (D-069); no paths outside the repo, no secrets in the diff.

## Plan conformance

| Item | Status |
|---|---|
| Review `9445873157..saguaro/q1-mac-shortslot` (1071ad8ec) | done (be678243ef) |
| docs/research/MAC-SHORTSLOT-REVIEW-142.md, at most 80 lines, verdict first | done (48 lines, be678243ef) |
| Faults with file:line and a concrete case | done in form (be678243ef); fault 1 mechanism wrong, see HIGH above |
| REPORT-mac-shortslot-review-142.md, 10 lines | done (fefe39fc15) |
| Reading only: no code change, no build, no card run | done |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; ref/RULES.md checked, no rule implicated by the diff).

Fix the review doc's fault 1 (and fault 2's numbers), then the underlying change still needs the two code fixes: abort queued admission on `persist_slot` returning `false`, and persist on shared-opening divergence. No BLOCKED.md: both grounds are fixable code faults, not manager actions or missing tools.
