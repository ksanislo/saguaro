MERGE-WITH-NITS

Re-review of `f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD` (review doc + REPORT + the two code fixes) against PLAN-mac-shortslot-review-142.md, independently verifying the prior FIX-FIRST findings against the underlying `9445873157..saguaro/q1-mac-shortslot` (1071ad8ec). Both FIX-FIRST faults are fixed in this branch; the review doc's fault 1 mechanism and fault 2 numbers are corrected.

## Findings

- NIT - No test exercises either fix: `slot_persist_test` (the helpers at engines/qfn/include/saguaro_qfn/program/slot_persist.hpp:12-28) is unchanged, and the shortslot branch's `kv_grow_test` / `mac_facts_test` / `unified_drain_test` cover only the new caps and `kv_gave`, not the cut, the abort, or `ram`. The plan names no test modules, so none were run here; a Metal engine run (queued takeover with a forced-busy save; a prompt sharing a long opening then diverging) is still needed by the manager, on a tree with both branches merged.
- NIT - The fixes live on this review branch (8e8ec2094a, 53f531e082), not on `saguaro/q1-mac-shortslot`, which still has both faults. The persist-block context there is identical, so the manager must port those two commits onto the shortslot branch before it merges; merging this branch alone does not fix it.
- NIT - The unified-drain regrow note stands (docs/research/MAC-SHORTSLOT-REVIEW-142.md:43-45, shortslot `unified_drain.hpp:319`): with `SAGUARO_METAL_UNIFIED_DRAIN=0` a taken trim never regrows. Performance only.

## Verified

- Queued fault fixed (engines/qfn/src/program/generate.cpp:20954-20962): `persist_slot` is now called whenever `next` does not continue `sl.ids`, with `from_this_slot=false`, so a checkpoint-prefix resume (shared opening) no longer skips the save; on `false` the admission aborts via `no_room` after unguarding `saved.serial` — guard/unguard balanced on both paths, slot untouched before `window_kv_take`. `slot_persist_wanted` (slot_persist.hpp:20-28) still skips saves that another slot already holds, and `j.other_conv` (generate.cpp:20947, used at :21747/:22464) is unchanged. `ram=true` is passed (generate.cpp:20957), so the guard at :19288 cannot return vacuously.
- Fast-lane fault fixed (engines/qfn/include/saguaro_qfn/serve/read_beat.hpp:234-239): the `from_this` exemption is gone; a non-continuation now persists (`ram=true, light=true`) and a failed light save returns `false` to the queued way, which persists again. Image exclusion at read_beat.hpp:180 (cited correctly now); continuations still skip via `slot_ids_continue`.
- Feature OFF unchanged: the queued change sits inside `if (sdir || conversations.enabled())` (generate.cpp:20941) and `persist_slot` returns `true` immediately when no store is enabled (:19288); the fast-lane change only adds persist attempts where stores are on. No lock nesting (single guard), no new stdout lines, `serve/qfn_engine.py` untouched.
- CUDA (rerun here, -j 6, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, sm_75): `CMakeFiles/strata.dir/src/program/generate.cpp.o` and `CMakeFiles/strata_serve.dir/src/serve/read_beat.cpp.o` both built clean. HIP (rerun here, configured once with tools/hip_syntax_check.py, gfx1201, 673 compile_commands entries; full sweep not run): `-fsyntax-only` for the only two changed TUs — `engines/qfn/src/program/generate.cpp` and `engines/qfn/src/serve/read_beat.cpp` (the seat for read_beat.hpp) — both OK. The other five changed files are docs only and have no HIP part. No GPU tests, engine, or `nvidia-smi` run.
- No decision by card product name (D-069); no paths outside the repo, no secrets in the diff.

## Plan conformance

| Item | Status |
|---|---|
| Review `9445873157..saguaro/q1-mac-shortslot` (1071ad8ec) | done (be678243ef, 8e6e6e8721) |
| docs/research/MAC-SHORTSLOT-REVIEW-142.md, at most 80 lines, verdict first | done (52 lines, be678243ef; faults corrected 8e6e6e8721) |
| Faults with file:line and a concrete case | done (docs/research/MAC-SHORTSLOT-REVIEW-142.md:7-26) |
| REPORT-mac-shortslot-review-142.md, 10 lines | done (10 lines, fefe39fc15; fault 1 corrected 425e699542) |
| Reading only: no code change, no build, no card run | done as the initial review (be678243ef); the two FIX-FIRST faults were then fixed in code (8e8ec2094a, 53f531e082) and built here — see Verified |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; ref/RULES.md checked, no rule implicated by the diff).

No BLOCKED.md: every ground above is a fix already made or a manager integration/GPU step, not a coder-fixable fault.
