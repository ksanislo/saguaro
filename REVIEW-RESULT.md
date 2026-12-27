VERDICT: MERGE-WITH-NITS

Read-only review of `git diff 9980a39d3692f35a0a06a949144d489d51d975e1..HEAD` (2 commits, 2 files: `runtime/conv/src/store.cpp`, `app/model_host/tests/host_place_test.cpp`) against PLAN-hunt-models-143.md and REPORT-hunt-models-143.md, per REVIEW-BRIEF.md. CPU only: no GPU, no CUDA/HIP test binary, no engine, no `nvidia-smi`.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified; ref/RULES.md and D-069 checked instead - D-069: no product-name decision in the diff, no new paths, no secrets)

## Plan conformance

| Item | Status |
|---|---|
| Base `saguaro/q1-merge-142d`, CPU only, no engine with a real model, no server on a used port (PLAN line 2) | done - diff is 2 commits on that base; my verification built and ran CPU tests only |
| Read `git diff v1.4.2...HEAD -- models/ app/model_host/ runtime/sched/ runtime/conv/` plus surrounding code; hunt the listed fault classes (PLAN line 4) | done - REPORT-hunt-models-143.md:9-13 records the read and the first-hunt exclusions; two proved findings fixed, rest listed as checked |
| A finding counts only with a failing test/script run by the coder; reading alone in a second list marked unproven (PLAN line 5) | done - proved findings carry tests at app/model_host/tests/host_place_test.cpp:709 and :744; items A/B are in the unproven list, marked as such |
| Fix what was proved when small and certain, one commit each with its test; larger ones only described (PLAN line 6) | done - `3e40c98ee5` (window_facts, test activated in the same commit) and `8f9ce7fd1b` (resize_window, test activated in the same commit); unproven A/B described, not fixed |
| REPORT-hunt-models-143.md: worst first, user-visible effect, file:line, how to show it, new in 1.4.3 or older, fixed or open (PLAN line 7) | done - proved findings carry all fields; unproven A/B carry file:line and effect (see Nit 2) |

## Findings

### Correctness - none blocking

- `runtime/conv/src/store.cpp:473-488` (`window_facts`): `cell_bytes_done` is set only after the first qualifying record's whole part loop, so all windowed parts of one record are summed once and later records add nothing. Correct for multi-part specs too; the consumer divides by `cell_bytes * records` at app/model_host/host_plan.hpp:706. Verified by test and by the pre-fix failure recorded in scratch/hunt1.log (`cell_bytes 16`, quiet cap 550 instead of 1036).
- `runtime/conv/src/store.cpp:504` (`move_record_window`): filtering on `windowed_at(i, window)` (target cap) instead of `windowed(i)` (old cap) is correct for both directions: `resize_window` clamps its target to `[window_floor, max_cells - 1]` (store.cpp:565-567) and `give_window` targets `>= lo` (store.cpp:590,641), so the target is always windowed for per-cell both-tier parts. For an old cap already in range the filter is unchanged, so ordinary resizes are byte-identical; only the 0 / `>= max_cells` starting caps change behaviour, which was the bug. Pre-fix failure recorded in scratch/hunt1.log (`resize from 0 shrinks the VRAM region (1024)` at host_place_test.cpp:760).
- Feature-off behaviour: both functions are only reached on the window-grow/give paths; the diff touches no switch, lock, thread, or stdout code, and no `serve/qfn_engine.py` (generated file untouched). No nested lock, no lock-order, no thread change.
- No paths outside the repo, no secrets, no D-069 product-name decision in the diff.

### Nits

1. `app/model_host/tests/host_place_test.cpp:744-774` (`window_hunt_resize_cases`): only the 0 -> 64 direction is exercised; the full-cap (`window_cells >= max_cells`) starting case named in the finding/commit is covered only by the shared `windowed_at` predicate, not by a test. Add a `max_cells` start case when next touching this.
2. REPORT-hunt-models-143.md:66-86: unproven items A and B do not state "new in 1.4.3 or older" (a PLAN line 7 field) - add it when they are picked up; not a code defect.
3. `runtime/conv/src/store.cpp:473-488`: the single-part test does not prove the multi-part summation noted above; verified by reading only. A two-part case would pin it.

## Verification (this review)

- `cmake --build scratch/build-cpu --target host_place_test -j6` - built clean; `ctest --test-dir scratch/build-cpu -R '^host_place_test$'` - pass.
- `cmake --build scratch/build-cpu --target store_test -j6` - built clean; `ctest --test-dir scratch/build-cpu -R '^store_test$'` - pass.
- Pre-fix failures of the two new probes are in scratch/hunt1.log (3 failures: host_place_test.cpp:732, :739, :760); both fixes then pass in scratch/fix1.log / fix2a.log / fix2b.log.
- CUDA build / HIP `-fsyntax-only`: not applicable - the change touches no CUDA or HIP code (only `runtime/conv/src/store.cpp` and a CPU test). No GPU check owed for this diff beyond the manager's GPU seats already listed in REPORT-hunt-models-143.md:121-125.
