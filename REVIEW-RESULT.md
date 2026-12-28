# REVIEW-RESULT-mem-low-ram-144

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 947ffb54..HEAD` (one commit, d23eec868c: `runtime/mem/tests/low_ram_surge_test.cpp` + its CMake target) against PLAN-mem-low-ram-144.md and REPORT-mem-low-ram-144.md. Rebuilt the target from the committed source (CPU build dir `scratch/build-cpu`, CUDA/HIP off as configured, 6 jobs) and ran the plan's one test module: `ctest -R ^low_ram_surge_test$` -> 1/1 passed (the report's 72-check claim holds; the binary prints the count on success).

Rules checked: MEM-7, MEM-9, MEM-11 (the ids the change's `@rule` tags carry, runtime/mem/tests/low_ram_surge_test.cpp:1-2, and the give-line rule the report cites; plans/arch-next/SPEC-saguaro.md is not present in this worktree, so the ids are named from the change itself)

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Find what gives way, in which order, at which thresholds; name file:line | done (REPORT section 1; no code owed - investigation. Spot-checked citations: planner.hpp:63 kReserveFloorBytes and :388 reserve max(4 GiB, 10 %); pressure.hpp:179 kHostFloorBytes, :374-378 kHostGiveOrder, :518 beat_at; broker.hpp:325-328 external_pressure, :373-398 give_through_table; generate.cpp:12877 foreign_host_tick; store.cpp:1746-1749 keep_limit; host_ram.hpp:38-46 free_now; host_main.cpp:1103-1107 chats_room wiring, :1258 ledger line; qfn_expert_host.cpp:238-247 give_ram; park_policy.hpp swap_high - all found as cited) |
| 2 | A test over fake signals: 6 GiB taken within 10 s then given back; nothing ends, the reserve kept again within a few seconds, what was given comes back later | done (commit d23eec868c; the test pins all three claims and passes - re-run here) |
| 3 | Is chats-at-rest-in-RAM-while-3-GB-swapped right? Propose, do not change | done (REPORT section 3: proposal only, no code change - matches the diff, which touches no production source) |

No required item is missing or deferred; no test was changed from answered to refused and no pre-existing assertion was weakened (the branch adds a new test only).

## Findings

### Nits

1. **Vacuous assertion after the CLEAR** - runtime/mem/tests/low_ram_surge_test.cpp:237 `check(unpins == 0, "the parks covered the round: step 3 (the unpin) never had to run")` runs after the whole beat loop, but the drain's CLEAR branch already resets `unpins = 0` at :153, so the check passes even if a round HAD run the unpin. To pin the claim it states, it would have to record whether `unpins` was ever non-zero during the rounds (e.g. a `saw_unpin` flag set in the drain at :179) and assert on that flag. Minor: the episode's own figures (the tier's 512 MiB plus the one 2 GiB park cover the 256 MiB rounds; `parked_total == 1` at :236) show the unpin never fired, but the check as written proves nothing.

### Disclosed limitation (not a plan violation)

2. The drain at runtime/mem/tests/low_ram_surge_test.cpp:146-180 is the test's stand-in for `foreign_host_tick` (engines/qfn/src/program/generate.cpp:12877), not the engine's code: the test pins the real `PressureMonitor`, the real `Broker::external_pressure` walk and the compiled `kGiveWayOrder` (rank 5 read from the table at :57-61, D-002 honoured), but the engine's own ordering code is re-enacted, not exercised. The plan asked for a CPU test over fake signals and the report says this plainly (REPORT section 2), so this is a stated boundary, not a hidden skip; the engine-side order is what the manager's card run must confirm (below).

### Checked and clean

- **Feature-OFF path**: the diff adds one test file and one CMake test target; no production source is touched, so every existing path is byte-identical. `serve/qfn_engine.py` (edited directly since 12-05) is unchanged, and no generated file changed.
- **Locks / threads / stdout**: the test is single-threaded (`beat_at` driven synchronously, :211); the broker and monitor log sinks append to vectors from that one thread - no nested acquire, no interleaved stdout.
- **No paths outside the repo, no secrets**: the test reads no files and names no absolute path (the pressure_test/host_signals_test fake-signal pattern holds).
- **D-069**: no decision keyed to a card's product name anywhere in the diff; the report's "P40" mention describes the seen machine, not a code branch.
- **HIP**: the branch changed `CMakeLists.txt` and a pure-C++ test - no HIP part in either file, so no HIP syntax check was run (stated here per the rule; `tools/hip_syntax_check.py` configure/sweep not needed for this diff).
- **CUDA**: no CUDA target is touched by the diff, so there is no CUDA build owed; nothing was deferred.

## GPU tests left to the manager (none owed by this branch, none run here)

Per the report's card-side confirmations, on the 32 GB PC with the P40:

1. Reproduce the episode with real signals and check the log shows `mem.pressure_host_enter{cause=floor}`, `mem.give{from_owner=experts,...,rank=5}`, the park lines and `sched.resume`, that no answer ends under pressure, and the ledger line back to the reserve.
2. A 1.4.0-style soak on that box afterwards.