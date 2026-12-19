# REVIEW-RESULT.md - review of p4-unit-13 (R30 out of QFN main() - moves only)

VERDICT: FIX-FIRST

Scope: `git diff e4bfb933b6ebcb28fc51a88721599975aa987e8b..HEAD` (2 commits: the move `c876574dc`, the
report `3ffa36ffe`) against PLAN-p4-unit-13.md and REPORT-p4-unit-13.md. Reviewer ran the plan-named
CPU checks one at a time and the CUDA sm_75 build (build-only, never run); no GPU binary, no engine,
no nvidia-smi; nothing outside the worktree read, listed or written; no sub-agents.

The verdict is FIX-FIRST on one ground only: the plan names the HIP syntax check among the unit's
checks and the coder deferred it to the manager (report §3/§5 - no `/opt/rocm` on this host). The
brief's binding rule - a required item deferred by the coder is FIX-FIRST, whatever the reason given -
leaves no merge verdict available. The reviewer shares the constraint (cannot read outside the
worktree) and did not attempt the tool. There is no code fix for this: the manager runs the one named
command (report §5: `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
engines/qfn/src/program/generate.cpp`) and, per the map's G1, the on-card split-plan identity; with
those green the unit merges. Everything else is done and independently verified; findings below are
nits on the report's prose, not on the code.

## Plan conformance

Every numbered requirement of PLAN-p4-unit-13.md (no PLAN-UPDATE or RCA is named by it; the binding
document it names is ref/REPORT-p4-split-map-2.md section 7, read as instructed):

| # | Plan item | Status |
|---|---|---|
| 1 | Move the map's R30 - the split search, 628 lines - out of QFN main() into engines/qfn/src/exec/ ("(+ model/, experts/ as the map says)"; the map's "must split" note is about the GpuStage type R17, not R30's contents - map caveat (b) and §10 Q1; the map's table assigns R30 to exec/ alone) | done (`c876574dc`): `engines/qfn/src/exec/split_search.cpp` + `engines/qfn/include/strata/exec/split_search.hpp`, region 628 lines, verified byte-identical between the map's base `618d88c56b` (5951-6578) and int-14f (6544-7171) by this review. The plan's own "touch ONLY your unit's region" forbids moving R17, and waiting contradicts "do it"; the coder took the seam Q1 names (the one int field: `stage_dev` + `stage_count`) plus `add_foreign`/`probe_pcie_h2d_gbps` injected per the unit-7 pattern (bindings verified: generate.cpp:5427 and :2802 match the state's signatures). Disclosed deviation (report §7.1-7.2) - the manager should ratify the seam, but nothing is left undone |
| 2 | The 10 split-knob env reads move with the search | done: all 10 `getenv` lines over the 9 knob names moved (verified identical in split_search.cpp; the normalized diff shows no change on any of them); ledger gains the 9 `(exec/split_search.cpp, ...)` pairs, `check_env_ban.py` rc 0 re-run by this review. `SAGUARO_SPLIT_POSTCACHE_MIB` is not one of the region's 10 - its definition is R29's last lines and its value is read outside the region; the state carries it by const ref (correct) |
| 3 | The unit-5/6/7 way: one verbatim move commit, header + namespace `strata::exec` | done: `c876574dc` is the single move commit; header at `engines/qfn/include/strata/exec/split_search.hpp`, `namespace strata::exec` (split_search.cpp:36) |
| 4 | Call sites unchanged | done as the series delivers it (units 8/11/12's precedent, disclosed): the 11 sites are only qualified with the struct as the new first argument - this review checked every hunk: positions and arguments otherwise unchanged (old 7180/7207 -> 6597/6622, 9050/9370, 10067, 11084/15466/15923/15972/16187, 13639) |
| 5 | Separate from any cleanup | done: the commit carries the move + the bookkeeping the build and tools require (two CMake source-list lines, the ledger, the MOVED dict R30 entry); no cleanup elsewhere - the pre-existing `-Waddress` at generate.cpp:19654 verified found-as-is (same statement at base 20239) |
| 6 | Behaviour identical: CPU build + ctest | done, and re-run by this review: configure rc 0, `cmake --build scratch/build-p4u13-base` rc 0 ("ninja: no work to do" - outputs match HEAD), ctest 141/143 with exactly the known host-env pair (113 `pool_tasks_test` Timeout, 130 `pool_cores_test` Failed) and the 4 GPU-gated skips; #58 passed on this host's runs. No test file touched, none flipped, no assertion weakened (the diff's 8 files include no test) |
| 7 | The launch-order check p4-unit-1 used | done to the extent the tree allows, disclosed: no launch-trace test exists (re-verified by this review: 0 matches for `launch.trace\|launch.order\|kernel.order` over tests/, engines/qfn/tests/, serve/, tools/). Substitute arms hold: 0 `<<<` in split_search.cpp (re-verified); the moved body's CUDA surface is host-side queries only; zero kernel-target/flag change (the CMake diffs are the two source-list lines) |
| 8 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done, re-verified: `scratch/build-p4u13-cuda` cache carries nvcc 13.1 + arch 75, `--target strata` rc 0 ("ninja: no work to do" at HEAD); the logs show 210/210, zero warnings from the new files, the one `-Wmissing-field-initializers` (carve_memo) fixed before the commit via the header's default member initializer, the single `-Waddress` pre-existing. Binary built, never run (no GPU) |
| 9 | The HIP syntax check | deferred by the coder to the manager (report §3/§5): no `/opt/rocm` on this host; the tool needs ROCm's clang and the reviewer shares the outside-worktree constraint. Substitute evidence verified green: `check_hip_compat.py` rc 0 + `test_hip_compat.py` OK (re-run by this review). This deferral is the verdict's only ground (brief: deferred required item -> FIX-FIRST, whatever the reason) |
| 10 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (`3ffa36ffe`): §2 the seven files + line counts (verified: 7 files +874/-646 matches the move commit; 628-line region verified), §6 per-branch merge simulations (units 8/10/11/12 + the MOVED-dict keep-all convergence). Report prose nits N1-N3 below |
| 11 | Named paths, plain commit messages, no attribution lines, no push | done: two commits, named-path adds, trailer grep over both messages = 0 (no Co-Authored-By / Claude-Session / Assisted-by); no push recorded (branch `saguaro/q1-p4-unit-13`, local) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree - as units 8/10's
reviews noted; a pure verbatim move of host-side search code touches no SPEC rule's behaviour, no
numerics, no kernel, no engine/spec surface, no spec.lock).

## Findings by severity

### Blocking (the verdict's ground)

- B1. The plan-named HIP syntax check was not run and is deferred to the manager (report §3: "cannot run
  here - no `/opt/rocm` on this host"; §5). Not runnable by the reviewer either (outside-worktree path).
  Manager-owed, command given in report §5. Substitute evidence verified: check_hip_compat rc 0, CUDA
  sm_75 build rc 0, stub gate - but the brief's rule binds: deferred -> FIX-FIRST.

### Manager-owed GPU/HIP work (listed, not run - report §5, none run by the reviewer)

- G1. The on-card split-plan identity after R30's move (map §9: stage_room's cudaMemGetInfo decides
  placement, so the move is G1 and the plan must come out identical on the card). The sm_75 build here
  is build-only.
- G2. The HIP syntax check (B1's command).
- G3. The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt edited;
  no macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- G4. G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

### Correctness review - no bugs found

The move was verified independently, not taken on the report's word:

- Verbatim chain: the base region (generate.cpp 6544-7171 at e4bfb933) extracted and diffed against
  split_search.cpp with comments and whitespace normalised (scratch/p4/review_normdiff.txt): every one
  of the diff's hunks is one of the disclosed rewrite classes - `state.`-prefixed capture reads, the
  four qualified calls, `stages[i-1]->dev` -> `state.stage_dev(i-1)`, the five function signatures, the
  `return 0` fall-through, the carve state's move to defaulted members. No statement, order or argument
  changed. The region is byte-identical between the map's base `618d88c56b` (5951-6578) and int-14f
  (6544-7171) - diff clean, re-run by this review.
- Control flow: the region's two failure returns (`return 2` no-valid-split, `return 1` carve failure)
  come back as run_split_search's return and main() carries them out (generate.cpp:6584-6585); the
  split_at bounds loop stays outside the feature gate exactly as in the base (split_search.cpp:670-675);
  the feature-OFF path is unchanged - the search body is skipped, the bounds loop is a no-op on an empty
  split_at, and the four accessors behave as before (carve_bytes short-circuits on `late_weights`,
  stage_of/gdn_snapshot_bytes are pure reads of the same state).
- State semantics: the 33 designated initializers (generate.cpp:6550-6583) bind by reference what the
  `[&]` captured; `.split_at = split_at` keeps the write-back visible to main() (the `stages[i]->lb =
  split_at[i]` line after the entry call reads it); the `profile.swap(mine)` after the search cannot
  affect the accessors (none reads profile - checked); the `stage_dev` lambda (generate.cpp:6580)
  matches `stages[i]->dev` and `stages` outlives the state (main()-local).
- The three callables' signatures match their declarations (add_foreign: generate.cpp:5427;
  probe_pcie_h2d_gbps: generate.cpp:2802, file-scope, converts to the std::function).
- The `place_with_reserve` static's move into stage_room (split_search.cpp:89-92) shifts the getenv read
  from main()'s declaration point to the first stage_room call; unobservable - one reader of
  SAGUARO_SPLIT_OWN_PLACE repo-wide, nothing writes the name at runtime (disclosed, report §7.6).
- No new locks, no threads, no nested acquire; all search output stays on stderr, verbatim - no stdout
  interleaving change. No generated file touched (serve/qfn_engine.py, engines/qfn/serve/, wire/,
  tuning/: zero-line diffs). No paths outside the repo and no secrets in the new files.

### Nits (report prose only - no code impact, no action required before merge)

- N1. Report §1/§7.3: "the base region carries 22 `= [` lambda definitions" - the region carries 25
  (21 auto-named + 4 const-typed immediates: place_with_reserve, link_abs, split_uniform, kAutoLendPct;
  re-counted by this review). The map's "25 lambdas" is right; the report's 25-vs-22 "reconciliation"
  is itself a miscount.
- N2. Report §1: "the remaining 19 moved verbatim into run_split_search (the 17 nested `auto` lambdas +
  `kAutoLendPct` + the gate's `chunk_bytes`)" - chunk_bytes is one of the 17 (double-counted), and
  link_abs + split_uniform (also moved into run_split_search) are uncounted; the actual figure is 20.
- N3. Report §2/§1: the header is "new, 120 lines" (it is 121); the region is cited as "lines
  6545-7172" (the lambda region is 6544-7171 - one line off at each end; the 628-line count is right).

## Reviewer's checks run (CPU-only, one at a time)

- `python3 tools/check_env_ban.py` rc 0; `python3 tools/gen_env_switch_table.py --check` rc 0;
  `python3 tools/gen_region_map.py --check` rc 0 (R30 resolved in its new home) +
  `python3 tools/test_gen_region_map.py` 26 OK; `python3 tools/check_hip_compat.py` rc 0 +
  `python3 tools/test_hip_compat.py` OK.
- `cmake -S engines/qfn -B scratch/build-p4u13-base -G Ninja -DSAGUARO_BUILD_TESTS=ON` rc 0;
  `cmake --build scratch/build-p4u13-base` rc 0; `ctest --test-dir scratch/build-p4u13-base -j4`
  141/143 (known host pair only).
- `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 (build-only; cache verified
  nvcc 13.1 + arch 75).
- The verbatim-chain and coordinate re-verifications above; the launch-order substitute greps.
- `python3 tools/review_lint.py REVIEW-RESULT.md` - run on this file.

GPU tests not run by the reviewer (left to the manager): none - no GPU binary was built to run or run;
the CUDA sm_75 target was only compiled. The manager-owed list is G1-G4 above.