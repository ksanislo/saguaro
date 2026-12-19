# REVIEW-RESULT.md - review of p4-unit-13 (R30 out of QFN main() - moves only), re-review at HEAD after the fix pass

VERDICT: FIX-FIRST

Scope: `git diff e4bfb933b6ebcb28fc51a88721599975aa987e8b..HEAD` (5 commits: the move `c876574dc`, the report
`3ffa36ffe`, the first review `742c6c5bc`, the report's prose fixes `f96a4e8d1`, the fix disposition `5eff5218b`)
against PLAN-p4-unit-13.md, REPORT-p4-unit-13.md (as fixed) and FIX-REPORT.md. This is the re-review the fix pass
asked for: every load-bearing claim re-verified first-hand, not taken on the report's or the first review's word.
The reviewer ran the plan-named CPU checks one at a time and the CUDA sm_75 build (build-only, never run); no GPU
binary, no engine, no nvidia-smi; nothing outside the worktree read, listed or written; no sub-agents; relative
paths only; this review's outputs under scratch/review/.

The verdict is FIX-FIRST on one ground only: the plan names the HIP syntax check among the unit's checks and the
coder deferred it to the manager (report §3/§5; FIX-REPORT B1 leaves it manager-owed). The brief's binding rule -
a required item deferred by the coder is FIX-FIRST, whatever the reason given - leaves no merge verdict available.
The reviewer shares the constraint (the tool drives ROCm's clang at an outside-worktree path - hip_syntax_check.py:94,
the FileNotFoundError at :96-97, `--rocm` default /opt/rocm at :118) and did not attempt it. There is no code fix
for this: the manager runs the one named command (report §5) and, per the map's G1, the on-card split-plan identity;
with those green the unit merges. Everything else is done and independently verified; the fix pass's prose
corrections (the first review's N1-N3) are correct as fixed (each figure re-counted here, see Nits).

## Plan conformance

Every requirement of PLAN-p4-unit-13.md (the plan carries no numbered items; no PLAN-UPDATE or RCA is named by it -
the binding document it names is ref/REPORT-p4-split-map-2.md, present in this worktree: section 7 "Unit 13",
section 10 Q1 and the R17/R30 manifest rows, read as instructed):

| # | Plan item | Status |
|---|---|---|
| 1 | Move the map's R30 - the split search, 628 lines - out of QFN main() into engines/qfn/src/exec/ ("(+ model/, experts/ as the map says)"; "take the split the map proposes") | done (`c876574dc`): `engines/qfn/src/exec/split_search.cpp` (688 lines) + `engines/qfn/include/strata/exec/split_search.hpp` (121 lines). The map's table assigns R30 to exec/ alone (map row 116) and marks the "must split" note against R17 GpuStage - a separate region with its own row (map row 103) whose model/+experts/+exec split §10 Q1 leaves open ("if the split is preferred, unit 13 waits"); the plan's own "touch ONLY your unit's region" forbids moving R17 here, and waiting contradicts "do it". The coder took the seam Q1 names (caveat (b): the barrier is "one int field" - `stage_dev` + `stage_count`) plus `add_foreign`/`probe_pcie_h2d_gbps` injected per the unit-7 pattern; disclosed (report §7.1-7.2), bindings verified at int-14f (generate.cpp:5426 add_foreign, :2802 probe_pcie_h2d_gbps, :6368 mtp_first, :6375 profile - all match the state). The manager should ratify the seam (I2); nothing is left undone. The region verified byte-identical between the map's base `618d88c56b` (5951-6578) and int-14f (6544-7171) - diff clean, re-run by this review |
| 2 | The 10 split-knob env reads move with the search | done: the 10 `getenv` lines over the 9 knob names are byte-identical between the base region and split_search.cpp (diff clean, re-run here); the ledger gains the 9 `(exec/split_search.cpp, ...)` pairs, `check_env_ban.py` rc 0 re-run by this review (3144 reads, 2289 pairs); generate.cpp no longer getenvs any of the 8 dropped names (verified; the one remaining hit is a comment at :6444). `SAGUARO_SPLIT_POSTCACHE_MIB` is not one of the region's 10 - its definition is R29's last lines (generate.cpp:6540-6543, stays) and its value is read outside the region; the state carries it by const ref (correct). `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair stays - the ledger and generate.cpp:9685/:10758 verified |
| 3 | Units 8-13 parallel on the same base: touch ONLY your unit's region and its new files | done: the 7 code files are generate.cpp (the region + the include + the 11 call sites), the two new files, the two CMakeLists source-list lines; plus the two shared artifact files (the ledger, the MOVED dict - the unit-10/12 precedent, disclosed report §7.5). R17 stayed (map row 103's region untouched); units 8/10/11/12's regions untouched - their sides' content intact in every merge simulation re-run at the current tips (I1) |
| 4 | The unit-5/6/7 way: one verbatim move commit (header + namespace `strata::<dir>`), call sites unchanged, separate from any cleanup | done: `c876574dc` is the single move commit (7 files +874/-646, verified); header `engines/qfn/include/strata/exec/split_search.hpp`, `namespace strata::exec` (split_search.cpp:36); the 11 call sites are only qualified with the struct as the new first argument - every hunk checked: positions and arguments otherwise unchanged (old 7180/7207, 9050/9370, 10067, 11084/13639/15466/15923/15972/16187); the commit carries the move + the bookkeeping the build and tools require, no cleanup - the pre-existing `-Waddress` (now generate.cpp:19654) verified as the same statement at base 20239, outside the region |
| 5 | Behaviour identical: CPU build + ctest | done, and re-run by this review: the base cache verified (Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF), `cmake --build scratch/build-p4u13-base` rc 0 ("ninja: no work to do" - outputs match HEAD), ctest 141/143 ("2 tests failed out of 143") with exactly the known host-env pair (#113 `pool_tasks_test` Timeout, #130 `pool_cores_test` Failed), the 4 GPU-gated skips (#124/#126/#127/#128) and #58 passing on this host's runs. No test file in the diff, none flipped answered->refused, no assertion weakened. The CPU build does not compile the moved TUs (the GPU gate excludes them, 0 `split_search` references in build.ninja - as for units 5/6/12, disclosed report §7.8); the compile evidence is the stub gate + the CUDA sm_75 build (row 7) |
| 6 | The launch-order check p4-unit-1 used | done to the extent the tree allows, disclosed: no launch-trace test exists (re-verified by this review: 0 matches for `launch.trace\|launch.order\|kernel.order` over tests/, engines/qfn/tests/, serve/, tools/). The substitute arms hold: 0 `<<<` in split_search.cpp; the moved body's whole CUDA surface is host-side queries (`cudaMemGetInfo` x4, `cudaDeviceGetAttribute` x4, `cudaGetErrorString` x2, `cudaGetLastError` x2, `cudaSuccess` x2, `cudaError` x1 - re-counted here) and the two `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (split_search.cpp:57/:286 <-> base extract :13/:233, re-verified); zero kernel-target/flag change (the CMake diffs are the two source-list lines) |
| 7 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done, re-verified: `scratch/build-p4u13-cuda` cache carries nvcc 13.1 (V13.1.115) + arch 75 + SAGUARO_ENABLE_CUDA=ON; `--target strata` rc 0 ("ninja: no work to do" at HEAD); `split_search.cpp.o` stamped against the source; `saguaro-qfn` linked (117,539,040 bytes), never run. The report's zero-warning claims (the new files clean; the one `-Waddress` pre-existing) are consistent with the row-4 verification |
| 8 | The HIP syntax check | missing - deferred by the coder to the manager (report §3: "cannot run here - no /opt/rocm on this host"; §5; FIX-REPORT B1: "not fixed; manager-owed"). Not runnable by the reviewer either (outside-worktree path). Substitute evidence verified green by this review: `check_hip_compat.py` rc 0 + `test_hip_compat.py` 10 OK (re-run), the CUDA sm_75 build rc 0, the stub gate rc 0 on both TUs (coder). This deferral is the verdict's only ground (brief: deferred required item -> FIX-FIRST, whatever the reason) |
| 9 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (`3ffa36ffe`, prose fixes `f96a4e8d1`): §2 the seven files + line counts (verified: +874/-646, generate.cpp +53/-638, 33,427 -> 32,842 - both line counts re-measured); §6 per-branch merge simulations - re-run by this review at every active branch's CURRENT tip (I1): the predicted shapes hold; the report's own figures re-checked after the fixes (25 lambdas, 20 moved, 121-line header, 6544-7171 - see Nits) |
| 10 | Named paths, plain commit messages, no attribution lines, no push | done: 5 commits on the branch, named-path adds (the move commit's 7 named files verified), trailer grep over all 5 subjects and bodies = 0 (no Co-Authored-By / Claude-Session / Assisted-by); no push recorded (branch `saguaro/q1-p4-unit-13`, local) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree - no plans/ directory, not
tracked by git, and ref/ carries only REPORT-p4-split-map-2.md; a pure verbatim move of host-side search code
touches no SPEC rule's behaviour, no numerics, no kernel, no engine/spec surface, no spec.lock - as units 8/10/11/12's
reviews noted).

## Findings by severity

### Blocking (the verdict's ground)

- B1. The plan-named HIP syntax check was not run and is deferred to the manager (report §3/§5; FIX-REPORT B1).
  Not runnable by the reviewer either (outside-worktree path). Manager-owed, command given in report §5:
  `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
  engines/qfn/src/program/generate.cpp`. Substitute evidence verified: check_hip_compat rc 0, CUDA sm_75 build
  rc 0, stub gate - but the brief's rule binds: deferred -> FIX-FIRST, whatever the reason.

### Manager-owed GPU/HIP work (listed, not run - report §5, none run by the reviewer)

- G1. The on-card split-plan identity after R30's move (map §9: stage_room's cudaMemGetInfo decides placement, so
  the move is G1 and the plan must come out identical on the card). The sm_75 build here is build-only.
- G2. The HIP syntax check (B1's command).
- G3. The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt edited; no
  macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- G4. G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

### Correctness review - no bugs found

The move was verified independently, not taken on the report's word:

- Verbatim chain, closed end to end: the base region (generate.cpp 6544-7171 at e4bfb933) is byte-identical to
  the map's base extract (5951-6578 at 618d88c56b) - diff clean, re-run by this review - and byte-identical to the
  coder's own base extract (scratch/p4/base_region_u13.txt). The normalized diff (comments and whitespace
  normalised; scratch/review/norm2.diff.txt, 378 lines) has every hunk in one of the disclosed rewrite classes:
  `state.`-prefixed capture reads, the five function signatures, `stages[i-1]->dev` -> `state.stage_dev(i-1)`,
  the qualified accessor calls, the `return 0` fall-through + the includes/namespace scaffolding, and the
  carve_ok/carve_memo declarations moving to the header's defaulted members. The re-assembly diff
  (scratch/p4/assembled_u13.txt vs the committed file) is exactly the 4 disclosed manual fixes, at the claimed
  lines (:235/:476 `state.profile[r].first`, :291 `qsa_shapes(state.g)`, :320
  `bytes_needed_no_ring(state.g, ss, c)`) - re-verified by diff, not by count.
- State semantics: the 33 designated initializers (generate.cpp:6551-6583) bind by reference what the `[&]`
  captured - every initializer's variable and type verified against main()'s locals at int-14f (wt :5593
  non-const WeightTable, err :5006, profile :6375, split_at :4470, K :5215, mtp_first :6368, the nine Options
  fields :709-929, the reserve figures :6492-6543 - all declared before the construction, all matching the
  header's member types); `.split_at = split_at` keeps the write-back visible to main(); `stage_dev`
  (`[&](size_t i) -> int { return stages[i]->dev; }`) and `stage_count = (int) stages.size()` match the base's
  reads exactly; `add_foreign` (generate.cpp:5426) and `probe_pcie_h2d_gbps` (:2802, file scope) match the
  std::function members. The `profile.swap(mine)` after the search cannot affect anything: no accessor reads
  profile (re-verified - the only non-state profile hits in split_search.cpp are comments and a sayings string).
- Control flow: the region's two failure returns (`return 2` no-valid-split, `return 1` carve failure) and the
  bounds loop's `return 2` come back as run_split_search's return and main() carries them out
  (generate.cpp:6585-6586) - the same exits main() had in the base. The bounds loop stays outside the feature
  gate in both (the base's bounds loop at generate.cpp:7160 - region extract :617 - right after the gate's
  closing brace at :7159; the new one at split_search.cpp:670-676 after the gate's closing brace at :669, with
  `return 0;` closing the function after it) - verified brace-by-brace against the base. The feature-OFF path is
  unchanged: the search body is skipped on the same two variables by reference at the same point, the bounds loop
  is a no-op on the empty split_at, stage_of returns 0 exactly as before, and the 11 call sites keep their
  statements, positions and arguments.
- The `place_with_reserve` static's move into stage_room (split_search.cpp:89-92) shifts the getenv read from
  main()'s declaration point to the first stage_room call; unobservable - one reader of SAGUARO_SPLIT_OWN_PLACE
  repo-wide, nothing writes the name at runtime (disclosed, report §7.6). The header keeps `search = false` as
  the function's default (split_search.hpp:116), so the 4-argument call at generate.cpp:9482 keeps the base's
  default.
- No new locks, no threads (0 mutex/lock/thread hits in split_search.cpp - re-verified); all search output stays
  on stderr, verbatim, at the same call positions - no stdout interleaving change. No generated file touched
  (serve/qfn_engine.py, engines/qfn/serve/, wire/, tuning/: none in the 10-file diff). No paths outside the repo
  and no secrets in the new files (grep re-run; the only hits are "tokens" in comments).
- The header is device-free as claimed (only <cstddef>/<cstdint>/<functional>/<map>/<set>/<string>/<utility>/
  <vector> + the three strata::core forward declarations - read in full); the .cpp is device-coupled like the code
  it moved from, and joins the strata target inside the GPU gate (engines/qfn/CMakeLists.txt:1350) and the Metal
  executable's list (engines/qfn/metal/CMakeLists.txt:169) - both diffs verified.
- The MOVED dict entry resolves in the new home: `gen_region_map.py --check` rc 0 with "R30 carve_bytes def@61
  range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)" - re-run by this review; the 26 tool tests OK.

### Informational (no action required before the manager's card work)

- I1. The report §6 merge simulations were run at the tips as of writing (unit-11 @ `0fe613283`, unit-12 @
  `34ef953f2`); both branches have since moved to their own review commits (unit-11 -> `cffc57256`, unit-12 ->
  `0056e718e`). This review re-ran all four simulations at the CURRENT tips (`git merge-tree --write-tree`;
  dangling objects only, no working-tree or ref change): unit-8 @ `9f3ca0bd4` the include-slot keep-both
  (vs their `platform/host_telemetry.hpp`), CMakeLists + gen_region_map auto-merge; unit-10 @ `529851491` CLEAN
  but for the artifact below; unit-11 the same include slot (vs their `model/control_vectors.hpp`) and the MOVED
  dict auto-merges keep-both (R30 numeric position + their R24 appended - verified in the merged tree); unit-12
  the include slot (vs their `mem/chunk_plan.hpp`) + the ledger's SPLIT_* adjacent-drop overlap exactly as the
  report describes (their SPLIT_CHUNK16K drop vs my SPLIT_COVER_B/_LINK_ABS/_MISS_MS drop in one context window,
  keep-all resolution). The predicted shapes hold. New since the report's survey: REVIEW-RESULT.md is an add/add
  conflict at every sibling tip - each unit branch carries its own review record at the same path (the report's
  simulations ran from `c876574dc`, before this branch's review record existed). That is an integration-process
  fact for the manager, not a unit defect - every unit writes the file per its brief, and the siblings' own
  reviews (on their branches) re-simulated against unit-13 and found only the benign classes.
- I2. The plan's "(+ model/, experts/ as the map says)" / "take the split the map proposes": the map's table
  assigns R30 to exec/ alone and its "must split" note is caveat (b)'s about the R17 GpuStage type (map row 103,
  a separate region), whose model/+experts/+exec split §10 Q1 leaves open and whose wholesale move the plan's own
  "touch ONLY your unit's region" forbids here. The coder's seam (report §7.1-7.2) is the reading consistent with
  both plan constraints; disclosed, nothing left undone. The manager should ratify the seam (the first review
  asked the same).
- I3. unit-9: the report says "no branch"; a branch ref `saguaro/q1-p4-unit-9` exists but points at unit-8's tip
  (`9f3ca0bd4`) - an alias with no unit-9 work of its own. No impact on this unit.
- I4. The fix pass (`f96a4e8d1` + `5eff5218b`) is prose-only (REPORT-p4-unit-13.md + FIX-REPORT.md, verified by
  diff) - no code, no test, no build affected, consistent with FIX-REPORT's "no test re-run" reasoning.

### Nits

- The first review's N1-N3 are fixed in `f96a4e8d1`, and each corrected figure re-verified by this review against
  the tree, not taken on the fix report's word: the base region carries 25 `= [` lambda definitions (21 auto-named
  - the map's contents list, including the four accessors - + the 4 const-typed immediates place_with_reserve,
  link_abs, split_uniform, kAutoLendPct; re-counted: 25); 20 moved verbatim into run_split_search (the 17 nested
  `auto` lambdas at split_search.cpp:116-597 + link_abs :155 + split_uniform :156 + kAutoLendPct :213;
  place_with_reserve :89 is the 21st non-accessor lambda and moved into stage_room; 4 accessors + 1 + 20 = 25);
  the header is 121 lines (`grep -c ''` = 121, `wc -l` = 120 - the last line has no trailing newline) and the
  region is generate.cpp 6544-7171 (the anchors verified: :6544 opens gdn_snapshot_bytes, :6543 is kPostCacheMib's
  closing `}();`, :7171 closes stage_of, :7172 is the next section's comment). The fixed report carries no stale
  figures (the remaining "5951-6578" citations are the map's own coordinates, correctly cited). No new nits found.

## Reviewer's checks run (CPU-only, one at a time)

- `python3 tools/check_env_ban.py` rc 0; `python3 tools/gen_env_switch_table.py --check` rc 0;
  `python3 tools/gen_region_map.py --check` rc 0 (R30 resolved in its new home) +
  `python3 tools/test_gen_region_map.py` 26 OK; `python3 tools/check_hip_compat.py` rc 0 +
  `python3 tools/test_hip_compat.py` 10 OK.
- `cmake --build scratch/build-p4u13-base` rc 0 (cache verified: Release, tests ON, CUDA/HIP OFF; "ninja: no
  work to do" - outputs match HEAD); `ctest --test-dir scratch/build-p4u13-base -j4` 141/143 (the known host pair
  #113/#130 only, the 4 GPU skips, #58 passing).
- `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 (build-only; cache verified nvcc 13.1.115 +
  arch 75 + SAGUARO_ENABLE_CUDA=ON; split_search.cpp.o stamped against the source; saguaro-qfn linked, never run).
- The verbatim-chain and coordinate re-verifications above; the launch-order substitute greps; the merge
  simulations at the current tips (git merge-tree --write-tree).
- `python3 tools/review_lint.py REVIEW-RESULT.md` - run on this file before committing.

GPU tests not run by the reviewer (left to the manager): none - no GPU binary was built to run or run; the CUDA
sm_75 target was only compiled. The manager-owed list is B1/G1-G4 above.