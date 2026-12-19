# REVIEW-RESULT.md - review of p4-unit-13 (P4 item 1's thirteenth step: the map's R30, the layer split's search, out of QFN main() - moves only)

VERDICT: FIX-FIRST

Scope: `git diff e4bfb933b6ebcb28fc51a88721599975aa987e8b..HEAD` in this worktree - the move `c876574dc`
(the code under review) plus the report `3ffa36ffe` and the branch's review / fix-pass artifacts - against
PLAN-p4-unit-13.md and REPORT-p4-unit-13.md. Every load-bearing claim was re-verified first-hand here, not
taken on the report's or the prior reviews' word. The reviewer ran the plan-named CPU checks one at a time
and the CUDA sm_75 build (build-only, never run); no GPU binary, no engine, no nvidia-smi; nothing outside
the worktree read, listed or written; no sub-agents; relative paths only; this review's outputs under
scratch/review3/.

The verdict is FIX-FIRST on one ground only: the plan names "the HIP syntax check" among the unit's
"behaviour identical" checks, and the coder deferred it to the manager (report §3: "cannot run here" - no
ROCm install on this host; §5 lists it as GPU work owed). The brief's binding rule - a required item
deferred by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given - leaves no
merge verdict available. The reviewer shares the constraint and did not attempt it: the tool drives ROCm's
clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94, FileNotFoundError at :96-97), its
`--rocm` default is an ROCm install path outside this worktree (tools/hip_syntax_check.py:118), and it also
requires the `third_party/llama.cpp` checkout (tools/hip_syntax_check.py:95, existence-checked at :98-99),
which is absent here. There is no code fix for this ground: the manager runs the one command named in report
§5 and, per the map's G1, the on-card split-plan identity; with those green the unit merges. Everything else
is done and independently verified; the fix pass's prose corrections carry no stale figures.

## Plan conformance

PLAN-p4-unit-13.md carries no numbered items and names no PLAN-UPDATE or RCA; the binding document it names
is ref/REPORT-p4-split-map-2.md (present in this worktree - section 7 "Unit 13", section 10 Q1 and the
R17/R30 manifest rows, read as instructed). Its requirements, each marked done (commit) or missing:

| # | Plan requirement | Status |
|---|---|---|
| 1 | Move the map's R30 - the split search, 628 lines - out of QFN main() into engines/qfn/src/exec/ ("take the split the map proposes"; "(+ model/, experts/ as the map says)") | done (`c876574dc`): `engines/qfn/src/exec/split_search.cpp` (688 lines) + `engines/qfn/include/strata/exec/split_search.hpp` (121 lines). The map's table assigns R30 to exec/ alone (map row 116; §7 line 335 "Unit 13 - exec/ (M12): R30 the split search") and marks the "must split across model/+experts/+exec" note against R17 `GpuStage` (map row 103; §7 lines 345-346) - a separate region whose wholesale move the plan's own "touch ONLY your unit's region" forbids here; the coder took the seam §10 Q1 names (the barrier is "one int field" - map line 345 - carried as `stage_dev` + `stage_count`). Verified against the map's own rows this review. Disclosed (report §7.1-7.2); the manager ratifies the seam (I1). |
| 2 | The 10 split-knob env reads move with the search | done: the region's 10 `getenv` lines over the 9 knob names moved; the ledger gains the 9 `(exec/split_search.cpp, ...)` pairs and `check_env_ban.py` rc 0 re-run by this review (3144 reads, 2289 pairs). `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair correctly stays (R35's `kAutoLendPct` still reads it - map line 389's two definitions); `SAGUARO_SPLIT_POSTCACHE_MIB` is not one of the 10 (its definition is R29's last lines; the state carries it by const ref). |
| 3 | Units 8-13 parallel on the same base: touch ONLY your unit's region and its new files | done: the 7 code files are generate.cpp (the region + the include + the 11 call sites), the two new files, the two CMakeLists source-list lines; plus the two shared artifact files (the ledger, the MOVED dict - the unit-10/12 precedent, disclosed report §7.5). R17 stayed; no other unit's region touched. |
| 4 | The unit-5/6/7 way: one verbatim move commit (header + namespace `strata::<dir>`), call sites unchanged, separate from any cleanup | done: `c876574dc` is the single move commit; `namespace strata::exec` (split_search.cpp:36); the 11 call sites are only qualified with the struct as the new first argument - positions and arguments otherwise unchanged; the commit carries the move + the bookkeeping the build and tools require, no cleanup. |
| 5 | Behaviour identical: CPU build + ctest | done, and re-run by this review: the base cache is CPU-only (SAGUARO_ENABLE_CUDA/HIP OFF), `cmake --build scratch/build-p4u13-base` current ("ninja: no work to do"), ctest 141/143 with exactly the known host-env pair (#113 `pool_tasks_test` Timeout, #130 `pool_cores_test` Failed) and the 4 GPU-gated skips (#124/#126/#127/#128). No test file in the diff, none flipped answered->refused, no assertion weakened. The CPU build does not compile the moved TUs (the GPU gate excludes them, as for units 5/6/12, disclosed report §7.8); the compile evidence is the CUDA sm_75 build (row 7). |
| 6 | The launch-order check p4-unit-1 used | done to the extent the tree allows, disclosed: no launch-trace test exists (re-verified by this review: 0 matches for launch-trace/launch-order/kernel-order as a test - the only hits are the reports' own discussion of this check and one unrelated comment). The substitute arms hold: 0 `<<<` in split_search.cpp; the moved body's whole CUDA surface is host-side queries (`cudaMemGetInfo` x4, `cudaDeviceGetAttribute` x4, `cudaGetErrorString` x2, `cudaGetLastError` x2, `cudaSuccess` x2, `cudaError` x1) and the two `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (split_search.cpp:57/:286); zero kernel-target/flag change (the two CMake diffs are the source-list lines only). |
| 7 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done, re-verified: `scratch/build-p4u13-cuda` cache carries nvcc 13.1 + arch 75 + SAGUARO_ENABLE_CUDA=ON; `--target strata` rc 0 ("ninja: no work to do" at HEAD); `split_search.cpp.o` stamped against the source; `saguaro-qfn` linked (117,539,040 bytes), never run; zero warnings from the new files (grep re-run). |
| 8 | The HIP syntax check | missing - deferred by the coder to the manager (report §3/§5). Not runnable by the reviewer either (the tool's ROCm compiler and the llama.cpp checkout are both outside/absent from this worktree). Substitute evidence verified green by this review: `check_hip_compat.py` rc 0, the CUDA sm_75 build rc 0, the stub gate rc 0 on both TUs (coder). This deferral is the verdict's only ground (brief: deferred required item -> FIX-FIRST, whatever the reason). |
| 9 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (`3ffa36ffe`): §2 the seven files + line counts (verified: +874/-646, generate.cpp +53/-638, 33,427 -> 32,842); §6 per-branch merge simulations with the predicted conflict shapes. |
| 10 | Named paths, plain commit messages, no attribution lines, no push | done: named-path adds (the move commit's 7 named files); no attribution trailers (no Co-Authored-By / Claude-Session / Assisted-by); no push recorded. |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree - no plans/ directory
exists and ref/ carries only REPORT-p4-split-map-2.md; a pure verbatim move of host-side search code
touches no SPEC rule's behaviour, no numerics, no kernel, no engine/spec surface, no spec.lock change - as
units 8/10/11/12's reviews noted).

## Findings by severity

### Blocking (the verdict's ground)

- B1. The plan-named HIP syntax check was not run and is deferred to the manager (report §3/§5). Not
  runnable by the reviewer either: the tool drives ROCm's clang at an outside-worktree path
  (tools/hip_syntax_check.py:94, FileNotFoundError at :96-97, `--rocm` default at :118) and requires the
  `third_party/llama.cpp` checkout (:95/:98-99), absent here. Manager-owed - the command is the one given in
  report §5 (explicit files: `tools/hip_syntax_check.py --rocm <rocm> engines/qfn/src/exec/split_search.cpp
  engines/qfn/src/program/generate.cpp`, since the tool's default glob is the top-level `src/*.cu` only).
  Substitute evidence verified green: check_hip_compat rc 0, the CUDA sm_75 build rc 0, the stub gate - but
  the brief's rule binds: deferred -> FIX-FIRST, whatever the reason.

### Manager-owed GPU/HIP work (listed, not run - report §5, none run by the reviewer)

- G1. The on-card split-plan identity after R30's move (map §9 / line 377: stage_room's cudaMemGetInfo read
  decides placement, so the move is G1 and the plan must come out identical on the card). The sm_75 build
  here is build-only.
- G2. The HIP syntax check (B1's command).
- G3. The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt:169 edited;
  no macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- G4. G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

### Correctness review - no bugs found

The move was verified independently, not taken on the report's word:

- Structure: generate.cpp's 628-line region (6544-7171 at int-14f) is replaced by the include (:44, after
  `strata/sched/group_policy.hpp` at :43), a 5-line pointer comment, the 33-field designated-initializer
  `SplitSearchState` construction (:6550), and the entry call
  `if (const int split_search_rc = strata::exec::run_split_search(split_search_state); split_search_rc != 0)
  return split_search_rc;` (:6585-6586); the 11 call sites are only qualified with the struct as the new
  first argument (e.g. :6595, :6622, :8465, :9482, :10499, :13054, :14881, :15338, :15387, :15602).
- Control flow: the region's two failure returns (`return 2` no-valid-split at split_search.cpp:624,
  `return 1` carve failure at :628) and the bounds loop's `return 2` (:674) come back as run_split_search's
  return, which main() carries out; the fall-through `return 0` (:676). The bounds loop stays outside the
  feature gate in both base and move - the gate `if (state.multi_gpu && state.split_auto)` opens at
  split_search.cpp:111 and closes at :669, the loop is :670-675 - verified against the code.
- Feature-OFF path unchanged: the search body is skipped on the same two variables by reference at the same
  point (the gate at split_search.cpp:111), the bounds loop is a no-op on the empty split_at, `stage_of`
  returns 0 exactly as before, and the 11 call sites keep their statements, positions and arguments.
- State semantics: the 33 designated initializers bind by reference what the `[&]` captured (the geometry,
  the load's figures, the split's resolved state incl. mtp_first, the pack's figures, the reserve's figures,
  the nine Options fields, the three callables, the stage count); `.split_at = split_at` keeps the write-back
  visible to main(); `.stage_dev = [&](size_t i) -> int { return stages[i]->dev; }` and
  `.stage_count = (int) stages.size()` match the base's reads; the carve's `carve_ok`/`carve_memo` are the
  header's defaulted members (split_search.hpp:94-95 - the region's own state, which must outlive the entry
  call).
- The moved body launches nothing: 0 `<<<` in split_search.cpp; its whole CUDA surface is host-side queries
  and the two `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (:57/:286).
- No new locks, no threads (0 mutex/lock/thread hits in split_search.cpp); all search output stays on
  stderr, verbatim, at the same call positions - no stdout interleaving change.
- No generated file touched (serve/qfn_engine.py, engines/qfn/serve/, wire/, tuning/, serve/server.py: none
  in the 10-file diff). No paths outside the repo and no secrets in the new files (grep re-run; the only
  "token" hits are "512-token prompt" comments/stderr).
- The header is device-free (only <cstddef>/<cstdint>/<functional>/<map>/<set>/<string>/<utility>/<vector>
  + the three strata::core forward declarations - read in full); the .cpp is device-coupled like the code it
  moved from, and joins the strata target inside the GPU gate (engines/qfn/CMakeLists.txt:1350) and the
  Metal executable's list (engines/qfn/metal/CMakeLists.txt:169) - both diffs are the source-list line.
- The MOVED dict entry resolves in the new home: `gen_region_map.py --check` rc 0 with "R30 carve_bytes
  def@61 range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)" - re-run by this review.

### Informational (no action required before the manager's card work)

- I1. The seam: the plan's "(+ model/, experts/ as the map says)" / "take the split the map proposes" - the
  map's table assigns R30 to exec/ alone (row 116) and its "must split" note is caveat (b)'s about the R17
  GpuStage type (row 103, a separate region), whose wholesale move the plan's own "touch ONLY your unit's
  region" forbids here. The coder's seam (report §7.1-7.2) is the reading consistent with both plan
  constraints; verified against the map's rows this review. The manager should ratify the seam; nothing is
  left undone on this branch.
- I2. The CPU suite verifies no regressions but does not exercise the moved code: the moved TUs are GPU-gated
  (excluded from the CPU build, as for units 5/6/12, disclosed report §7.8), so the compile evidence is the
  CUDA sm_75 build (split_search.cpp.o stamped) and the behavioural evidence (the on-card split-plan
  identity) is manager-owed (G1). This is inherent to moving device-coupled code, not a defect; the stub
  syntax gate (coder, rc 0 on both TUs) is the CPU-side compile substitute.
- I3. The branch carries two prior review records (REVIEW-RESULT.md at `742c6c5bc` / `3eda7e441`) and two
  fix dispositions (FIX-REPORT.md at `5eff5218b` / `d611caace`); both prior reviews reached FIX-FIRST on the
  same B1 ground. This review re-verified the load-bearing claims first-hand and reaches the same verdict.
  (At integration each unit branch carries its own REVIEW-RESULT.md at the same path - an add/add the
  manager resolves; an integration-process fact, not a unit defect.)

### Nits

- None new. (The prior reviews' N1-N3 - the region's lambda count, the run_split_search move figure, the
  header's line count and the region's coordinates - were corrected in `f96a4e8d1` and carry no stale figures
  in the current report; spot-checked against the tree: the base region carries 25 `= [` lambda definitions,
  the header is 121 lines, the region is generate.cpp 6544-7171.)

## Reviewer's checks run (CPU-only, one at a time)

- `python3 tools/check_env_ban.py` rc 0 (3144 reads, 2289 pairs); `python3 tools/gen_env_switch_table.py
  --check` rc 0; `python3 tools/gen_region_map.py --check` rc 0 (R30 resolved in its new home);
  `python3 tools/check_hip_compat.py` rc 0. The tree stayed clean afterwards (no lint wrote anything).
- `cmake --build scratch/build-p4u13-base` current ("ninja: no work to do"; cache verified CPU-only:
  Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF); `ctest --test-dir scratch/build-p4u13-base -j4` 141/143
  (the known host pair #113/#130 only - #130 fails in 0.08s on host core detection, #113 Timeout at 180s -
  the 4 GPU skips, #58 passing).
- `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 (build-only; cache verified nvcc 13.1 +
  arch 75 + SAGUARO_ENABLE_CUDA=ON; "ninja: no work to do" at HEAD; split_search.cpp.o stamped against the
  source; saguaro-qfn linked, never run; zero warnings from the new files).
- The structure / control-flow / feature-OFF / state / launch-order verifications above; the map-row
  verification; the generated-file and secrets greps.
- `python3 tools/review_lint.py REVIEW-RESULT.md` - run on this file before committing.

GPU tests not run by the reviewer (left to the manager): the CUDA sm_75 target was only compiled, never run;
no GPU binary, no engine, no nvidia-smi. The manager-owed list is B1/G1-G4 above.