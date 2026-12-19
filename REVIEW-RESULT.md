# REVIEW-RESULT.md - review of p4-unit-13 (P4 item 1's thirteenth step: the map's R30, the layer split's search, out of QFN main() - moves only)

VERDICT: FIX-FIRST

Scope: `git diff e4bfb933b6ebcb28fc51a88721599975aa987e8b..HEAD` in this worktree - the move `c876574dc`
(the code under review) plus the report `3ffa36ffe`/`f96a4e8d1` and the branch's review / fix-pass artifacts
(`742c6c5bc`, `5eff5218b`, `3eda7e441`, `d611caace`, `5cdb514a3`, `8b40c66b4`) - against PLAN-p4-unit-13.md
and REPORT-p4-unit-13.md. This is the fourth review pass on the branch; every load-bearing claim was
re-verified first-hand here, not taken on the report's, the fix reports' or the prior reviews' word. The
reviewer ran the plan-named CPU checks one at a time and the CUDA sm_75 build (build-only, never run); no
GPU binary, no engine, no nvidia-smi; nothing outside the worktree read, listed or written (`/opt/rocm` was
never touched); no sub-agents; relative paths only; this review's outputs under scratch/review4/.

The verdict is FIX-FIRST on one ground only, the same ground the three prior reviews reached: the plan names
"the HIP syntax check" among the unit's checks, and the coder deferred it to the manager (report §3 "cannot
run here", §5; FIX-REPORT B1, dispositioned twice). The brief's binding rule - a required item missing or
"deferred" by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given - leaves no
merge verdict available. The reviewer shares the constraint and did not attempt it: the tool drives ROCm's
clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94, FileNotFoundError at :96-97), its `--rocm`
default is an install path outside this worktree (tools/hip_syntax_check.py:118; `SAGUARO_HIP_SYNTAX_ROCM`
and `ROCM_PATH` both verified unset), its default glob is the top-level `src/*.cu` only (:66-70, so engines/qfn
needs the explicit files), and it also requires the `third_party/llama.cpp` checkout (:95, existence-checked
at :98-99) - verified absent here (third_party/ carries only beellama.cpp, exllamav3, ggml, wheels). No ROCm
tree exists inside the worktree either (no clang++, no llvm/ directory - searched). There is no code fix for
this ground on this branch: the manager runs the one command named in report §5 and, per the map's G1, the
on-card split-plan identity; with those green the unit merges. Everything else is done and independently
verified; the fix passes' prose corrections carry no stale figures.

## Plan conformance

PLAN-p4-unit-13.md carries no numbered items and names no PLAN-UPDATE or RCA; the binding document it names
is ref/REPORT-p4-split-map-2.md (present in this worktree - section 7 "Unit 13", section 9, section 10 Q1/Q2
and the R30 manifest row, all read first-hand this review). Its requirements, each marked done (commit) or
missing:

| # | Plan requirement | Status |
|---|---|---|
| 1 | Move the map's R30 - the split search, 628 lines - out of QFN main() into engines/qfn/src/exec/ ("take the split the map proposes"; "(+ model/, experts/ as the map says)"; the 10 split-knob env reads move with the search) | done (`c876574dc`): `engines/qfn/src/exec/split_search.cpp` (688 lines) + `engines/qfn/include/strata/exec/split_search.hpp` (121 lines, device-free). The map's table assigns R30 to exec/ alone (map row 116; §7 line 335 "Unit 13 - exec/ (M12): R30 the split search") and caveat (b)'s "must split across model/+experts/+exec" note is against the R17 `GpuStage` type (map lines 343-346, a separate region), whose wholesale move the plan's own "touch ONLY your unit's region" forbids here; the coder took the seam §10 Q1 names (the barrier is "one int field" - map line 345 - carried as `stage_dev` + `stage_count`, split_search.cpp:122/:113, generate.cpp:6581-6583). Verified against the map's rows and the tree this review. Disclosed (report §7.1-7.2); the manager ratifies the seam (I1). The 10 getenv lines over the 9 knob names moved (split_search.cpp:90/:131/:155/:156/:165/:191/:197/:214/:355/:645); the ledger gained the 9 `(exec/split_search.cpp, ...)` pairs (config/env_reads_allow.txt:297-305) and `check_env_ban.py` rc 0 re-run by this review (3144 reads, 2289 pairs); `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair correctly stays (:788 - R35's `kAutoLendPct` still reads it, the map's Q2's two definitions); `SAGUARO_SPLIT_POSTCACHE_MIB` is not one of the 10 (its definition is R29's last lines, generate.cpp:6541-6544; the state carries it by const ref). |
| 2 | Units 8-13 parallel on the same base: touch ONLY your unit's region and its new files | done: the move commit's 7 files are generate.cpp (the region + the include + the 11 call sites), the two new files, the two CMakeLists source-list lines (engines/qfn/CMakeLists.txt:1350, engines/qfn/metal/CMakeLists.txt:169); plus the two shared artifact files (the ledger, tools/gen_region_map.py's MOVED dict - the unit-10/12 precedent, disclosed report §7.5). R17 stayed in generate.cpp; no other unit's region touched (their sides intact in every merge simulation, below). |
| 3 | The unit-5/6/7 way: one verbatim move commit (header + namespace `strata::<dir>`), call sites unchanged, separate from any cleanup | done: `c876574dc` is the single move commit (7 files, +874/-646); `namespace strata::exec` (split_search.cpp:36); the 11 call sites are only qualified with the struct as the new first argument - statements, positions and arguments unchanged (generate.cpp:6595/:6622/:8465/:8785/:9482/:10499/:13054/:14881/:15338/:15387/:15602); the commit carries the move + the bookkeeping the build and tools require, no cleanup. |
| 4 | Behaviour identical: CPU build + ctest | done, and re-run by this review at this tip: the base cache is CPU-only (Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF), `cmake --build scratch/build-p4u13-base` rc 0 current, `ctest --test-dir scratch/build-p4u13-base -j4` 141/143 - exactly the known host-env pair (#113 `pool_tasks_test` Timeout at 180.18s, #130 `pool_cores_test` Failed in 0.03s on "the workers sit on the topology's cores, in its order" - re-verified in LastTest.log) and the 4 GPU-gated skips (#124/#126/#127/#128), #58 `platform_numa_test` passing. No test file in the diff, none flipped answered->refused, no assertion weakened. The CPU build does not compile the moved TUs (the GPU gate excludes them, as for units 5/6/12, disclosed report §7.8); the compile evidence is the CUDA sm_75 build (row 6). |
| 5 | The launch-order check p4-unit-1 used | done to the extent the tree allows, disclosed: no launch-trace test exists (re-verified by this review: 0 matches for launch-trace/launch-order/kernel-order over tests/ engines/qfn/tests/ serve/ tools/). The substitute arms hold: 0 `<<<` in split_search.cpp; the moved body's whole CUDA surface is host-side queries (`cudaMemGetInfo` x4, `cudaDeviceGetAttribute` x4, `cudaGetErrorString` x2, `cudaGetLastError` x2) and the two `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (split_search.cpp:57/:286); the call sites keep their statements and positions; zero kernel-target/flag change (the two CMake diffs are the source-list lines only). |
| 6 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done, re-run by this review (build-only): `scratch/build-p4u13-cuda` cache carries nvcc 13.1 + arch 75 + SAGUARO_ENABLE_CUDA=ON; `cmake --build ... --target strata` rc 0 at HEAD (the CMake re-run step is a no-op regeneration, then "ninja: no work to do"; zero warnings in the log); `split_search.cpp.o` stamped against the source (22:23 vs 20:58); `saguaro-qfn` linked (117,539,040 bytes), never run. The one `generate.cpp:19654 -Waddress` in the coder's log is pre-existing - base 20239 (`if (why == "no VRAM for its YaRN RoPE rows")`) shifted by the move's net -585 lines, outside all 13 hunks; zero warnings from the new files (the log's only split_search hit is the compile step). |
| 7 | The HIP syntax check | missing - deferred by the coder to the manager (report §3/§5; FIX-REPORT B1). Not runnable by the reviewer either: the tool's ROCm compiler path is outside this worktree (tools/hip_syntax_check.py:94/:96-97/:118), the env overrides are unset, the `third_party/llama.cpp` checkout is absent (:95/:98-99), and no ROCm tree is in-tree (verified by search). Substitute evidence verified green by this review: `check_hip_compat.py` rc 0 (+ test_hip_compat OK), the CUDA sm_75 build rc 0, the stub gate rc 0 on both TUs (coder). This deferral is the verdict's only ground (brief: deferred required item -> FIX-FIRST, whatever the reason). |
| 8 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (`3ffa36ffe`, prose fixes `f96a4e8d1`): §1 coordinates (re-verified: the region is generate.cpp 6544-7171, 628 lines, byte-identical between the map's base `618d88c56b` 5951-6578 and int-14f and the coder's extract - all three diffs clean this review); §2 the seven files + line counts (verified: +874/-646, generate.cpp +53/-638, 33,427 -> 32,842, the header 121 lines); §6 per-branch merge simulations (re-run at every active branch's CURRENT tip this review - the shapes hold, see I3/I4). |
| 9 | Named paths, plain commit messages, no attribution lines, no push | done: named-path adds (the move commit's 7 named files; the docs commits each one file); no attribution trailers (no Co-Authored-By / Claude-Session / Assisted-by over the whole range - grep re-run; author/committer Ken Sanislo); no push - the branch has no upstream configured (verified). |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree - no plans/ directory
exists and ref/ carries only REPORT-p4-split-map-2.md; a pure verbatim move of host-side search code
touches no SPEC rule's behaviour, no numerics, no kernel, no engine/spec surface, no spec.lock change - as
units 8/10/11/12's reviews noted).

## Findings by severity

### Blocking (the verdict's ground)

- B1. The plan-named HIP syntax check was not run and is deferred to the manager (report §3/§5; FIX-REPORT
  B1, second disposition). Not runnable by the reviewer either: the tool drives ROCm's clang at an
  outside-worktree path (tools/hip_syntax_check.py:94, FileNotFoundError at :96-97, `--rocm` default at :118,
  `SAGUARO_HIP_SYNTAX_ROCM`/`ROCM_PATH` unset), its default glob is the top-level `src/*.cu` only (:66-70),
  and it requires the `third_party/llama.cpp` checkout (:95/:98-99) - absent here. Manager-owed - the command
  is the one given in report §5 (explicit files: `python3 tools/hip_syntax_check.py --rocm <rocm>
  engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp`). Substitute evidence verified
  green: check_hip_compat rc 0, the CUDA sm_75 build rc 0, the stub gate - but the brief's rule binds:
  deferred -> FIX-FIRST, whatever the reason. There is no code fix for this ground on this branch.

### Manager-owed GPU/HIP work (listed, not run - report §5, none run by the reviewer)

- G1. The on-card split-plan identity after R30's move (map §9, line 377: stage_room's cudaMemGetInfo read
  decides placement, so the move is G1 and the plan must come out identical on the card). The sm_75 build
  here is build-only.
- G2. The HIP syntax check (B1's command).
- G3. The Metal/macOS and Windows builds with the new sources (engines/qfn/metal/CMakeLists.txt:169 edited;
  no macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- G4. G0 on the CUDA/HIP arms (the engine build/link itself, CB1).

### Correctness review - no bugs found

The move was verified independently, not taken on the report's or the prior reviews' word:

- Verbatim proven by a normalized diff this review (scratch/review4/norm4.diff.txt): the base region extract
  (generate.cpp 6544-7171 at int-14f, byte-identical to the map's base 5951-6578 at 618d88c56b and to the
  coder's extract - all three diffs clean) against split_search.cpp with the `state.` prefix stripped leaves
  13 hunks / 81 changed lines, every one a disclosed rewrite class: the includes + `namespace strata::exec` +
  the five signatures replacing the lambda definitions; the nine `o.X` Options reads becoming the state's
  individual fields (pack, max_context, native_dense_gguf, native_ple_key, vram_reserve_mib,
  vram_reserve_later_mib, kv_resident, prefill_auto, prefill_chunk - the unit-3 GroupPolicy precedent); the
  GpuStage barrier seam (`stages.size()` -> `stage_count`, `stages[i-1]->dev` -> `stage_dev(i-1)` at
  split_search.cpp:122/:137/:176/:251/:448); the qualified internal calls (`carve_bytes(state, ...)`,
  `stage_room(state, ...)`); the entry's fall-through `return 0` (:676); stage_of's placement as the fifth
  function; and `place_with_reserve` as stage_room's own static (:89-92). Everything else - statements,
  order, arguments, the ten getenv lines, all stderr output - is the moved text. The four disclosed manual
  fixes (state.profile[r].first, qsa_shapes(state.g), bytes_needed_no_ring(state.g, ss, c)) are capture-read
  rewrites inside those classes.
- Lambda accounting exact: the base region carries 25 `= [` definitions; split_search.cpp carries 21 (17
  nested auto-named + place_with_reserve/link_abs/split_uniform/kAutoLendPct) + the four accessor functions =
  25; PartStat is run_split_search's local struct (split_search.cpp:322, base region :269).
- Structure: generate.cpp's 628-line region is replaced by the include (:44, after `strata/sched/group_policy.hpp`
  at :43), a 5-line pointer comment (:6545-6549), the 33-field designated-initializer `SplitSearchState`
  construction (:6550-6584), and the entry call `if (const int split_search_rc =
  strata::exec::run_split_search(split_search_state); split_search_rc != 0) return split_search_rc;`
  (:6585-6586); 13 `strata::exec::` references total (the construction + the entry + the 11 qualified call
  sites); generate.cpp's diff is 13 hunks (+53/-638).
- Control flow: the region's two failure returns (`return 2` no-valid-split, `return 1` carve failure) and the
  bounds loop's `return 2` (split_search.cpp:670-675) come back as run_split_search's return, which main()
  carries out as its own; the fall-through is `return 0` (:676). The bounds loop stays outside the feature
  gate in both base and move - the gate `if (state.multi_gpu && state.split_auto)` opens at :111 and closes
  at :669.
- Feature-OFF path unchanged: the search body is skipped on the same two variables (references to the same
  main() locals) at the same point; the bounds loop is a no-op on the empty split_at; `stage_of` returns 0
  exactly as before (split_search.cpp:683-687); the 11 call sites keep their statements, positions and
  arguments; the post-search `carve_bytes` site (:6622, old 7207) is identical modulo qualification and the
  memo lives in the state, which outlives the entry call in main - same value the base's region lambda read.
- State semantics: the 33 designated initializers bind by reference what the `[&]` captured (the geometry,
  the load's figures, the split's resolved state incl. mtp_first, the pack's figures, the reserve's figures,
  the nine Options fields, the three callables, the stage count); `.split_at = split_at` keeps the write-back
  visible to main(); `.stage_dev = [&](size_t i) -> int { return stages[i]->dev; }` (generate.cpp:6581) reads
  the same field at the same points; `add_foreign` (generate.cpp:5427's lambda) and `probe_pcie_h2d_gbps`
  (generate.cpp:2802's free function) are never reassigned after construction, so the std::function copies
  call the same code the captures called; the header is device-free (only the eight standard headers + the
  three strata::core forward declarations - read in full).
- `place_with_reserve`'s static moved into stage_room (split_search.cpp:89-92): read on the first stage_room
  call (inside the search) instead of at the region's declaration - the timing shift is unobservable (nothing
  writes SAGUARO_SPLIT_OWN_PLACE in between; the unit-5/6 argument, disclosed report §7.6).
- The moved body launches nothing: 0 `<<<` in split_search.cpp; its whole CUDA surface is host-side queries;
  the two `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (:57/:286).
- No new locks, no threads (0 mutex/lock/thread/atomic hits in split_search.cpp); all search output stays on
  stderr, verbatim, at the same call positions - no stdout interleaving change (stdout carries only protocol
  lines, p1-stdout-swap).
- No generated file touched (serve/qfn_engine.py, serve/server.py, engines/qfn/serve/, wire/, tuning/: none
  in the 10-file diff). No paths outside the repo and no secrets in the diff (grep re-run; the only "token"
  hits are "512-token prompt" comments/stderr).
- The MOVED dict entry resolves in the new home: `gen_region_map.py --check` rc 0 with "R30 carve_bytes
  def@61 range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)"; `tools/test_gen_region_map.py` 26 tests
  OK; `gen_env_switch_table.py --check` rc 0.

### Informational (no action required before the manager's card work)

- I1. The seam: the plan's "(+ model/, experts/ as the map says)" / "take the split the map proposes" - the
  map's table assigns R30 to exec/ alone (row 116) and caveat (b)'s "must split" note is about the R17
  GpuStage type (lines 343-346, a separate region), whose wholesale move the plan's own "touch ONLY your
  unit's region" forbids here, and whose wait-road contradicts the plan's "do it". The coder's seam (report
  §7.1-7.2) is the reading consistent with both plan constraints; verified against the map's rows this
  review. The manager should ratify the seam; nothing is left undone on this branch.
- I2. The CPU suite verifies no regressions but does not exercise the moved code: the moved TUs are GPU-gated
  (excluded from the CPU build, as for units 5/6/12, disclosed report §7.8), so the compile evidence is the
  CUDA sm_75 build (split_search.cpp.o stamped) and the behavioural evidence (the on-card split-plan
  identity) is manager-owed (G1). Inherent to moving device-coupled code, not a defect; the stub syntax gate
  (coder, rc 0 on both TUs) is the CPU-side compile substitute.
- I3. The branch now carries three prior review records (REVIEW-RESULT.md at `742c6c5bc` / `3eda7e441` /
  `5cdb514a3`) and three fix dispositions (FIX-REPORT.md at `5eff5218b` / `d611caace` / `8b40c66b4`); all
  three prior reviews reached FIX-FIRST on the same B1 ground. This review re-verified the load-bearing
  claims first-hand and reaches the same verdict. At integration each unit branch carries its own
  REVIEW-RESULT.md at the same path - an add/add the manager resolves (an integration-process fact, not a
  unit defect); this review's file replaces the third review's in the working tree per the brief.
- I4. Merge simulations re-run at every active branch's CURRENT tip this review (the tips moved since the
  report's survey: unit-8 `9f3ca0bd4` unchanged, unit-10 `529851491` unchanged, unit-11 `0fe613283` ->
  `cffc57256`, unit-12 `34ef953f2` -> `0056e718e`, and unit-9 - which the report found without a branch -
  now exists at `a98d8f161`, stacked on unit-8's tip; all five share base e4bfb933b with HEAD). The report's
  predicted shapes hold: unit-8/unit-9/unit-11/unit-12 conflict only at generate.cpp's include slot (:44,
  keep-both union - verified in the merged trees), unit-10 is clean apart from the REVIEW-RESULT.md add/add,
  unit-12 additionally conflicts at config/env_reads_allow.txt's SPLIT_* block (:866-872 - the adjacent-drop
  overlap, resolved keep-all: unit-12's SAGUARO_SPLIT_CHUNK16K drop plus this branch's COVER_B/LINK_ABS/
  MISS_MS drop, both sides' exec//mem/ pairs kept); gen_region_map.py and both CMakeLists auto-merge
  everywhere. The include slot remains the series' convergence point (units 8/9/11/12/13 all insert there;
  unit-10 at :237).

### Nits

- None new. (The first review's N1-N3 - the region's lambda count 25, the run_split_search move figure, the
  header's 121 lines and the region's 6544-7171 coordinates - were corrected in `f96a4e8d1`; this review
  re-verified each against the tree: 25 `= [` in the base region, 21 + 4 accessors in the new file, `grep -c ''`
  121 for the header, the region's anchors at generate.cpp 6543 `}();` / 6544 / 7171 `};` / 7172.)

## Reviewer's checks run (CPU-only, one at a time)

- `python3 tools/check_env_ban.py` rc 0 (3144 reads, 2289 pairs); `python3 tools/gen_env_switch_table.py
  --check` rc 0; `python3 tools/gen_region_map.py --check` rc 0 (R30 resolved in its new home);
  `python3 tools/test_gen_region_map.py` 26 OK; `python3 tools/check_hip_compat.py` rc 0;
  `python3 tools/test_hip_compat.py` OK. The tree stayed clean afterwards (no lint wrote anything).
- `cmake --build scratch/build-p4u13-base` rc 0 current ("ninja: no work to do"; cache verified CPU-only:
  Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF); `ctest --test-dir scratch/build-p4u13-base -j4` 141/143
  (the known host pair #113/#130 only - #130's topology assertion re-verified in LastTest.log, #113 Timeout
  at 180.18s - the 4 GPU skips, #58 passing).
- `cmake --build scratch/build-p4u13-cuda --target strata` rc 0 (build-only; cache verified nvcc 13.1 +
  arch 75 + SAGUARO_ENABLE_CUDA=ON; the CMake re-run step is a no-op regeneration, then "ninja: no work to
  do"; split_search.cpp.o stamped against the source; saguaro-qfn 117,539,040 bytes linked, never run; zero
  warnings from the new files).
- The verbatim-chain verification above (scratch/review4/norm4.diff.txt), the structure / control-flow /
  feature-OFF / state / launch-order verifications; the map-row verification; the merge simulations at every
  active branch's current tip; the generated-file and secrets greps; the no-upstream (no-push) check.
- `python3 tools/review_lint.py REVIEW-RESULT.md` - run on this file before committing.

GPU tests not run by the reviewer (left to the manager): the CUDA sm_75 target was only compiled, never run;
no GPU binary, no engine, no nvidia-smi. The manager-owed list is B1/G1-G4 above.

Constraints observed this run: read-only review - no code edited, REVIEW-RESULT.md the only file written
(named-path add); no path outside the worktree read, listed or written (`/opt/rocm` never touched); relative
paths only; no cd, no cd .., no git stash, no pkill -f/pgrep -f; scratch/review4/ for this review's outputs;
the plan-named checks and the house lints one at a time; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines.