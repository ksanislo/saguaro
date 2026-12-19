VERDICT: FIX-FIRST

# REVIEW-RESULT.md - the eleventh review of p4-unit-13 at HEAD (1009c2032)

R30's move (the 628-line layer split's search out of generate.cpp's main() into
engines/qfn/src/exec/split_search.{hpp,cpp} as strata::exec, move commit c876574dc) re-verified
first-hand this pass - not taken on the report's, the ten fix reports' or the ten prior reviews'
word. Every figure below is from this pass's own runs and extracts; outputs under scratch/review8/.
No code touched since the move commit (git diff c876574dc..HEAD over engines/ config/ tools/
serve/ wire/ tuning/ empty, re-verified this pass).

## Findings by severity

### FIX-FIRST ground (B1 - the eleventh round on it)

- **The plan-named HIP syntax check is deferred to the manager.** PLAN-p4-unit-13.md:7 names "the
  HIP syntax check" among the behaviour-identity checks; the coder deferred it (REPORT §3's row
  "cannot run here", §5's second bullet; FIX-REPORTs 1-10's B1, all ten agreeing). Verified
  unrunnable in this worktree first-hand again this pass:
  - the tool drives ROCm's clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94, read
    this pass, FileNotFoundError raised at :96-97);
  - `--rocm` defaults to `/opt/rocm` at :118 and `SAGUARO_HIP_SYNTAX_ROCM`/`ROCM_PATH` are both
    unset (printenv this pass, both rc 1);
  - the default glob is `src/*.cu` only (:66-70), so engines/qfn needs the explicit files;
  - the second prerequisite `--ggml` (third_party/llama.cpp, :95/:98-99) is absent - third_party/
    carries only beellama.cpp, exllamav3, ggml, wheels (listed this pass);
  - an in-worktree demo (TMPDIR=scratch/review8/hipdemo, `--rocm scratch/review8/rocm-absent`, the
    two named files) fails at the tool's own first gate, hip_syntax_check.py:97, rc 1, log
    scratch/review8/hip_demo.log - `/opt/rocm` never touched, the tool's tempdir (:100) never
    reached.
- The brief's binding rule: a required item missing or "deferred" by the coder is FIX-FIRST, never
  MERGE / MERGE-WITH-NITS, whatever the reason given. There is no code fix for this ground on this
  branch (the ten fix dispositions agree); the manager runs the report §5's command
  (`tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
  engines/qfn/src/program/generate.cpp`) and the map's G1 on-card split-plan identity (below).

### GPU work owed to the manager (listed, none run here)

- **G1 - the on-card split-plan identity after R30's move**: the map's G1 for this unit
  (ref/REPORT-p4-split-map-2.md:377-378 - "stage_room's cudaMemGetInfo read decides placement, so
  the move is G1, and the plan must come out identical on the card"). The CUDA sm_75 build here is
  build-only (the binary never run, no GPU, no engine, no nvidia-smi).
- **G2 - the HIP syntax check** (B1 above, with its exact command).
- **G3 - the Metal/macOS and Windows builds** with the new sources (engines/qfn/metal/CMakeLists.txt
  edited; no macOS/clang-cl here) and the `SAGUARO_QFN=ON` parent build.
- **G4 - G0 on the CUDA/HIP arms** - the engine build/link itself (CB1).

### Correctness / behaviour checks - all clean, no bugs found

- **The verbatim chain, proven this pass.** The base region (generate.cpp 6544-7171, 628 lines, at
  e4bfb933b6) is byte-identical to the map's 5951-6578 at 618d88c56b (both my own git extracts,
  cmp clean; scratch/review8/base_u13_*.txt). The raw diff base region -> split_search.cpp
  (scratch/review8/raw.diff, 24 hunks) leaves every hunk a disclosed rewrite class: the file wrapper
  (header comment, includes, `namespace strata::exec`), the five function signatures and closings
  (gdn_snapshot_bytes, carve_bytes, stage_room, run_split_search, stage_of), the `o.`-Options reads
  via the state, `stages[i-1]->dev` -> `state.stage_dev(i-1)`, `stages.size()` ->
  `state.stage_count`, the internal `carve_bytes(state, ...)` call, `probe_pcie_h2d_gbps` ->
  `state.probe_pcie_h2d_gbps`, the fall-through `return 0`, and `place_with_reserve` moved verbatim
  into `stage_room` as its own static. The 4 disclosed manual fixes verified at their lines:
  `state.profile[r].first` at :235/:476, `qsa_shapes(state.g)` at :291,
  `bytes_needed_no_ring(state.g, ss, c)` at :320 of the new file.
- **The 25-lambda accounting exact**: 25 `= [` definitions and 10 getenv lines in my own base
  extract (grep -c this pass), matching the report §1/§7.3; the four accessors the engine calls from
  outside became the header's functions, the other 20 moved into `run_split_search`.
- **The structure**: the include at generate.cpp:44 after group_policy.hpp at :43; the 33-field
  designated-initializer `SplitSearchState` construction at :6550-6583, every field bound to the
  same main() local (the nine Options fields individually - the unit-3 GroupPolicy precedent, verified
  at group_policy.hpp:15; geometry/profile/reserve by reference; the `stage_dev` lambda;
  `add_foreign`, `probe_pcie_h2d_gbps`; `stage_count` by value); the entry call at :6585-6586
  carrying the region's two failure returns as main's own; the 11 qualified call sites re-verified
  line-by-line against the base at the exact -585 shift (7180/7207 -> 6595/6622, 9050/9370 ->
  8465/8785, 10067 -> 9482, 11084 -> 10499, 13639 -> 13054, 15466/15923/15972/16187 ->
  14881/15338/15387/15602) - qualification and the struct as new first argument only; 13
  `strata::exec::` references in generate.cpp; +53/-638; 33,427 -> 32,842 lines (wc -l this pass).
- **The control flow**: the two failure returns at split_search.cpp:624 (return 2, no valid split) /
  :628 (return 1, carve failure) inside the `state.multi_gpu && state.split_auto` gate at :111; the
  bounds loop at :670-675 outside the gate with its `return 2` at :674 - the base's own position
  (4-space indent, after the gate's close); the fall-through `return 0` at :676. main() carries the
  rc out at the same point the base's `return 2`/`return 1` exited it.
- **The feature-OFF path unchanged**: the gate false -> the bounds loop a no-op on the empty
  `split_at` -> return 0; `stage_of` returns 0 on the empty `split_at`; `carve_bytes` returns 0 on
  `!state.late_weights` (:62); the post-search carve site generate.cpp:6622 identical modulo
  qualification and reading the state's memo, which outlives the entry call (the state lives to the
  end of main); `stage_room`'s `search = false` default kept at split_search.hpp:116 with the
  4-argument site at generate.cpp:9482 passing it explicitly, as the base's 3-argument call did.
- **The state's reference semantics**: `split_at`/`err`/`wt` mutable references (the search's
  write-back and the carve's error reporting land on main's own objects, as the [&] capture did);
  `stage_count` by value read at the same point the base read `stages.size()`; `add_foreign`
  (generate.cpp:5427 - calls only at :5442/:6265, never reassigned, verified this pass) and
  `probe_pcie_h2d_gbps` (:2802's free function) safe as std::function copies; the header device-free
  (forward declarations only, split_search.hpp:37).
- **`place_with_reserve`'s timing shift unobservable**: the static moved from main()'s region level
  into `stage_room` as the function's own; no writer of `SAGUARO_SPLIT_OWN_PLACE` anywhere (this
  pass's tree-wide grep: the only other hits are the name lists in serve/env_switches.py:1826 and
  tools/test_repeatable_switches.py:699 - readers of the name, not writers of the env).
- **No locks, no threads, no stdout surface**: zero mutex/lock_guard/thread/atomic in
  split_search.cpp (the one 'lock' hit is `cudaDevAttrClockRate` at :126); all 17 output sites
  fprintf-to-stderr, zero stdout/cout hits; no nested-acquire question arises.
- **The launch-order substitute arms** (the plan's launch-order check p4-unit-1 used: no
  launch-trace test exists in this tree - `grep -rl 'launch.trace\|launch.order\|kernel.order'` over
  tests/ engines/qfn/tests/ serve/ tools/ this pass: 0 matches): 0 `<<<` in split_search.cpp; the
  moved body's whole CUDA surface is host-side queries (`cudaMemGetInfo`, `cudaDeviceGetAttribute`,
  `cudaGetErrorString`, `cudaGetLastError` - queries cannot reorder a launch, and they are the same
  reads at the same points per the verbatim chain); the two `cudaMalloc`/`cudaMemcpy` hits are
  comments verbatim from the base; zero kernel-target/flag change (the CMake diff is the two
  source-list lines, the `evict_*.cpp` shape).
- **The ledger and MOVED**: the 9 `(engines/qfn/src/exec/split_search.cpp, ...)` pairs match the
  file's 9 distinct getenv names one for one (verified this pass); the 8 stale generate.cpp pairs
  out; `(generate.cpp, SAGUARO_PREFILL_LEND_PCT)` stays at config/env_reads_allow.txt:788 - the
  three getenv readers verified first-hand (generate.cpp:9685's probe `kPct`, :10758's R35
  `kAutoLendPct`, split_search.cpp:214's); `SAGUARO_SPLIT_POSTCACHE_MIB` stays in main() (R29, read
  outside the region, carried by const ref); MOVED's `"R30"` at tools/gen_region_map.py:260 in
  numeric position; `--check` rc 0 with `R30 carve_bytes def@61 range 61-82 (moved:
  engines/qfn/src/exec/split_search.cpp)` and R17 `GpuStage` intact at generate.cpp:1899-1922.
- **The map's assignment, verified against the map this pass**: the table row assigns R30 to exec/
  alone (ref/REPORT-p4-split-map-2.md:116); the "must split" note is caveat (b)'s about the R17
  `GpuStage` type (:343-346 - "the GpuStage type (R17@1832-1855) is unmoved, and the first map's
  4.2 says it 'must split'"); Q1 (:385-389) names the two roads and :388 says "if the split is
  preferred, unit 13 waits" - moving R17 would touch another unit's region (the plan's "touch ONLY
  your unit's region"), waiting contradicts the plan's "do it", so the seam (the `stage_dev`
  callable + `stage_count`, the "one int field" caveat (b) names) is the only road consistent with
  both, and the report discloses it (§7.1) for the manager to ratify (I1 below).
- **The pre-existing warning**: generate.cpp's one `-Waddress` (19654) is base 20239 at the exact
  -585 shift, outside all 13 hunks; zero warnings from the new files (split_search.cpp.o recompiled
  first-hand this pass - `ninja` of the one object, grep -ci warning over the log: 0 - then relinked,
  the binary never run).
- **No generated file, no test touched**: serve/qfn_engine.py, serve/server.py, engines/qfn/serve/,
  wire/, tuning/ zero diff (the 7-file code diff is the whole of it); no test file in the diff, no
  test changed answered->refused, no assertion weakened (the 143-test suite is the verification, as
  units 5/6/12's moves were).
- **No secrets, no out-of-repo paths in the code diff** (the grep hits are the word "token" in
  comments about prompt tokens); **no attribution trailers** - zero lines starting
  Co-Authored-By:/Claude-Session:/Assisted-by: in the range (the 18 in-message hits are the
  hygiene statements themselves); **no push** - the branch has no upstream (verified this pass).

### The plan-named checks re-run this pass, one at a time (CPU-only + the plan's CUDA build)

| check | result |
|---|---|
| stub syntax gate, both TUs (`g++ -std=c++20 -fsyntax-only`, the report §3's include set over scratch/p4/stub) | rc 0, zero output, both split_search.cpp and generate.cpp |
| CPU build (`scratch/build-p4u13-base`, cache verified CPU-only: Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF) | rc 0, current ("ninja: no work to do") |
| ctest (`-j4`) | 141/143 - the known host-env pair #113 pool_tasks_test (Timeout 180.17s) + #130 pool_cores_test (Failed on the topology assertion "the workers sit on the topology's cores, in its order", re-verified in LastTest.log) one for one with the documented baseline; the 4 GPU-gated skips #124/#126/#127/#128; #58 platform_numa_test Passed this run |
| CUDA sm_75 build (`scratch/build-p4u13-cuda --target strata`, cache verified nvcc 13.1 + arch 75 + SAGUARO_ENABLE_CUDA=ON, tests OFF) | rc 0, build-only; split_search.cpp.o (73,184 bytes) recompiled first-hand this pass with zero warnings, then relinked; saguaro-qfn 117,539,040 bytes, never run |
| check_env_ban | rc 0 (3144 reads, 2289 pairs) |
| gen_env_switch_table --check | rc 0 |
| gen_region_map --check + test_gen_region_map | rc 0 (R30 resolved in its new home, R17 intact) + 26 tests OK |
| check_hip_compat + test_hip_compat | rc 0 ("every CUDA name and header the HIP build compiles has a mapping") + OK |
| HIP syntax check | cannot run here - B1 above, verified unrunnable first-hand (the in-worktree demo, log scratch/review8/hip_demo.log) |

### Merge simulations at every active branch's CURRENT tip (all share base e4bfb933b6, re-verified)

`git merge-tree --write-tree` of HEAD (1009c2032) against each: unit-8 @ 9f3ca0bd4 - generate.cpp
exactly 1 conflict region, the include slot keep-both (my `strata/exec/split_search.hpp` vs their
`strata/platform/host_telemetry.hpp`, read from the merged blob this pass); unit-9 @ 67d6ad059 -
the same include slot (the branch now exists, stacked on unit-8 - its tip moved since the report's
survey, I4); unit-10 @ 529851491 - generate.cpp CLEAN (their include at a different slot), the
report's prediction holds; unit-11 @ cffc57256 - the same include slot; unit-12 @ 0056e718e -
generate.cpp 1 (the include slot) + env_reads_allow.txt exactly 1 region, the SPLIT_* adjacent-drop
overlap (my COVER_B/LINK_ABS/MISS_MS drops vs their CHUNK16K drop, read from the merged blob this
pass - keep-all: both drops apply, the untouched pairs intact). All five plus the REVIEW-RESULT.md
add/add (each branch carries its review record on the same file - the known integration fact, I3).
The report §6's predicted shapes hold at every tip.

## Plan conformance

| # | PLAN-p4-unit-13.md item | status |
|---|---|---|
| 1 | Move the map's R30 (the split search, 628 lines) out of generate.cpp's main() into engines/qfn/src/exec/ (+ model/, experts/ as the map says) | done (c876574dc) - the map's table assigns R30 to exec/ alone (:116); the "must split" note is caveat (b)'s about R17's GpuStage type (:343-346), verified against the map this pass; the seam for the unmoved barrier disclosed in report §7.1, manager to ratify (I1) |
| 2 | The unit-5/6/7 way: one verbatim move commit (header + namespace strata::exec), call sites unchanged, separate from any cleanup | done (c876574dc) - the header + `namespace strata::exec`; the 11 call sites verified qualification-only at the exact -585 shift; no cleanup in the commit (the pre-existing -Waddress left as found) |
| 3 | Behaviour identical: CPU build + ctest | done, re-run this pass (build rc 0; ctest 141/143, the known host pair only, 4 GPU skips) |
| 4 | The launch-order check p4-unit-1 used | done as far as the tree allows - no launch-trace test exists (grep 0 matches, re-verified); the report §4's three substitute arms re-verified first-hand (0 `<<<`, the CUDA surface host-side queries, zero kernel-target/flag change) |
| 5 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done, re-run build-only this pass (rc 0; the moved TU recompiled first-hand, zero warnings; the binary never run) |
| 6 | The HIP syntax check | missing (deferred by the coder - report §3/§5; verified unrunnable in this worktree first-hand, B1) - the FIX-FIRST ground |
| 7 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (report §2's regions + lines, §6's conflicts; the merge sims re-run at every active branch's current tip hold the predicted shapes; unit-9's branch now exists - I4) |
| 8 | Named paths, plain commit messages, no attribution lines, no push | done (c876574dc's 7 named files are the whole code diff; zero trailer lines in the range; no upstream) |

No PLAN-UPDATE or RCA is named by the plan as binding; ref/REPORT-p4-split-map-2.md section 7/4.2/10
Q1 are the plan's own references and were checked against this pass (item 1 above).

## Informational for the manager (no unit action)

- **I1 - the seam vs Q1's roads**: ratify the `stage_dev` + `stage_count` seam (the report §7.1) -
  the map's text supports the coder's reading (item 1 above), and the alternative roads (move R17
  wholesale - another unit's region; wait - contradicts the plan) were both unavailable.
- **I2 - the CPU suite's GPU-gated blind spot**: the moved TUs are not in the CPU-only build (the
  GPU gate excludes them, as for units 5/6/12 - report §7.8); the compile evidence is the stub
  syntax gate (both TUs, rc 0, re-run this pass) + the CUDA sm_75 build (re-run this pass) + the
  relinked binary; the CPU gate proves the CMake edits and the suite.
- **I3 - the review cycle on the branch**: ten review records + ten fix dispositions; REVIEW-RESULT.md
  and FIX-REPORT.md are add/add at integration (each branch carries its own records).
- **I4 - the tips moved since the report's survey**: unit-9's branch now exists (67d6ad059, stacked
  on unit-8); the report §6's "unit-9 - no branch" was accurate as of its survey. The sims above run
  at every current tip.
- **I5 - the report §1's three getenv readers of SAGUARO_PREFILL_LEND_PCT** (fixed in ad71b53a8):
  re-verified first-hand this pass (generate.cpp:9685/:10758 + split_search.cpp:214); the ledger is
  correct per file+name either way, check_env_ban rc 0.

## Nits

None new. The first review's N1-N3 stand as fixed in f96a4e8d1 and were re-verified against the tree
this pass (the 25/21+4 lambda counts, the header 121 lines via `grep -c ''`, the 6544-7171 region
anchors, the include/entry anchors at generate.cpp:44/:6585-6586).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md not in this worktree - no plans/ dir,
verified this pass; a pure verbatim move of host-side search code touches no SPEC rule's behaviour,
no numerics, no kernel, no engine/spec surface, no spec.lock).

tools/review_lint.py on this file: run before committing. REVIEW-RESULT.md the only file written and
committed (named-path); no code edited, no GPU binary run, no engine, no nvidia-smi; no path outside
the worktree read, listed or written (the HIP demo stayed under scratch/, /opt/rocm never touched);
relative paths only; no cd, no git stash, no pkill -f/pgrep -f; scratch/review8/ for this review's
outputs; the plan's named checks run one at a time; no git add -A; no sub-agents; no questions asked;
no Co-Authored-By / Claude-Session / Assisted-by lines.