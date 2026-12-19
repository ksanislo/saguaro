VERDICT: FIX-FIRST

# REVIEW-RESULT.md - the tenth review of p4-unit-13 at HEAD (6efa43cea)

R30's move (the 628-line layer split's search out of generate.cpp's main() into
engines/qfn/src/exec/split_search.{hpp,cpp} as strata::exec, move commit c876574dc) re-verified
first-hand this pass - not taken on the report's, the nine fix reports' or the nine prior reviews'
word. Every figure below is from this pass's own runs and extracts; outputs under scratch/review7/.

## Findings by severity

### FIX-FIRST ground (B1 - the tenth round on it)

- **The plan-named HIP syntax check is deferred to the manager.** PLAN-p4-unit-13.md:7 names
  "the HIP syntax check" among the behaviour-identity checks; the coder deferred it (REPORT §3's
  row, §5; FIX-REPORTs 1-9's B1, all nine agreeing). Verified unrunnable in this worktree
  first-hand again this pass:
  - the tool drives ROCm's clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94,
    FileNotFoundError at :96-97 - the file read in full this pass);
  - `--rocm` defaults to `/opt/rocm` at :118 and `SAGUARO_HIP_SYNTAX_ROCM`/`ROCM_PATH` are both
    unset (printenv this pass, rc 1);
  - the default glob is `src/*.cu` only (:66-70), so engines/qfn needs the explicit files;
  - the second prerequisite `--ggml` (third_party/llama.cpp, :95/:98-99) is absent - third_party/
    carries only beellama.cpp, exllamav3, ggml, wheels (listed this pass);
  - an in-worktree demo (TMPDIR=scratch/review7, `--rocm scratch/review7/rocm-absent`) fails at
    the tool's own first gate, hip_syntax_check.py:97, rc 1, log scratch/review7/hip_demo.log -
    `/opt/rocm` never touched, the tool's tempdir (:100) never reached.
- The brief's binding rule: a required item missing or "deferred" by the coder is FIX-FIRST, never
  MERGE / MERGE-WITH-NITS, whatever the reason given. There is no code fix for this ground on this
  branch (the nine fix dispositions agree); the manager runs the report §5's command
  (`tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
  engines/qfn/src/program/generate.cpp`) and the map's G1 on-card split-plan identity (below).

### Correctness / behaviour checks - all clean, no bugs found

- **The verbatim chain, proven this pass.** The base region (generate.cpp 6544-7171, 628 lines, at
  e4bfb933b6) is byte-identical to the map's 5951-6578 at 618d88c56b (both my own git extracts,
  cmp clean). The normalized diff (scratch/review7/norm7.diff.txt - wrapper and `state.` stripped)
  leaves 26 hunks, every one a disclosed rewrite class: the file wrapper (includes/namespace/the
  five function signatures and closings), the `o.`-Options reads via the state (:26/:30/:32/:53/
  :237/:239/:251/:259/:291/:299 of the new file), `stages[i-1]->dev` -> `stage_dev(i-1)` (:69/:93/
  :110/:308/:547), `stages.size()` -> `stage_count` (:60), the internal `carve_bytes(state, ...)`
  (:64), the fall-through `return 0` and `stage_of` as the fifth function, the namespace closing.
  The 4 disclosed manual fixes verified at their lines: `state.profile[r].first` at :235/:476,
  `qsa_shapes(state.g)` at :291, `bytes_needed_no_ring(state.g, ss, c)` at :320.
- **The 25-lambda accounting exact**: 25 `= [` definitions in my own base extract (21 auto-named +
  the 4 const-typed immediates) vs the four accessors + `run_split_search` in the new file.
  Line counts via `grep -c ''`: header 121, split_search.cpp 688, generate.cpp 32,842.
- **The structure**: the include at generate.cpp:44 after group_policy.hpp at :43; the 33-field
  designated-initializer `SplitSearchState` construction at :6550-6583, every field bound to the
  same main() local (the nine Options fields individually, geometry/profile/reserve by reference,
  the `stage_dev` lambda, `add_foreign`, `probe_pcie_h2d_gbps`, `stage_count` by value); the entry
  call at :6585-6586 carrying the region's two failure returns as main's own; the 11 qualified call
  sites re-verified line-by-line against the base at the exact -585 shift (7180/7207 -> 6595/6622,
  9050/9370 -> 8465/8785, 10067 -> 9482, 11084 -> 10499, 13639 -> 13054, 15466/15923/15972/16187
  -> 14881/15338/15387/15602); 13 `strata::exec::` references; +53/-638 in generate.cpp.
- **The control flow**: the two failure returns at split_search.cpp:624 (2, no valid split) / :628
  (1, carve failure) inside the gate; the bounds loop at :669-675 outside the gate with its
  `return 2` at :674 - verbatim base position, a no-op on the empty split_at; the fall-through
  `return 0` at :676.
- **The feature-OFF path unchanged**: the gate `multi_gpu && split_auto` at :110 skips the whole
  search; `stage_of` returns 0 on the empty split_at; the post-search carve site generate.cpp:6622
  identical modulo qualification; the carve's memo pair defaulted in the header and living in the
  state, outliving the entry call (carve_bytes is called again at :6622 after the search); the
  3-arg `stage_room` call's default kept at split_search.hpp:116.
- **The callables' safety**: `add_foreign` is generate.cpp:5427's lambda, called only at :5442/
  :6265, never reassigned; `probe_pcie_h2d_gbps` is :2802's free function - both safe as
  `std::function` copies. `place_with_reserve`'s static moved into `stage_room` (:89), read on the
  first call; this pass's tree-wide grep finds no writer of `SAGUARO_SPLIT_OWN_PLACE` anywhere
  (only the moved getenv reader, the test's name list and serve/env_switches.py's registry) - the
  timing shift is unobservable.
- **Locks, threads, stdout**: no mutex/lock_guard/thread in the new files (the one "lock" hit is
  `cudaDevAttrClockRate` at :126); all 17 output sites are `fprintf(stderr)`, zero stdout - no
  interleaving surface.
- **The launch-order arms** (the plan's check; no launch-trace test exists - this pass's grep over
  tests/ engines/qfn/tests/ serve/ tools/: 0 matches): 0 `<<<` in split_search.cpp; the whole CUDA
  surface is host-side queries (`cudaMemGetInfo` :95, `cudaDeviceGetAttribute` :125-127); the
  `cudaMalloc`/`cudaMemcpy` hits are comments verbatim from the base (:13/:233 -> :57/:286); zero
  kernel-target/flag change (the CMake diff is the two source-list lines).
- **The ledger**: the 9 `(exec/split_search.cpp, ...)` pairs match the file's 9 getenv names one
  for one; `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair stays - the three getenv readers verified
  first-hand (generate.cpp:9685, :10758 + split_search.cpp:214), the per-file+name consequence
  correct.
- **The MOVED dict**: R30 at tools/gen_region_map.py:260 in numeric position; `--check` rc 0 with
  R30 resolved in its new home and R17 GpuStage intact at 1899-1922.
- **No generated file, no test file, no secrets**: the 7-file code diff (c876574dc..HEAD empty -
  no code touched since the move) carries no serve/qfn_engine.py, no server.py, no engines/qfn/
  serve/, no wire/, no tuning/, no test file; no absolute paths or secrets in the new files.
- **The pre-existing warning**: generate.cpp:19654's `-Waddress` is base 20239's exact line (the
  -585 shift verified), outside all hunks; zero warnings from the new files (the CUDA build's
  evidence).
- **Commit hygiene**: no trailers of any kind in the range (`git log --format trailers:only` -
  none; the 16 body-text hits are the commits describing the rule), no upstream configured (no
  push), named-path adds.
- **No test changed answered->refused, no assertion weakened** (no test file in the diff).

### The plan-named checks, re-run at this tip, one at a time (CPU-only + build-only)

| check | result |
|---|---|
| code diff since the move | `git diff c876574dc..HEAD -- engines/ config/ tools/` empty; zero commits touch code since |
| CPU build | scratch/build-p4u13-base "ninja: no work to do" rc 0 (cache verified CPU-only: Release, SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF) |
| ctest | 141/143 (99%) - the known host-env pair #113 pool_tasks_test (Timeout) / #130 pool_cores_test (Failed) one for one with the documented baseline (re-verified in LastTest.log), the 4 GPU skips #124/#126/#127/#128, #58 platform_numa_test passed 0.17s |
| CUDA sm_75 build | scratch/build-p4u13-cuda (cache verified nvcc 13.1, arch 75, SAGUARO_ENABLE_CUDA=ON, tests OFF) "ninja: no work to do" rc 0, build-only; split_search.cpp.o 73,184 bytes stamped Dec 18 22:23 vs the source's 20:58; saguaro-qfn 117,539,040 bytes never run |
| check_env_ban | rc 0 (3144 reads, 2289 pairs) |
| gen_env_switch_table --check | rc 0 |
| gen_region_map --check + test_gen_region_map | rc 0 (R30 resolved) + OK |
| check_hip_compat + test_hip_compat | rc 0 + OK |
| HIP syntax check | cannot run here - B1 above |

### The merge simulations, re-run at every active branch's CURRENT tip (this pass)

All five share base e4bfb933b6 (verified merge-base): unit-8 9f3ca0bd4, unit-9 67d6ad059,
unit-10 529851491, unit-11 cffc57256, unit-12 0056e718e - all unchanged since the prior surveys.
The report's predicted shapes hold (scratch/review7/mt_*.txt): the include-slot keep-both conflict
in generate.cpp for units 8/9/11/12 (one region each), unit-10's generate.cpp clean, unit-12's
ledger SPLIT_* adjacent-drop conflict, all CMakeLists and gen_region_map.py auto-merging - plus
the REVIEW-RESULT.md add/add at integration (each branch carries a review record - an integration
fact, not a unit defect).

## Plan conformance

| # | Plan item (PLAN-p4-unit-13.md) | Status |
|---|---|---|
| 1 | Read the map's section 7 "Unit 13"; take the split the map proposes; the 10 split-knob env reads move with the search | done (c876574dc; the 10 getenv lines over 9 names verified moved, ledger and file one for one) |
| 2 | Move R30 into engines/qfn/src/exec/ (+ model/, experts/ as the map says) | done (c876574dc) - the map's row 116 assigns R30 to exec/ alone (verified this pass); the plan's "must split" phrase is the map's caveat (b) about R17 GpuStage (map :343-346), another unit's region; the seam resolution disclosed (report §7.1), manager to ratify (I1) |
| 3 | Line numbers are the map's base - find by symbol | done (located by symbol at int-14f 6544-7171; byte-identity re-verified this review, cmp clean) |
| 4 | Touch ONLY the unit's region and its new files | done (the 7-file diff; the shared ledger + MOVED dict follow the disclosed unit-10/12 precedent; R17 and units 8-12's regions untouched - their sides intact in every merge simulation) |
| 5 | The unit-5/6/7 way: one verbatim move commit (header + namespace strata::<dir>), call sites unchanged, separate from any cleanup | done (c876574dc; strata::exec; the 11 call sites re-qualified with the struct as first argument as units 8/11/12 delivered "unchanged"; no cleanup) |
| 6 | CPU build + ctest | done (re-run this review: build current rc 0; ctest 141/143, the known host pair one for one with the baseline) |
| 7 | The launch-order check p4-unit-1 used | done via the substitute arms (no launch-trace test exists - 0 matches; 0 `<<<`; call sites kept at their positions; zero kernel-target/flag change) |
| 8 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done (build-only, current rc 0; the binary never run; zero warnings from the new files) |
| 9 | The HIP syntax check | missing - deferred to the manager, unrunnable in this worktree (verified first-hand above); the brief's rule makes this FIX-FIRST whatever the reason |
| 10 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (committed; its contents verified first-hand this review, the merge simulations re-run at the current tips) |
| 11 | Named paths, plain commit messages, no attribution lines, no push | done (no trailers in the range, no upstream, named-path adds) |

## GPU/HIP owed to the manager (listed, none run)

- G1 - the on-card split-plan identity after R30's move: the map's section 9 G1 for this unit
  (stage_room's cudaMemGetInfo read decides placement; the CUDA sm_75 build here is build-only).
- G2 - the HIP syntax check: `tools/hip_syntax_check.py --rocm /opt/rocm
  engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` (explicit files -
  the tool's default glob is src/*.cu only; needs ROCm's clang and third_party/llama.cpp).
- G3 - the Metal/macOS and Windows builds with the new sources (the Metal executable's list
  edited; no macOS/clang-cl here) and the SAGUARO_QFN=ON parent build.
- G4 - G0 on the CUDA/HIP arms: the engine build/link itself (CB1).

## Informational (manager/integration facts, no unit action)

- I1 - the seam vs the map's section 10 Q1's two roads for the manager to ratify: the map's row 116
  assigns R30 to exec/ alone and the "must split" note is caveat (b)'s about R17 (verified against
  the map this pass); the carried seam is the one int field Q1 names (`stage_dev` + `stage_count`).
- I2 - the CPU suite's GPU-gated blind spot: the moved TUs are not in the CPU-only build (as for
  units 5/6/12); the CUDA sm_75 build is their compile evidence.
- I3 - the branch now carries nine review records + nine fix dispositions; the REVIEW-RESULT.md
  add/add at integration.
- I4 - all active branch tips unchanged since the prior surveys; this review's merge simulations
  re-run at them.
- I5 - the report §1's three-getenv-readers wording of SAGUARO_PREFILL_LEND_PCT verified
  first-hand (generate.cpp:9685/:10758 + split_search.cpp:214); the ledger correct either way.

No new nits - the first review's N1-N3 stand as fixed in f96a4e8d1 and were spot-checked again
against the tree this pass (the lambda counts, the header's 121 lines, the 6544-7171 anchors, the
include/state/entry anchors, the 13 references, the 0 `<<<`).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md not in this worktree - no plans/ dir,
verified this pass; a pure verbatim move of host-side search code touches no SPEC rule's behaviour,
no numerics, no kernel, no engine/spec surface, no spec.lock).

tools/review_lint.py on this file: OK before committing.

This review: REVIEW-RESULT.md the only file written and committed (named-path); no code edited, no
GPU binary run, no engine, no nvidia-smi (the CUDA build build-only); no path outside the worktree
read, listed or written; relative paths only; no cd, no git stash, no pkill -f/pgrep -f; the
plan-named checks and the house lints one at a time; scratch/review7/ for this review's outputs;
no git add -A; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines.