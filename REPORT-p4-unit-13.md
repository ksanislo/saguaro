# REPORT-p4-unit-13.md - P4 item 1's thirteenth step: the layer split's search out of QFN main() (exec/, R30)

The plan (`PLAN-p4-unit-13.md`): move the map's R30 - the layer split's search, the series' largest
single move - out of `engines/qfn/src/program/generate.cpp`'s `main()` into `engines/qfn/src/exec/`
as `strata::exec`, the unit-5/6/7 way (one verbatim move commit, header + namespace, call sites
unchanged, separate from any cleanup), behaviour identical, checked by CPU build + ctest, the
launch-order check p4-unit-1 used, a CUDA sm_75 build of saguaro-qfn and the HIP syntax check;
then this report (regions moved, lines, expected conflicts with units 8-13) and its commit.
Named paths, plain commit messages, no attribution lines, no push. Unattended: no questions
asked, every deviation disclosed in section 7.

Move commit: `c876574dc` (7 files, +874/-646). This report: the second and last commit.

## 1. The unit and why

The map (`ref/REPORT-p4-split-map-2.md` section 7, "Unit 13 - exec/ (M12): R30 the split search,
current 5951-6578 (628 lines)") assigns the region to **exec/**, ranks it sixth ("zero
collisions"), and marks it **G1** ("stage_room@5995 calls cudaMemGetInfo (a live VRAM read) - GPU
owed: the on-card split-plan identity after the move; the first map called M12's split search
'pure planning - G0', but that read keeps this one G1 (placement changes behavior)"). The plan's
"the map says it 'must split' across model/+experts/+exec" is the map's note about the **GpuStage
type (R17)**, not about R30's contents: caveat (b) - "the stages[i-1]->dev reads are the GpuStage
barrier - one int field, but the GpuStage type (R17@1832-1855) is unmoved, and the first map's 4.2
says it 'must split' across model/+experts/+exec (section 10 Q1)" - and Q1's two roads: move the
type wholesale now ("which unblocks unit 13") or wait for the split decision. Neither road was
available to this unit: moving R17 would touch another unit's region (the plan: "touch ONLY your
unit's region and its new files"), and waiting contradicts the plan's "do it". The resolution is
the seam - Q1 names the barrier as "one int field", and the state carries exactly that (the
`stage_dev` callable + the `stage_count` value), plus the two other unmoved callables the search
reaches through (`add_foreign`, main()-level at int-14f 5426, and `probe_pcie_h2d_gbps`, the map's
R25 at 2802) as `std::function` members - the unit-7 injection pattern unit-12's report describes
for the same three deps ("the three R18/R19/R25 deps injected per the unit-7 pattern"). The type
stays in generate.cpp until the map's model/+experts/+exec split moves it (the header says so).

The map's state-struct sketch - `SplitSearchState { Options& o, const std::vector<GpuStage*>&
stages, the native_pack/late references, ... }` - assumes both types are available via a header;
`Options` and `GpuStage` are generate.cpp's file-local types and unmoved, so the struct carries
the nine `Options` fields the search reads individually (the unit-3 GroupPolicy precedent - the
same two types, same answer) and the barrier as the seam above. **35 members**: 33 initialized at
the construction (the geometry, the load's figures, the split's resolved state incl. `mtp_first`,
the pack's figures, the reserve's figures, the nine Options fields, the three callables, the stage
count) + the carve's defaulted pair (`carve_ok`, `carve_memo` - the region's own state, which must
outlive the entry call: `carve_bytes` is called again at the old 7207 site after the search).

**Coordinates.** The map's line numbers are its base's - the plan says so ("Line numbers are the
map's base - find by symbol"). The region was located by symbol at base `e4bfb933b6` (int-14f):
**generate.cpp lines 6544-7171, 628 lines**, anchored by the region map's own R30 manifest anchor
(`("R30", "carve_bytes", "lam")`) and verified byte-identical to the map's 5951-6578 extract at
the map's base `618d88c56b` (diff clean, re-run for this report).

**Contents as found.** The map's list - the whole search: `gdn_snapshot_bytes`, `carve_bytes`,
`stage_room`, `stage_left`, `cost`, `predict`, `stage_max`, `chunk_bytes`, `can_start`,
`slots_est_of`, `fit_one`, `all_fit`, `room_mib`, `parts_of`, `consider`, `proportional`, `search`,
`range_hold`, `fmt`, `split_diagnosis`, `stage_of`, plus `PartStat` and `kAutoLendPct` ("All 25
lambdas are defined AND called inside the region ... self-contained") - reconciles against the
tree: the base region carries 25 `= [` lambda definitions (21 auto-named + the 4 const-typed
immediates place_with_reserve, link_abs, split_uniform and kAutoLendPct - the map's 25 is exact;
section 7.3). The four the engine calls from outside the region (`gdn_snapshot_bytes`, `carve_bytes`,
`stage_room`, `stage_of`) became the header's four accessors; place_with_reserve moved into
`stage_room`; the other 20 moved verbatim into `run_split_search` (the 17 nested `auto` lambdas -
the gate's `chunk_bytes` among them - plus the const-typed `link_abs`, `split_uniform` and
`kAutoLendPct`). `PartStat` is the entry's local
struct. `mtp_first` (int-14f 6368) is main()-level - the region's cap loop reads it - so it is a
state reference, not a moved lambda.

**The env reads.** The map: "The 10 env reads (the split knobs) move with the region." The region
carries 10 `getenv` lines over 9 distinct names (`SAGUARO_SPLIT_OWN_PLACE`, `_SPEED_SCALE`,
`_LINK_ABS`, `_UNIFORM`, `_MISS_MS`, `_COVER_B`, `SAGUARO_LAYER_SPLIT_GATE`,
`SAGUARO_SPLIT_NEAR_TIE_PCT`, `SAGUARO_PREFILL_LEND_PCT`); all moved. `SAGUARO_SPLIT_POSTCACHE_MIB`
(`kPostCacheMib`, int-14f 6540-6543) stays in main(): its definition is R29's last lines and its
value is read outside the region (the cache-sizing line) - the state carries it by const ref.
`SAGUARO_PREFILL_LEND_PCT` has three getenv readers after the move: the map's Q2's two
`kAutoLendPct` definitions - R35's (generate.cpp 10757, stays in main per unit-12's commit) and
the region's gate read (now exec/split_search.cpp 214) - plus the split-probe pre-flight's `kPct`
lambda (generate.cpp 9685, main()-level, outside the region), a third reader of the same name in
generate.cpp. The ledger pairs are per file+name: `(generate.cpp, SAGUARO_PREFILL_LEND_PCT)` stays
for both of its readers, and the region's gate read adds
`(exec/split_search.cpp, SAGUARO_PREFILL_LEND_PCT)`.

## 2. The move (c876574dc)

Seven files:

- `engines/qfn/include/strata/exec/split_search.hpp` (new, 121 lines) - device-free: the forward
  declarations (`strata::core::{ModelGeometry, WeightTable, SessionState}`), the 35-member
  `SplitSearchState`, and the five declarations (`run_split_search`, `gdn_snapshot_bytes`,
  `carve_bytes`, `stage_room`, `stage_of`), as `strata/sched/group_policy.hpp` does for the same
  two file-local types.
- `engines/qfn/src/exec/split_search.cpp` (new, 688 lines) - `namespace strata::exec`, the five
  moved bodies with per-function unit comments.
- `engines/qfn/src/program/generate.cpp` +53/-638 (33,427 -> 32,842 lines): the include at :44
  (after `strata/sched/group_policy.hpp`), the 5-line pointer comment at the region's place, the
  designated-initializer struct construction (33 fields; C++20 designated initializers - the
  unit-3 `pause_path.hpp:220` precedent), the entry call
  `if (const int split_search_rc = strata::exec::run_split_search(split_search_state); split_search_rc != 0) return split_search_rc;`
  (the region's two failure returns - the no-valid-split 2, the carve failure's 1 - come back as
  the entry's return, and main() carries them out as its own), and the **11 call sites** rewritten
  qualified with the struct as the new first argument, positions and arguments otherwise unchanged
  (the plan's "call sites unchanged" as units 8/11/12 delivered it): old 7180/7207 (`stage_of`,
  `carve_bytes`), 9050/9370 (`gdn_snapshot_bytes`, the two pipeline-window sizings), 10067
  (`stage_room`), 11084/15466/15923/15972/16187 (`stage_of`), 13639 (`gdn_snapshot_bytes`).
- `engines/qfn/CMakeLists.txt` +1 - `src/exec/split_search.cpp` into the `strata` target's source
  list (line 1350, inside the GPU gate like `evict_*.cpp`; the target's OUTPUT_NAME is saguaro-qfn).
- `engines/qfn/metal/CMakeLists.txt` +1 - `${S}/exec/split_search.cpp` into the Metal executable's
  list (the `evict_*.cpp` shape).
- `config/env_reads_allow.txt` +9/-8 - via the house tool (`check_env_ban.py --write`, a reviewed
  diff; unit-10/12 precedent): the nine `(exec/split_search.cpp, ...)` pairs in, the eight stale
  `(generate.cpp, ...)` pairs out (`SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair stays - section
  1). `check_env_ban.py` rc 0 after.
- `tools/gen_region_map.py` +1 - the MOVED dict's `"R30": "engines/qfn/src/exec/split_search.cpp"`
  in numeric position (between R12 and R31; units 8/10 appended after R31 - the keep-all
  convergence meets all of them at integration, section 6). `--check` rc 0: `R30 carve_bytes
  def@61 range 61-82 (moved: engines/qfn/src/exec/split_search.cpp)`; the tool's 26 tests OK.

No new library: the .cpp is device-coupled like the code it moved from (`stage_room`'s
`cudaMemGetInfo`, the speed loop's `cudaDeviceGetAttribute`), so like generate.cpp itself it has
no CPU-only seat; the header stays device-free.

**The rewrites - 66 pairs, all capture reads.** The verbatim chain, each link asserted: the base
region extract -> `scratch/p4/move_u13.py` (line-targeted, asserted rewrite rules) ->
`scratch/p4/u13_functions.json` (62 changed pairs, 124 lines, reviewed) ->
`scratch/p4/assemble_u13.py` (wrappers only) -> `split_search.cpp`, plus **4 manual fixes** the
first pass missed (re-assembly diff = exactly these 4): `state.profile[r].first` at :235 and :476,
`qsa_shapes(state.g)` at :291, `bytes_needed_no_ring(state.g, ss, c)` at :320. The statements,
order and arguments are the moved ones; the compiler proves the rest (both TUs clean).

Two placement notes: the state parameter is named `state`, not the house `st` - the moved code
carries two `st` locals (the `predict` lambda's stage index, `stage_of`'s loop variable) that
would shadow it; and `place_with_reserve` (the `SAGUARO_SPLIT_OWN_PLACE` static's user) moved into
`stage_room` as the function's own static - read on the first call, the same value the main()-level
static read (nothing writes the name in between; the unit-5/6 timing argument).

## 3. Tests (CPU only + the plan's CUDA build, the plan's named checks, one at a time)

| check | command | result |
|---|---|---|
| baseline | int-14f's documented suite (unit-12's report: 143 = 137 passed + 4 GPU skips + the 2 host-env pair; unit-6's earlier 129/131) | the comparison baseline; no pre-move build run here (the worktree was already moved; `git stash` forbidden) |
| stub syntax gate, both TUs | `g++ -std=c++20 -fsyntax-only -DSTRATA_VERSION='"1.3.10"' -I scratch/p4/stub -I engines/qfn/include -I engines/qfn/metal/include -I runtime/mem/include -I src -I include -I runtime/platform/include -I runtime/sample/include -I runtime/conv/include` over `split_search.cpp` + `generate.cpp` | rc 0, zero output (the stub: a copy of `metal_compat/cuda_runtime.h` + the CUDART_VERSION 12060 define - p4-unit-1/2/3/4/5's method; the include set grown for int-14f's generate.cpp - settings_file/grow_path/lock cross the trees as their CMake comments say) |
| CPU configure | `cmake -S engines/qfn -B scratch/build-p4u13-base -G Ninja -DSAGUARO_BUILD_TESTS=ON` | rc 0 |
| CPU build | `cmake --build scratch/build-p4u13-base` | rc 0 (**353/353** steps; zero warnings - `grep -ci warning` over the log: 0); generate.cpp/split_search.cpp are not in the CPU-only build (the GPU gate) - the gate proves the CMake edits + the suite, the stub gate + the CUDA build are the moved TUs' compile evidence (unit-1 section 2's shape, as units 5/6/12) |
| ctest | `ctest --test-dir scratch/build-p4u13-base -j4` | **141/143** - the known host-env pair `pool_tasks_test` #113 (Timeout) + `pool_cores_test` #130 one for one with the baseline; #58 `platform_numa_test` failed the first run ("mapping bound to node 1: 0 MiB") and passes on re-run with the same binary - the host memory drift the unit-8 review's O1 traced and unit-12's report discloses; the 4 GPU-gated skips as always |
| CUDA configure | `cmake -S engines/qfn -B scratch/build-p4u13-cuda -G Ninja -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` | rc 0 (nvcc 13.1.115, host g++ 14.2.0; "Strata: CUDA enabled, arch 75") |
| CUDA sm_75 build | `cmake --build scratch/build-p4u13-cuda --target strata` | rc 0 (**210/210** steps; `saguaro-qfn` linked, never run); **zero warnings from the new files**; the one `generate.cpp:19654 -Waddress` (`why == "no VRAM for its YaRN RoPE rows"`) confirmed pre-existing - outside all 13 of my hunks, the same warning units 10/12's reports trace to base 20239; my one warning (the construction's missing `carve_memo` initializer, `-Wmissing-field-initializers`) fixed before the commit via the header's default member initializer |
| check_env_ban | `python3 tools/check_env_ban.py` | rc 0 (after the ledger update; rc 1 before it, with exactly the predicted +9/-8) |
| gen_env_switch_table | `python3 tools/gen_env_switch_table.py --check` | rc 0 (name-based; the 9 names already classified) |
| gen_region_map | `python3 tools/gen_region_map.py --check` + `python3 tools/test_gen_region_map.py` | rc 0 (R30 resolved in its new home) + 26 tests OK |
| check_hip_compat | `python3 tools/check_hip_compat.py` + `python3 tools/test_hip_compat.py` | rc 0 ("every CUDA name and header the HIP build compiles has a mapping...") + OK |
| HIP syntax check | `python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` | **cannot run here** - no `/opt/rocm` on this host (the tool needs ROCm's clang; its default glob is `src/*.cu` only, so engines/qfn needs the explicit files - unit-8's review notes the same). Manager-owed; section 5 |

No test file touched (the plan's "moves only"; the 143-test suite is the verification); no test
changed answered->refused; no assertion weakened.

## 4. The launch-order check the plan asks for

**No launch-trace test exists in this tree** (re-verified as p4-unit-1/2/3/4/5/6/8/10 did -
`grep -rl 'launch.trace\|launch.order\|kernel.order'` over tests/ engines/qfn/tests/ serve/ tools/:
0 matches). What was checked instead, for "no kernel launch order changes" - p4-unit-1's three
arms:

1. **The moved body launches nothing.** Zero `<<<` in `split_search.cpp` (mechanical grep). Its
   whole CUDA surface is host-side queries - `cudaMemGetInfo` x4 (stage_room),
   `cudaDeviceGetAttribute` x4 (the speed loop), `cudaGetErrorString` x2, `cudaGetLastError` x2,
   `cudaSuccess` x2, `cudaError` x1 - and the two `cudaMalloc`/`cudaMemcpy` hits are comments
   verbatim from the base (split_search.cpp:57/:286 <-> base extract :13/:233). Queries cannot
   reorder a launch, and they are the same reads at the same points (the verbatim chain, section
   2). Unlike unit-6's launch-free move, R30 is device-coupled (the map's G1) - which is why the
   on-card identity is owed (section 5), not because anything launches.
2. **The call sites keep their statements, positions and arguments** - 11 sites, only qualified
   with the struct as the new first argument (section 2); the entry call carries the region's two
   failure returns as main's own, the same control flow the region's `return 2`/`return 1` had.
3. **Zero kernel-target/flag change** - the CMake diff is the two source-list lines (section 2);
   no CUDA flag, no kernel target, no link order touched.

## 5. GPU work owed to the manager (listed, not run)

- **The on-card split-plan identity after R30's move** - the map's section 9 G1 for this unit:
  "stage_room's cudaMemGetInfo read decides placement, so the move is G1, and the plan must come
  out identical on the card." The CUDA sm_75 build here is build-only (the binary never run, no
  GPU, no engine, no nvidia-smi).
- **The HIP syntax check** - no `/opt/rocm` on this host: `python3 tools/hip_syntax_check.py
  --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp`
  (explicit files - the tool's default glob is `src/*.cu` only). Substitute evidence here:
  `check_hip_compat` rc 0 (every CUDA name the moved code uses already has a mapping - they are
  generate.cpp's own names), the CUDA sm_75 build rc 0, the stub gate rc 0 on both TUs.
- **The Metal/macOS and Windows builds** with the new sources (the Metal executable's list edited;
  no macOS/clang-cl here), and the `SAGUARO_QFN=ON` parent build.
- **G0 on the CUDA/HIP arms** - the engine build/link itself (CB1).

## 6. Expected conflicts per active branch

Merge simulations: `git merge-tree --write-tree` of this branch (c876574dc) against every active
branch's **current tip**, all sharing base `e4bfb933b6` (verified: every branch's merge-base with
HEAD is int-14f). The include slot is the series' shared convergence point - units 8/11/12/13 all
insert their include after `strata/sched/group_policy.hpp` (unit-10 inserted at :237 instead), so
the integration resolves it as the union (4 lines), unit-12's report's "include union" shape
extended by one.

- **unit-8 @ `9f3ca0bd4`** - 1 conflict: `generate.cpp`'s include slot (my `exec/split_search.hpp`
  vs their `platform/host_telemetry.hpp`) - keep-both union. Resolved simulation: 0 markers,
  32,620 lines (= 33,427 - 585 - 222, the arithmetic exact), both includes present, my
  `split_search_state` construction present, my old lambda gone, their 347 qualified
  `strata::platform::` call sites and `src/platform/host_telemetry.cpp` present.
  `tools/gen_region_map.py` auto-merges (my R30 before R31, their R18/R19 appended after R31 -
  the append-vs-append keep-all converges at integration, their O3's disclosed shape).
- **unit-10 @ `529851491`** - **CLEAN** (rc 0): their include at :237 (a different slot), their
  MOVED R22 after R31, their ledger pairs in different sections.
- **unit-11 @ `0fe613283`** - 1 conflict: the same include slot (vs their
  `model/control_vectors.hpp`) - keep-both. Resolved: 0 markers, 32,764 lines (= 33,427 - 585 -
  78), `control_vectors.cpp` present, their 2 qualified `strata::model::` references. (Their
  branch carries only the move commit - no MOVED/ledger update; R24's map entry is left to them
  or the integrator, disclosed as found.)
- **unit-12 @ `34ef953f2`** - 2 conflicts: the include slot (vs their `mem/chunk_plan.hpp`,
  keep-both; resolved: 0 markers, 32,554 lines = 33,427 - 585 - 288, `chunk_plan.cpp` present,
  their 21 qualified `strata::mem::` references) + `config/env_reads_allow.txt`'s SPLIT_* block -
  the adjacent-drop overlap (their `SAGUARO_SPLIT_CHUNK16K` drop vs my `SPLIT_COVER_B`/
  `SPLIT_LINK_ABS`/`SPLIT_MISS_MS` drop inside one context window). Resolved keep-all: both drops
  apply (the four generate.cpp pairs gone, the `exec/` + `mem/` pairs present, 0 markers, the
  untouched pairs - `SPLIT_MTP_BATCH` etc. - intact). Both CMakeLists auto-merge (their strata_mem
  library block vs my source-list line); `gen_region_map.py` auto-merges (my R30 before R31,
  their R35 after R31).
- **unit-9** - no branch (as units 8/10's reviews found).
- **The MOVED dict at full integration**: my R30 (numeric position) meets units 8/10's R18/R19/R22
  and unit-12's R35 (all appended after R31) as the keep-all append-vs-append convergence -
  unit-10's O2 ("the MOVED keep-all convergence meets units 8/10/12 once at integration"), now
  8/10/12/13. The pairwise simulations above already show each merge clean or trivially resolved.

## 7. Open questions, deviations

1. **The GpuStage barrier (the map's Q1)** - neither road taken wholesale: moving R17 would touch
   another unit's region (the plan's constraint), waiting contradicts the plan. The seam carries
   the one int field Q1 names (`stage_dev` + `stage_count`); the map's sketch's
   `const std::vector<GpuStage*>& stages` member is replaced by them. The type stays in
   generate.cpp until the map's model/+experts/+exec split moves it.
2. **The `Options& o` member** - the struct carries the nine Options fields individually
   (Options is generate.cpp's file-local type; the unit-3 GroupPolicy precedent, the same answer
   the map's own sketch could not take without a header).
3. **The map's "25 lambdas" - the tree matches** - the base region carries 25 `= [` lambda
   definitions (21 auto-named + the 4 const-typed immediates place_with_reserve, link_abs,
   split_uniform and kAutoLendPct), so the map's 25 is exact and there is no count difference
   (an earlier draft of this report miscounted the tree at 22 by omitting the three static
   immediates; corrected per review nit N1). The map's 21-name contents list matches the
   auto-named set, plus `PartStat`, a struct, and `kAutoLendPct`.
4. **The state parameter is named `state`, not the house `st`** - the moved code carries two `st`
   locals that would shadow it (section 2).
5. **The ledger + MOVED updated by this unit** - the unit-10/12 precedent (the house tool, a
   reviewed diff, the branch green), not the int-14g fixup road (where the integrator added
   unit-7's missing R63 entry after the merges). The conflict shapes are disclosed in section 6.
6. **`place_with_reserve`'s static moved into `stage_room`** - read on the first call; the timing
   shift is unobservable (nothing writes `SAGUARO_SPLIT_OWN_PLACE` after startup - the unit-5/6
   argument).
7. **The map's coordinates vs int-14f's** - 5951-6578 (the map's base) -> 6544-7171 (int-14f, the
   +593 shift); located by symbol per the plan, byte-identity re-verified for this report.
8. **The CPU build does not compile the moved TUs** (the GPU gate excludes them, as for units
   5/6/12) - the stub syntax gate (both TUs, rc 0) + the CUDA sm_75 build (rc 0) are the compile
   evidence; the CPU gate proves the CMake edits and the suite.

## 8. Rules checked

- **CFG-2 (the env ban)**: the nine moved names' pairs follow via the house tool;
  `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp pair stays (R35's read + `kAutoLendPct` remain - the
  map's Q2's two definitions, unit-12's commit); no new env name invented.
- **The parallel-unit constraint**: the only files touched are generate.cpp (my region + the
  include + the 11 call sites), the two CMakeLists (source-list lines), the two new files, and the
  two shared artifact files (the ledger + the MOVED dict - the unit-10/12 precedent, disclosed);
  no other unit's region touched (R17 `GpuStage` stayed; units 8/10/11/12's regions untouched -
  verified: their sides' content intact in every merge simulation).
- **"Moves only" / separate from any cleanup**: the commit carries the move + its bookkeeping; no
  cleanup, no comment fixes elsewhere (the pre-existing `-Waddress` at 19654 left as found -
  outside the region).
- **No test touched/flipped/weakened**; no assertion weakened.
- **No generated file**: `serve/qfn_engine.py`, `server.py`, `engines/qfn/serve/`, `wire/`,
  `tuning/` zero-line diffs (the commit's 7 named files are the whole diff).
- **Commit hygiene**: named-path adds (never `git add -A`), no attribution trailers (no
  Co-Authored-By / Claude-Session / Assisted-by), no push.
- **SPEC-saguaro.md**: absent from this worktree (as units 8/10's reviews noted) - a pure verbatim
  move of host-side search code touches no SPEC rule's behaviour, no numerics, no kernel, no
  engine/spec surface, no spec.lock change.