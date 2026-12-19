# REVIEW-RESULT.md - review of p4-unit-13 (P4 item 1's thirteenth step: the map's R30, the layer split's search, out of QFN main() - moves only)

VERDICT: FIX-FIRST

Scope: `git diff e4bfb933b6ebcb28fc51a88721599975aa987e8b..HEAD` in this worktree - the move `c876574dc`
(the code under review), the report `3ffa36ffe` with its prose fixes `f96a4e8d1` and `ad71b53a8`, the branch's
eight prior review records (`742c6c5bc`, `3eda7e441`, `5cdb514a3`, `df67c8a23`, `c4b90c3ba`, `743ba5fb6`,
`82ab96b33`, `65478bb7e`) and eight fix dispositions (`5eff5218b`, `d611caace`, `8b40c66b4`, `ee1bd8f1d`,
`b49a7093d`, `18d259bad`, `c49076de7`, `d10f1477c`) - against PLAN-p4-unit-13.md and
REPORT-p4-unit-13.md. This is the ninth review pass on the branch; every load-bearing claim was re-verified
first-hand here - my own region extracts from both bases, my own normalized diff (scratch/review9/), my own
re-runs of the plan-named CPU checks, the house lints and the CUDA sm_75 build, my own merge simulations at
every active branch's current tip - not taken on the report's, the fix reports' or the prior reviews' word.
The reviewer ran the plan-named CPU checks one at a time and the CUDA sm_75 build (build-only, never run);
no GPU binary, no engine, no nvidia-smi; nothing outside the worktree read, listed or written.

## 1. The move, verified first-hand

**The verbatim chain.** My own extracts: the base region `e4bfb933b6` 6544-7171 and the map's base `618d88c56b`
5951-6578 are byte-identical (`cmp` clean, scratch/review9/base_region.txt vs map_region.txt, 628 lines, 25
`= [` lambda definitions - the map's 25 exact, 21 auto-named + the 4 const-typed immediates). My own
normalized diff (scratch/review9/norm9.diff.txt - the moved file's body with the wrapper and the `state.`
prefix stripped): **11 hunks**, every one a disclosed class - the gdn/carve/stage_room lambda signatures and
closings as the new file's functions (namespace + per-function unit comments), `place_with_reserve` moved into
`stage_room` as the function's own static, the `o.*` Options reads through the state, the
`stages[i-1]->dev` -> `stage_dev(i-1)` seam at its sites, `stages.size()` -> `stage_count`, the internal
`carve_bytes(state, ...)` qualified call, `stage_of` as the fifth function, the bounds loop verbatim outside
the feature gate with its `return 2`, and the fall-through's added `return 0` - plus one normalizer artifact
(the comment line where the base's "streamed state.  bytes_needed" loses its "state." to my sed). No
undisclosed statement, order or argument change anywhere.

**The structure.** The include at generate.cpp:44 (after `strata/sched/group_policy.hpp` at :43), the 5-line
pointer comment at :6546-6550, the 33-field designated-initializer `SplitSearchState` construction at
:6550-6583 (every field bound to the same main() local the capture read; the `stage_dev` lambda,
`add_foreign`, `probe_pcie_h2d_gbps` and `stage_count` as disclosed), the entry call at :6585-6586 carrying
the region's failure returns as main()'s own. 13 `strata::exec::` references; the 11 qualified call sites
re-verified line-by-line against the base at the exact -585 shift (7180/7207/9050/9370/10067/11084/13639/
15466/15923/15972/16187 -> 6595/6622/8465/8785/9482/10499/13054/14881/15338/15387/15602), arguments and
positions otherwise identical. generate.cpp 33,427 -> 32,842 lines (+53/-638 in the move commit; 7 files,
+874/-646). The header (121 lines by `grep -c ''`) is device-free: forward declarations, the 35-member state
(33 initialized + the carve's defaulted pair), the five declarations, the `stage_room` default `search = false`
kept. The two CMakeLists edits are the source-list lines inside the GPU gate / the Metal executable's list.

**The control flow and the feature-OFF path.** The moved body's returns: the no-valid-split `return 2` and the
carve failure's `return 1` (split_search.cpp:624/:628, the base's :571/:575 at the +53 shift), the bounds
loop's `return 2` at :674 **outside** the `if (multi_gpu && split_auto)` gate exactly as in the base (:621,
also outside), the fall-through `return 0` at :676 which main() carries as its own - the same control flow the
inline region had. Feature OFF: the bounds loop iterates the user's `split_at` (empty unless asked) and is a
no-op, `stage_of` returns 0, the post-search carve site (generate.cpp:6622) identical modulo qualification,
the memo in the state outliving the entry call (the :7207-base site's second call works). The state's reference
semantics: `split_at`/`err`/`wt` mutable references see later mutations as the capture did; `stage_count` by
value read at the same point; the three `std::function` copies safe (the callables are never reassigned).

**No launches, no locks, no stdout.** 0 `<<<` in split_search.cpp; the CUDA surface is host-side queries
(`cudaMemGetInfo` :95, `cudaDeviceGetAttribute` :125-126, `cudaGetErrorString`/`cudaGetLastError`), the two
`cudaMalloc`/`cudaMemcpy` hits comments verbatim from the base. No locks/threads/mutexes (the one "lock" hit
is `cudaDevAttrClockRate` :126 - no nested-acquire question). All 17 output sites `fprintf(stderr`, 0 stdout -
no line-interleaving change. The launch-order check the plan names: no launch-trace test exists in this tree
(my own grep over tests/ engines/qfn/tests/ serve/ tools/: 0 matches), so the report's three substitute arms
hold as re-verified (no launches in the moved body; call sites keep statements/positions/arguments; zero
kernel-target/flag change - the CMake diff is the two source-list lines).

**The ledger, the MOVED dict, the env reads.** The nine `(exec/split_search.cpp, ...)` pairs match the file's
nine distinct getenv names one for one (10 getenv lines - `SPLIT_MISS_MS`/`SPLIT_COVER_B`/`SPLIT_NEAR_TIE_PCT`
read twice on their lines); the eight stale generate.cpp pairs out, `SAGUARO_PREFILL_LEND_PCT`'s generate.cpp
pair stays - verified first-hand: three getenv readers of that name after the move (generate.cpp:9685's probe
`kPct`, :10758's R35 `kAutoLendPct`, split_search.cpp:214's - the report's I5 wording, correct). `check_env_ban`
rc 0 (3144 reads, 2289 pairs). The MOVED dict's R30 entry in numeric position; `gen_region_map --check` rc 0
with R30 resolved in its new home (`def@61 range 61-82`) and R17 intact at 1899-1922; 26 tests OK.

**The seam vs the map (verified against the map's rows this pass).** The map's row 116 assigns R30 to **exec/
alone**; the "must split across model/+experts/+exec" note is caveat (b)'s about the **GpuStage type (R17)**
(map lines 343-346), not about R30's contents - so the plan's parenthetical "+ model/, experts/ as the map
says" does not reach R30, and moving R17 would touch another unit's region (the plan's constraint). The seam
(the `stage_dev` callable + `stage_count` - the "one int field" caveat (b) names, plus the two other unmoved
callables as `std::function` members) is the reading the map supports. For the manager to ratify (I1), not a
defect.

**The pre-existing warning.** generate.cpp:19654's `-Waddress` (`why == "no VRAM for its YaRN RoPE rows"`) =
base 20239 at the exact -585 shift, outside all 13 of the move's hunks - pre-existing, left as found.

## 2. The checks, re-run at this tip (one at a time, CPU only + the plan's CUDA build)

| check | result |
|---|---|
| CPU build (`scratch/build-p4u13-base`, cache verified CPU-only: Release, TESTS=ON, CUDA/HIP OFF) | rc 0, "ninja: no work to do" - current; the code diff `c876574dc..HEAD` is empty (only the report/review/fix .md files), so the tree matches the build |
| ctest (`-j4`) | **141/143** of the 143 registered - the known host-env pair #113 `pool_tasks_test` (Timeout) + #130 `pool_cores_test` (Failed, the topology assertion) one for one with the documented baseline, the 4 GPU-gated skips #124/#126/#127/#128, #58 `platform_numa_test` passing |
| CUDA sm_75 build (`scratch/build-p4u13-cuda`, cache verified nvcc 13.1 + arch 75 + CUDA ON + tests OFF; `--target strata`) | rc 0, current; `saguaro-qfn` 117,539,040 bytes, **never run** (build-only - the plan's named check) |
| check_env_ban | rc 0 (3144 reads, 2289 pairs) |
| gen_env_switch_table --check | rc 0 |
| gen_region_map --check + test_gen_region_map | rc 0 (R30 resolved) + 26 tests OK |
| check_hip_compat + test_hip_compat | rc 0 + OK |
| HIP syntax check (the plan's named check) | **cannot run here** - B1 below |

No test file touched (the plan's "moves only"); no test changed answered->refused; no assertion weakened.
No generated file in the 10-file diff (`serve/qfn_engine.py`, `server.py`, `engines/qfn/serve/`, `wire/`,
`tuning/` zero - the diff's 10 files are the whole change); no secrets or out-of-repo paths in the new code;
no attribution trailers over the range (grep 0); the branch has no upstream (no push).

## 3. Plan conformance

Every numbered item PLAN-p4-unit-13.md requires (it names no PLAN-UPDATE or RCA):

| # | plan item | status |
|---|---|---|
| 1 | Move the map's R30 (the split search, 628 lines) out of generate.cpp's main() into engines/qfn/src/exec/ (+ model/, experts/ "as the map says") | done (`c876574dc`) - into exec/ alone, which is what the map's row 116 says for R30 (the "must split" note is caveat (b)'s about R17, map :343-346); the seam carries the GpuStage barrier; disclosed in report §1/§7.1, re-verified against the map this pass |
| 2 | Touch ONLY the unit's region and its new files (parallel units 8-13) | done - the 7 named files; the two shared artifact files (the ledger, the MOVED dict) follow the disclosed unit-10/12 precedent; no other unit's region touched (R17 intact at 1899-1922, their sides intact in every merge simulation) |
| 3 | One verbatim move commit (header + namespace strata::exec), call sites unchanged, separate from any cleanup | done - `c876574dc` is the only code commit; the 11 call sites qualification-only at the exact -585 shift; no cleanup mixed in |
| 4 | Behaviour identical: CPU build + ctest | done - re-run at this tip: build rc 0 current, ctest 141/143 (the known host pair only) |
| 5 | The launch-order check p4-unit-1 used | done as the substitute (no launch-trace test exists - re-verified): the three arms hold (0 `<<<`, host-side queries only, zero kernel/flag change) |
| 6 | A CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done - build-only re-run rc 0 current; the binary never run (no GPU here) |
| 7 | The HIP syntax check | **missing - deferred to the manager** (report §3/§5, FIX-REPORT B1, the eighth disposition) - verified unrunnable in this worktree first-hand this pass; see B1. The brief's binding rule makes this FIX-FIRST whatever the reason |
| 8 | REPORT-p4-unit-13.md: regions moved, lines, expected conflicts with units 8-13 | done (`3ffa36ffe` + the prose fixes) - contents re-verified against the tree |
| 9 | Named paths, plain commit messages, no attribution lines, no push | done - 0 trailers over the range, no upstream configured |

Item 7 missing -> the verdict is FIX-FIRST (the brief: "Any required item missing or 'deferred' by the coder is
FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given").

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md not in this worktree - no plans/ dir, ref/
carries only the split map; a pure verbatim move of host-side search code touches no SPEC rule's behaviour,
no numerics, no kernel, no engine/spec surface, no spec.lock).

## 4. Findings by severity

**B1 (FIX-FIRST, the ninth round on it): the plan-named HIP syntax check is deferred to the manager.**
Report §3 ("cannot run here - no /opt/rocm on this host") and §5 (the manager-owed list). Verified
unrunnable in this worktree first-hand again: the tool drives ROCm's clang at `<rocm>/llvm/bin/clang++`
(tools/hip_syntax_check.py:94, FileNotFoundError gate at :96-97), `--rocm` defaults to /opt/rocm at :118 with
SAGUARO_HIP_SYNTAX_ROCM/ROCM_PATH both unset (printenv this pass, rc 1), the default glob is `src/*.cu` only
(:66-70) so engines/qfn needs the explicit files, and the second prerequisite `--ggml`
(third_party/llama.cpp, :95/:98-99) is absent (third_party/ carries only beellama.cpp, exllamav3, ggml,
wheels - listed this pass). An in-worktree demo (`TMPDIR=scratch/review9`, `--rocm scratch/review9/rocm-absent`,
the explicit files) fails at the tool's own first gate :97, rc 1, log scratch/review9/hip_demo.log - /opt/rocm
never touched, the tool's tempdir (:100) never reached. There is no code fix for this ground on this branch
(the eight fix dispositions agree); the manager runs the report §5 command
(`python3 tools/hip_syntax_check.py --rocm /opt/rocm engines/qfn/src/exec/split_search.cpp
engines/qfn/src/program/generate.cpp`) and the map's G1 on-card split-plan identity. Per the brief's binding
plan-conformance rule, a deferred required item is FIX-FIRST - this is the review's only ground.

**G1-G4, the manager-owed GPU/HIP list (recorded, none run here):**
- G1: the on-card split-plan identity after R30's move (the map's section 9 G1 for this unit - stage_room's
  `cudaMemGetInfo` read decides placement, so the plan must come out identical on the card).
- G2: the HIP syntax check (B1's command above).
- G3: the Metal/macOS and Windows builds with the new sources, and the `SAGUARO_QFN=ON` parent build.
- G4: G0 on the CUDA/HIP arms - the engine build/link itself (CB1).

**I1 (informational, for the manager to ratify):** the seam vs Q1's two roads (wholesale-move R17 now vs
wait) - neither taken; the map's row 116 assigns R30 to exec/ alone and the "must split" note is caveat (b)'s
about R17 (verified against the map's rows this pass), so the seam is the reading the map supports.

**I2 (informational):** the CPU suite's GPU-gated blind spot - generate.cpp/split_search.cpp are outside the
CPU-only build (the GPU gate, as for units 5/6/12); the stub syntax gate + the CUDA sm_75 build are the moved
TUs' compile evidence.

**I3 (informational):** the branch carries eight prior review records + eight fix dispositions; every branch's
REVIEW-RESULT.md meets at integration as an add/add (seen in every simulation this pass) - an integration
fact, not a unit defect.

**I4 (informational):** the merge simulations re-run at every active branch's CURRENT tip (unit-8 9f3ca0bd4,
unit-9 67d6ad059, unit-10 529851491, unit-11 cffc57256, unit-12 0056e718e - all unchanged since the eighth
review, all sharing base e4bfb933b6): the report's predicted shapes hold - the include-slot keep-both at
generate.cpp:44 for units 8/9/11, unit-10's generate.cpp clean (auto-merge), the ledger's SPLIT_* adjacent-drop
overlap keep-all for unit-12 - plus the REVIEW-RESULT.md add/add; the MOVED dict's append-vs-append
keep-all converges at integration.

**I5 (informational):** the report §1's three getenv readers of `SAGUARO_PREFILL_LEND_PCT` (generate.cpp:9685/
:10758 + split_search.cpp:214) verified first-hand; the per-file+name ledger consequence correct either way.

No new nits: the first review's N1-N3 stand as fixed in `f96a4e8d1` and were spot-checked again against the
tree (the 25 `= [` lambdas in my own base extract vs 21 moved + the 4 accessors, the header's 121 lines, the
6544-7171 anchors, generate.cpp 32,842, the include/state/entry anchors at :44/:6550/:6585-6586, 13
`strata::exec::` references, 0 `<<<`). No correctness bugs found; the feature-OFF path is unchanged
(§1); no locks/threads/stdout surface changed; the generated file (serve/qfn_engine.py) is untouched (no
source+generator question arises).

## 5. Process notes

REVIEW-RESULT.md the only file written and committed (named-path add); no code edited, no GPU binary run, no
engine, no nvidia-smi; no path outside the worktree read, listed or written; relative paths only; no cd, no
git stash, no pkill -f/pgrep -f; the plan's named checks and the house lints run one at a time, CPU-only plus
the plan's build-only CUDA sm_75 target; scratch/review9/ for this review's outputs; no git add -A; no
sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines. tools/review_lint.py
on this file: OK before committing.