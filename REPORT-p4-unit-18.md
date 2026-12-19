# REPORT-p4-unit-18.md - P4 item 1, the QFN main() split: unit 18 (R59, the YaRN K/V rows)

Base: 7dba61084 (`saguaro/q1-int-14i`'s tip - the plan's int-14i base, which carries unit 9 and map-3's open question
3, the manager's pick), branch `saguaro/q1-p4-unit-18`. One commit for the move (481185aa1), one for this report.

## 1. What the unit is, and what moved

The map's R59 (`ref/unit-18-section.md`, `ref/REPORT-p4-split-map-3.md` sections 4 and 7.2): generate.cpp's
`SAGUARO_YARN_ELASTIC` block - a conversation's RoPE level. It starts at the level its prompt needs; one at plain is
moved once, before a prompt past `yarn_thr` is read or before its reply's window that would write past it (`yarn_move`:
its K/V re-rotated, its checkpoints' spare rescaled) and stays at YaRN. Destination per the map: `strata::conv`, the
plan's `engines/qfn/src/conv/`, beside unit 10's `conv/checkpoint.hpp`. M17's gate (p3-grow-path) is merged, so the
deferral is lifted.

**What moved: `yarn_move`, with its nested `scale` lambda** - the piece that re-rotates every stage session's QsaStates
(and the drafter's) from plain RoPE to YaRN and rescales each moved checkpoint's spare by `qsa_rope_yarn_spare_scale()`.
It is the region's one lambda whose captures are all nameable outside generate.cpp, and the one the map's own
"Consumes" line names (`strata::core`'s `qsa_rope_*` + unit 10's `ConvCheckpoint`).

- `engines/qfn/src/conv/yarn.hpp` (new, 106 lines, header-only on unit 10's pattern): `namespace strata::conv`;
  `YarnState { const strata::core::ModelGeometry& g; const int64_t& yarn_thr; }` - the two main() locals the `[&]`
  captured, held by reference (the unit-5/6/7/12 pattern); `inline bool yarn_move(const YarnState&, ...)` with the
  moved body; and the region's two-line doc comment. Its `using Clock = std::chrono::steady_clock;` is unit 9's shape
  in `strata/obs/batch_stall.hpp:38`, so the body's `Clock::now()` reads are the same steady_clock's.
- `engines/qfn/src/program/generate.cpp` (+18/-48): the include beside unit 10's (line 254, same seat, same
  CUDA-typed reasoning), the lambda replaced by `const strata::conv::YarnState yarn_state{g, yarn_thr};` where it
  stood (now 19338-19343), and the **five call sites qualified** with `strata::conv::yarn_move(yarn_state, ...)`:
  `slot_yarn`'s (base 19411), the two admission ones (23181, 24006) and the two solo ones (28946, 28965). No other
  call site exists (a whole-tree grep for `yarn_move` finds, besides the two files, only the maps' R59 rows and this
  report).
- generate.cpp 32,242 -> 32,212 lines. No CMakeLists change and no Metal file-list change: the header is CUDA-typed
  through unit 10's `ConvCheckpoint` (`checkpoint.hpp` reaches `<cuda_runtime.h>`), so it is compiled only where
  generate.cpp is - the CUDA and HIP `strata` builds behind the engine's compat guards and the Metal build under
  `metal_compat`. That is unit 10's own reasoning (`src/conv/checkpoint.hpp:25-28`) and int-14i's 3fb394dc5 recorded
  it for the same reason ("conv/checkpoint.hpp is header-only, so neither needs a seat"). So the map's C3 and C4 do
  not engage for this unit.

## 2. The region, re-found at this base

The plan's rule: re-find the region by its first and last statements. Map-3's cut is R59 = 19423-19557 (135 lines) at
`ba4dc3f9b`; here the same cut is **19322-19456 (135 lines)** - first statement `auto yarn_fit = [&]` (19322), last
`};` closing `slot_yarn` (19456), `auto stage_verifier` the next line (19457). The four-line `// ---- SAGUARO_YARN_ELASTIC`
comment block sits just above the cut (19318-19321) and stayed. Contents, with their base line numbers:

| lambda | base lines | moved? | why / why not |
|---|---|---|---|
| `yarn_fit` | 19322-19337 | no | captures `gv`, a `std::vector<Give>` - `struct Give` is declared **in main()** (17034), the give-way's per-card row (the map's R54, which the map says stays in main until M15) |
| `yarn_move` (+ nested `scale`) | 19339-19374 | **yes** | captures only `g` and `yarn_thr` - both plain main() locals of library types (`ModelGeometry`, `int64_t`) |
| `yarn_trim` | 19376-19382 | no | captures `stages`, a `std::vector<std::unique_ptr<GpuStage>>` - `struct GpuStage` (1856) sits in generate.cpp's **anonymous namespace**, so no header outside the file can name it (the map's R17, open question 1) |
| `slot_yarn` | 19386-19456 | no | captures `bs` (`std::vector<BSlot>`, `struct BSlot` declared in main() at 16519 - the map's R51, "the big barrier") and `grow_waits` (`std::vector<GrowWait>`, `struct GrowWait` in main() at 19060); it also calls main()'s `slot_end` (19072) and `elastic_idle` (18486) closures, and holds the region's only env read (`SAGUARO_TEST_YARN_REFUSE`, 19389) |

The map's R59 row and unit-18 section list `yarn_fit`, `yarn_move`, `scale`, `slot_yarn` and a state struct holding
`eslot_dev`, `fresh_room/give/gv/give_on`, "the stages' sessions" and "the drafter's QsaState source". Two of those
named captures - `gv` and the stages' sessions - are exactly the two that cannot be referenced from outside
generate.cpp, and the list omits `bs` / `grow_waits` / `slot_end` / `elastic_idle`, which `slot_yarn` needs on top.
Moving any of the three remaining lambdas would drag R17, R51 or R54 into this unit, against the map's one-unit-per-
commit rule and the plan's "the move separate from any change". So this unit moves the slice that is free and reports
the rest as an open item (section 7), not as a parked one.

(Every line number in this section is the base's, 7dba61084; section 1's are the post-move file's.)

## 3. Verbatim proof

Programmatic (`scratch/p4u18/verbatim.py`, re-run twice, rc 0 both times): the 36 moved lines (base 19339-19374) and
the moved function's 36 lines are **identical modulo leading whitespace** - no trailing-whitespace difference on
either side - after exactly three rewrites, each occurring once:

| base | src/conv/yarn.hpp |
|---|---|
| `strata::core::qsa_shapes(g)` | `strata::core::qsa_shapes(st.g)` |
| `(size_t) g.idx_key_dim, R = (size_t) g.n_rot` | `(size_t) st.g.idx_key_dim, R = (size_t) st.g.n_rot` |
| `(long long) yarn_thr` | `(long long) st.yarn_thr` |

Plus the two signature/closing rewrites the move forces: `auto yarn_move = [&](...) -> bool {` ->
`inline bool yarn_move(const YarnState& st, ...)` (the state first, then the same seven parameters, same defaults,
same return), and the closing `};` -> `}`. Nothing else in the body differs: the `sts` build, the `qsa_rope_move` call
and its error string, `u->rope_level = 1`, the nested `scale` (byte for byte, including its `[&]` capture of
`k`/`D`/`R`), the checkpoint walk, and the elapsed-time `std::fprintf` (same format string, same argument order).

## 4. Checks run and their results

All CPU-only, one at a time, GPU hidden with `CUDA_VISIBLE_DEVICES=`, temp under `scratch/p4u18/`, the Python suites
on the house venv's `/opt/llm/saguaro/.venv/bin/python`.

| check | command | result |
|---|---|---|
| generate.cpp compiles clean (the moved TU) | `g++ -std=c++20 -fsyntax-only -DSTRATA_VERSION='"1.4.0-beta.9"'` over `-I scratch/p4u18/stub -I engines/qfn/include -I engines/qfn/metal/include -I runtime/{mem,conv,artifact,exec,platform,sched,sample}/include -I src -I include` | **rc 0, zero output** - the stub is a copy of `engines/qfn/metal/include/metal_compat/cuda_runtime.h` (the header the tree's own Metal build compiles generate.cpp with) plus the `CUDART_VERSION 12060` define the fake stub `src/gpu/fake/compat/cuda_runtime.h` carries; p4-unit-1/2/3/4/5's method. This is the only check that compiles the new header: the header is CUDA-typed, so the CPU build does not reach it - the same gap unit 10's `checkpoint.hpp` has (unit 9's review nit O4) |
| region map | `python3 tools/gen_region_map.py --check` | **rc 0** - R59's anchor `yarn_fit` still resolves in generate.cpp (`def@19323`), so the MOVED dict needs **no R59 entry** (the R20 precedent's shape); the map's C2 does not engage. (Note: passing `--file` with a *relative* path defeats the MOVED lookup - `path == DEFAULT_FILE` compares against an absolute `ROOT / ...` - so 12 anchors read MISSING; the default invocation is the one that means anything) |
| env ban | `python3 tools/check_env_ban.py` | **rc 0** - "3125 reads, all in the allowlist (2272 pairs)", the same figures int-14i recorded after a11be26d4: **no env read moved**, so `config/env_reads_allow.txt` and `tools/test_repeatable_switches.py`'s NEUTRAL entry for `SAGUARO_TEST_YARN_REFUSE` (line 713) are untouched and stay valid - the read is still in `engines/qfn/src/program/generate.cpp`, under `src/`, which is what the test scans (int-14i's 664148e76 lesson does not apply) |
| CPU configure | `cmake -S engines/qfn -B scratch/build-qfn -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON` | **rc 0**; cache verified `SAGUARO_ENABLE_CUDA=OFF`, `SAGUARO_ENABLE_HIP=OFF`; ggml 0.24.0 at 3cf03257f |
| CPU build | `cmake --build scratch/build-qfn -j 32` | **rc 0**, 190 built targets, **zero warnings, zero errors** (scratch/p4u18/build_qfn.log) |
| **qfn ctest** | `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-qfn -j 8` | **180 tests: 174 passed, 4 skipped, 2 failed** - the 2 are the known host-NUMA pair one for one (pool_tasks_test #150 Timeout, pool_cores_test #167 Failed; this host has 2 NUMA nodes and the tests assume one), the 4 skips the known GPU/AVX-512 set (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2). One for one with int-14i's engines/qfn run (174 passed + 4 skipped) |
| **serve suite** | `CUDA_VISIBLE_DEVICES= .../bin/python -m unittest discover -s serve -t .` | **2458 tests, OK (skipped=24)** - one for one with int-14i's 2458 OK skipped=24 |
| **tools suite** | `CUDA_VISIBLE_DEVICES= .../bin/python tools/run_tests.py` | **3758 tests - 3704 ok, 51 skipped, 3 failed**, the known base set one for one: `test_rename_upstream.RealTree` x2 + `test_repo_tidy.test_no_task_files_tracked` (26 tracked task files at base - 25 REPORT-* plus this branch's PLAN-p4-unit-18.md; this report makes 27, and the merge drops them - int-14i's F5 pattern). The suite's own printed `FAIL:` lines inside the tuning-table driver's output are fixture text, not test failures |

The three named suites match the base exactly - no new failure, no new skip, no test added, changed or weakened, no
assertion touched, no test turned answered -> refused. The generated-file rule does not engage: `serve/qfn_engine.py`,
`engines/qfn/serve/server.py`, `tools/saguaro/extract_qfn_engine.py`, `wire/` and `tuning/` all have 0-line diffs.

## 5. GPU work left to the manager (listed, not run)

Nothing here ran a GPU, an engine or `nvidia-smi`; the three suites above are CPU-only with the cards hidden.

1. **The CUDA sm_75 build of the touched files** - the plan names it with `-DCMAKE_CUDA_COMPILER=` and the nvcc under
   `/usr/local/cuda-13.1/bin`. Not run: that toolchain path lies outside this worktree and this run is confined to it
   (the standing rule that killed the same check in map-3's own section 10: "the agents have no nvcc on PATH"). The
   touched files are `engines/qfn/src/conv/yarn.hpp` (header-only - it rides the `strata` target's existing compile,
   no new translation unit) and `engines/qfn/src/program/generate.cpp`. The CPU-side substitute (the
   `g++ -fsyntax-only` run above, which compiles generate.cpp and instantiates `yarn_move` at all five call sites) is
   rc 0.
2. **The HIP syntax check** - the plan names `python3 tools/hip_syntax_check.py` with `--rocm` and `--ggml` pointed at
   the two toolchain checkouts under `/data/llm/toolchains/`, `--arch gfx1201 -j 16`. Not run: both toolchain paths
   lie outside this worktree. (Map-3 records the same check as unrunnable at its base for the same reason, and unit
   9/13's reviews both carry it as a standing FIX-FIRST for the manager.)
3. **The on-card G0** - placement/behaviour identity of the moved `yarn_move` on CUDA and HIP after the move (the
   unit-13 pattern). The move is a pure relocation of host-side control flow over library calls (`qsa_rope_move`,
   `qsa_rope_yarn_spare_scale`, `qsa_shapes`) with no kernel launch and no new CUDA/HIP surface, so the risk is low,
   but the card gate is the manager's.
4. **Metal/macOS and Windows clang-cl** for the `strata` target that now compiles `src/conv/yarn.hpp` - unchanged
   from unit 10's list (the header adds no source file, so no build-system change to verify).

## 6. Rules checked / constraints honoured

- One unit, one commit for the move (481185aa1: `engines/qfn/src/conv/yarn.hpp` + `engines/qfn/src/program/generate.cpp`);
  this report is the second. (The move commit was amended once, before any push, for a comment-only rewording of the
  header's verbatim note - no code change, and the syntax check was re-run rc 0 after it.) The move carries no
  behaviour change: the body is verbatim (section 3), the state struct holds main()'s locals by reference (the map's
  rule), the namespace is the map's (`strata::conv`), and the region's env read did not move, so C5's ".cpp under
  src/" rule is vacuous here.
- Stayed inside the worktree: every artifact is under `scratch/p4u18/` or is this report; no path outside it read,
  listed or written (the only absolute path typed is the sanctioned venv's python). Relative paths only; no `cd`, no
  `cd ..`; no `git stash`; no `pkill -f`/`pgrep -f`; no sub-agents; no push.
- `git add` named the two changed files (never `git add -A`); this report is force-added past the shared
  `.git/info/exclude` entry that names `REPORT-p4-unit-18.md` (confirmed with `git check-ignore -v`), the house
  pattern. No `Co-Authored-By` / `Claude-Session` / `Assisted-by` lines; plain commit messages.
- `serve/qfn_engine.py` untouched (no generated file in the diff, so `tools/saguaro/extract_qfn_engine.py` is not
  owed). The plan names no test module beyond the three suites; each was run once, one at a time.
- Unattended: no question asked, no permission sought.

## 7. Open questions

1. **R59's remainder is blocked by three later units, not by collisions.** The map ranks unit 18 "collisions: zero,
   rank 5" and scopes it to R59; in fact `yarn_fit` / `yarn_trim` / `slot_yarn` cannot leave generate.cpp until
   **R17** (`GpuStage`, the map's open question 1 - move it wholesale or split it in 4.2), **R51** (`BSlot`, "the big
   barrier", a split that is a change not a move) and **R54** (`Give`, the give-way, "stays in main until M15") land,
   or until their types get headers of their own. Whoever picks up R59's rest should start there, not at R59.
   (The three blockers are *type* blockers, not merge conflicts: none of R17/R51/R54's regions is touched by this
   unit, and this unit's diff is 124 insertions / 48 deletions in two files.)
2. **`yarn_trim` is not in either map's R59 contents list**, though it sits inside the region's cut (the first map's
   R59 was 101 lines, 18772-18872 at `docs/dev/P4-SPLIT-MAP.md:231`, and grew to 135 with `yarn_trim` and the
   give-way growth since). Decide when the remainder moves whether it belongs to R59 (it is YaRN machinery, and it is
   geographically inside) or to a neighbour - it reads `yarn_rows`, `ss`, `stages` and `bslot_ss`, so it fits the
   `YarnState` shape this unit started.
3. **The map's C2/C3/C4/C5 all fail to engage for this unit** (no MOVED entry, no add_library block, no Metal seat,
   no env-ledger movement), because the slice that could move is header-only and carries no env read. That is a
   smaller merge surface than the map's "six appended entries" expected - worth recording so the integration does
   not go looking for conflicts that are not there.
4. **mp5-metal-yarn (the map's CONFLICT flag) - re-verify still owed, but it does not bear here.** The moved text
   carries no `SAGUARO_GPU_METAL` guard and no `metal_compat` name, and the map already scopes that branch's YaRN
   work to the Metal rotation table + a shared header + R46's `adapt()`, not `slot_yarn`. Not re-verified against
   that branch's current tip in this run (tips move); the merge-time re-verify is the manager's.
5. **The new header has no CPU-compiled TU of its own** (unit 10's `checkpoint.hpp` has the same gap, and unit 9's
   review logged it as nit O4 for `strata_obs`): on a CPU-only build nothing compiles `src/conv/yarn.hpp`, so its
   only compile evidence is the `g++ -fsyntax-only` run in section 4. If the manager wants a CPU-side seat, the
   alternative is a `src/conv/yarn.cpp` + the C3/C4 seats the map predicted - a build-system change this unit did
   not make, on unit 10's precedent.