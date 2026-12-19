# REPORT-p4-unit-17.md - P4 item 1's seventeenth unit: the map's R16, the stage serve threads (exec/, M12's leaf)

Base: int-14i (saguaro/q1-int-14i, tip 7dba61084 - carries unit 9's merge 3889e3cf4 plus mu-2-mac-drain, nc-n0-9,
slot-alone-speed-14, p3-qe-refusals-reland and crash-paths-audit, per the plan's "Base: int-14i"). The unit,
verbatim from the map: ref/unit-17-section.md; the whole map: ref/REPORT-p4-split-map-3.md (sections 7.1 for the
expected conflicts, 7 for the house conventions). Line numbers are map-3's; the region was re-found at this base by
its first and last statements, as the plan says: generate.cpp 1697-1816 (120 lines) - first statement the
`struct StagePools;` fwd line after the region's doc comment + spin_pause, last the StagePools closing `};`.
(map-3's 1748-1894 is the rel-140b9 coord; the shift is unit 9's obs move plus the int-14i merges. Map-3's range
carries two approximations this unit does not move: drive_pool_stage - the map's R15 contents, which stay - and the
3-line GpuStage comment tail at the range's end, which is R17's; the map's "2 dev lines are comments" are exactly
those tail lines, base 1892/1894 "its own device" / "lives on its device too" - verified by the house grep over
1748-1894 at the base: the unit's own 120 lines carry zero device names.)

## 1. The unit and why

R16, the map's M12 leaf, rank 4: StageServe (the CPU-lane serve thread: pool, vers[], drives[], cores, the worker
threads - start/wake/working/busy/loop/~StageServe) and StagePools (the stages sharing the engine's pool), the
region the map calls "self-contained host thread pools". The map's assessment, re-verified at this base: zero
collisions across all 45 active tips (qwen4-ep-build/card-ep's STAGE_SERVE guards sit in R14/R15, the Drive
structs, not here); "State struct: none beyond the types"; "Device: none"; "Env: none"; "GPU owed: none". The
Drive/SplitDrive they serve stay (R14/R15 - qwen4-ep-build's territory), and drive_pool_stage - the loop's
doorbell server - stays with R15. Makes visible: StageServe/StagePools - main's stage-serve block and
drive_pool_stage consume them through the new header.

## 2. The move (db4c0bf8e)

New files, both trailing-newline clean (unit 9's O1 nit avoided):

- `engines/qfn/include/strata/exec/stage_serve.hpp` (174 lines) - the moved region as `strata::exec`, verbatim
  (section 2's chain below), plus the house move comment and the includes the body needs (verify.hpp, pool.hpp,
  aux_cpus.hpp, stage_cores.hpp, the x86-guarded immintrin.h for _mm_pause, the std headers - each with its use
  named, the batch_stall.hpp/split_search.hpp pattern). The region's `using Clock` gets the header's own
  steady_clock alias (the batch_stall.hpp pattern - generate.cpp keeps its own for the rest of the file).
- `engines/qfn/src/exec/stage_serve.cpp` (9 lines) - the unit's compilation seat: every definition rides the
  header (the types are templates, instantiated in generate.cpp where Drive is complete), so the TU is the
  strata_exec library's source and the Metal seat's source, and carries the unit's comment. No env reads moved
  (the map's "Env: none"), so config/env_reads_allow.txt is untouched - check_env_ban confirms (section 3).

The two design decisions the move forces, both the unit-13 precedent's shape:

1. **Templates over the Drive they serve.** StageServe holds `std::vector<std::unique_ptr<Drive>> drives;` and
   its loop wires `d->d.pool`; Drive is generate.cpp's file-local type and stays (the map: R14/R15 -
   qwen4-ep-build's territory). So `StageServe<Drive>` / `StagePools<Drive>` (template <class Drive>), and
   generate.cpp instantiates them where Drive is complete - the split_search.hpp pattern (Options/GpuStage as
   file-local types carried by reference/callable). The bodies stay verbatim because the parameter is named
   Drive: `drives`, `d->d.pool`, `StagePools<Drive>* group` all read as they did.
2. **The serve_fn seam.** The loop served the doorbells with `&drive_pool_stage` directly
   (`v.batch_serve(&drive_pool_stage, ...)` / `v.serve_external(...)`); drive_pool_stage stays in generate.cpp
   (R15), so the loop now calls the `strata::core::PoolMultiFn serve_fn` member, which main sets to
   `&drive_pool_stage` before `start()` - the same function pointer, bound at the same point of the sequence
   (the loop runs only after start(); no window can be served before main binds it - the serving flag and the
   external server are both set after start() returns, as at the base). Unit 13's "the three callables the search
   reaches through" is the precedent; this is the one callable this move needs.

generate.cpp -116 net (32242 -> 32126 lines), every site:

- the include after the chunk_plan.hpp seat (the map's C1 slot): `#include "strata/exec/stage_serve.hpp"` with
  the unit's comment;
- the dead `struct StageServe;` fwd decl before Drive (base 1539) dropped - Drive::stage now names the header's
  type (section 6's open question 2 records the reading);
- Drive::stage qualified: `strata::exec::StageServe<Drive>* stage = nullptr;` (comment unchanged);
- the 120-line region (base 1697-1816: the SAGUARO_STAGE_SERVE doc comment, spin_pause, the `struct StagePools;`
  fwd line, StageServe, the StagePools doc comment, StagePools) replaced by the 3-line seat comment;
- drive_pool_stage's two type sites qualified (`strata::exec::StagePools<Drive>* g`,
  `for (const strata::exec::StageServe<Drive>* o : g->stages)`);
- main's stage-serve block: five type sites qualified (stage_pools, stsv, make_unique, `StageServe& sv`,
  `StageServe* svp`) and the one `sv->serve_fn = &drive_pool_stage;` line beside the sv-> cores/host_works/tasks
  setup. Drive/SplitDrive/drive_pool/drive_pool_multi/drive_fold/drive_sync/drive_pool_split, the off-list guard
  block and the rest of the setup are untouched; the `stsv[k]->drives[0]` sites (drive_fold/drive_sync at the
  poll sites, own[k] at the wiring) carry no type name and stay verbatim.

Build seats (the map's C3/C4):

- `engines/qfn/CMakeLists.txt`: `add_library(strata_exec STATIC src/exec/stage_serve.cpp)` +
  `target_include_directories(... PUBLIC include ${_strata_gpu_include_directories})` in the GPU gate beside
  strata_mem, and `strata_exec` appended to the strata link line. NOT a CPU-only unit, on the strata_mem
  precedent's exact ground: the moved types' serve loop calls strata::core::Verifier, whose header reaches
  <cuda_runtime.h> (verify.hpp) - the map's "Device: none" holds for the moved code itself (no device call in
  it), but the header dependency is device-typed, so the library joins the GPU gate like strata_mem (unit 12)
  rather than the CPU block like strata_obs (unit 9). The comment in the file says so.
- `engines/qfn/metal/CMakeLists.txt`: `${S}/exec/stage_serve.cpp` seated in SAGUARO_METAL_HOST_SOURCES (the
  host-source list, the unit-8/9/12 seat the map's C4 names; verify.cpp - the same include graph - is already
  there and compiles under metal_compat). Unit 13's branch seated split_search.cpp in the Metal executable's
  list instead; the map's C4 names the host-source list as the six units' shared slot, so that is where this
  unit sits - the manager may converge the two exec/ seats at integration (section 5).
- `tools/gen_region_map.py`: MOVED gains R16 -> the header (appended after R21, the keep-all convention the
  unit-9 review's O2 named; unit 13's R30 landed elsewhere in the dict - auto-merge or adjacent keep-all).

The verbatim chain (scratch/u17/verify_move.py, the unit-13 move_u13.py pattern): the script extracts the base
region from git (HEAD's generate.cpp 1697-1816), asserts its first/last/fwd lines, applies the 7 disclosed
rewrite pairs - (1) `struct StagePools;`/`struct StageServe {` -> the template fwd line + `template <class
Drive>`; (2) the serve_fn member inserted after the drives line; (3) `StagePools* group` ->
`StagePools<Drive>* group`; (4-5) the two `&drive_pool_stage` -> `serve_fn` call sites; (6)
`struct StagePools {` -> `template <class Drive>` + the line; (7) `std::vector<StageServe*>` ->
`std::vector<StageServe<Drive>*>` - and diffs the result against the header's region: zero differences. Every
line of the move is either verbatim or one of those 7 pairs.

## 3. Tests (CPU only, the plan's named checks, one at a time)

Comparison basis, as int-14i's: the suites were not re-run at base in this worktree; REPORT-int-14i.md's
figures plus the plan's known-failure list are the comparison. Hosts suites run with the GPU hidden
(CUDA_VISIBLE_DEVICES=), temp under scratch/ (TMPDIR="$PWD/scratch/tmp" - the shell-expanded in-worktree path;
a relative TMPDIR breaks the tests' temp_directory_path, hit once and fixed), the Python suites on the house
venv's /opt/llm/saguaro/.venv/bin/python.

- The verbatim chain: OK (section 2).
- The CPU build: `cmake -S engines/qfn -B scratch/build-qfn -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=third_party/llama.cpp`
  (cache verified: CUDA OFF, HIP OFF, tests ON, conversation tests ON - int-14i's qfn configuration), then
  `ninja -j 40`: rc 0, 466/466 targets (int-14i's count), zero warnings. (The ggml checkout: third_party/llama.cpp
  was absent in this worktree; it was fetched by the repo's own setup.get_llama_cpp() - the house flow int-14i
  documents - 8.4 MB zip, gitignored, inside the worktree; SAGUARO_GGML_DIR passed CWD-relative because CMake
  absolutizes relative PATH cache entries against the configure CWD.)
- The qfn ctest (scratch/build-qfn): 180 tests - 174 passed, 4 skipped (expert_multi_test, native_hadamard_test,
  tq_cpu_parity, tq_cpu_parity_avx2 - this Ivy Bridge host has no AVX-512, the same four as the base), 2 failed =
  the known host-NUMA pair one for one: pool_tasks_test (Timeout) + pool_cores_test (Failed) - the host has 2 NUMA
  nodes and the tests assume a single-node topology. int-14i: the same 180/174/4/2. session_dir_test passed (no
  flake this run). 261 s.
- The serve suite (`python -m unittest discover -s serve -t .`, venv python): 2458 tests, OK (skipped=24) -
  int-14i's figures one for one. 1553 s.
- The tools suite (`python tools/run_tests.py`, venv python): 3758 tests - 3715 ok, 40 skipped, 3 failed = the
  known base set one for one: test_rename_upstream RealTree x2 + test_repo_tidy (the tracked REPORT-* task files -
  this unit's report will add one more to that known failure's count, the int-14i F5 class). The 40-vs-51 skip
  count is the documented environment difference (int-14i's REVIEW-RESULT F4: "the tools skip count 40 vs the
  report's 51 (environment)"). 1193 s.
- The CUDA sm_75 build of the touched files (build-only, never run):
  `cmake -S engines/qfn -B scratch/build-cu75 -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_BUILD_TESTS=OFF -DSAGUARO_GGML_DIR=third_party/llama.cpp` (cache verified: nvcc 13.1 V13.1.115, arch
  75, CUDA ON, HIP OFF, tests OFF), then `ninja -j 40`: rc 0, 440 targets. Zero warnings from the new files
  (stage_serve.cpp / stage_serve.hpp) and from the moved region; the one generate.cpp warning is the pre-existing
  -Waddress at 19306 (`why == "no VRAM for its YaRN RoPE rows"`) - base 19423, identical text, outside every
  hunk. Artifacts: libstrata_exec.a 1,020 bytes (the seat TU), saguaro-qfn 117,566,040 bytes -
  both listed, never run. The kernel-file warnings in the log (s2_gemv/gdn/gr/shared_expert/ple/native_qsa/
  verify_kernels #177-D/#20199-D, layer.cpp, expert_source.hpp #611-D, conversation_file.cpp) are pre-existing at
  the base, in files this unit does not touch.
- The house lints (tool checks, not test modules - the unit-13 precedent): check_env_ban rc 0 (3125 reads, 2272
  pairs - unchanged from the base: no env reads moved); gen_env_switch_table --check rc 0; check_hip_compat rc 0;
  gen_region_map --check rc 0 - R16 resolves in its new home (def@64 range 64-158, moved:
  engines/qfn/include/strata/exec/stage_serve.hpp), every other anchor as at the base. (The tool's --file form
  reports the MOVED regions MISSING - a pre-existing quirk: the MOVED fallback is gated on path == DEFAULT_FILE,
  so a relative --file path disables it for all 13 moved regions, R04 included; the house invocation is the
  default, which passes.)
- check_non_linux rc 0 - "33 of 33 source(s) checked" (phase 1's platform/+core/ set - unchanged by an exec/
  file) with the tool's own two documented SKIPs (kernels/cpu/pool.cpp, program/generate.cpp - the same two as
  int-14i); phase 2's full host set - 53 sources, src/exec/stage_serve.cpp included (the parse re-verified by
  calling host_sources_full() directly) - compiles in the Mac-approximation world (-U__linux__, -O2,
  metal_compat's headers), so the new Metal seat is verified as far as this box can pose it. The real macOS
  build stays on the manager's standing list.
- The launch-order substitute: nothing to arm - the moved region carries no CUDA surface at all (the house grep
  over the region: zero hits; no <<<, no device call, no kernel launch), so there is no launch-order or
  placement question the move could change. The map's "GPU owed: none" holds for the code.
- No engine run, no GPU binary, no nvidia-smi, no card time.

## 4. GPU/toolchain work owed to the manager (listed, not run)

- The plan's HIP syntax check (PLAN-p4-unit-17.md's named command, line 12: tools/hip_syntax_check.py with the
  plan's --rocm/--ggml tree paths, --arch gfx1201, -j 16) - owed, and the reason is the run's binding rule, not
  the tree: the two toolchain trees live outside this worktree, and this run may not type or read any path
  outside it (the plan itself notes "the toolchain is on mangonel"; this host is mangonel, but the worktree-only
  rule binds the agent, and the tool would read both trees). The tool's default glob covers REPO/src/*.cu only
  (hip_syntax_check.py:66-70), so engines/qfn needs the explicit files:
  `tools/hip_syntax_check.py <the plan's --rocm/--ggml args> engines/qfn/src/exec/stage_serve.cpp
  engines/qfn/src/program/generate.cpp`. This is a deferred required item in the unit-13 review's FIX-FIRST
  class - the manager runs it; there is no code fix for it on this branch (the unit-13 dispositions agree).
- The CUDA sm_75 build was run here (build-only, section 3) - the manager's from-scratch re-run, if wanted, is
  the same configure; the artifacts were never run and the sm_75 binaries carry no SAGUARO_STAGE_SERVE runtime
  check from this unit (the feature is opt-in and its on-card A/B is standing work, not this unit's).
- The Metal runtime: the seat compiles in check_non_linux's Mac-approximation world; the real macOS build
  (qfn-metal CI) stays owed, as it has since unit 8.
- The standing lists are unchanged: unit 13's G1 (the on-card split-plan identity), unit 9's HIP/Metal/Windows/
  SAGUARO_QFN=ON list, the 13 CONFLICT branches' merge decisions, the device-heavy successors' card gates.

## 5. Expected conflicts per active branch (the map's 7.1 convergence class)

All six units touch disjoint regions; everything below is the keep-both/keep-all convergence the unit-8/9/11/12/13
reviews characterized, except C6 (not this unit's):

- C1 generate.cpp's include slot: one line added after the chunk_plan.hpp seat - keep-both with units 13-19's
  lines (the unit-8/9/11 pattern; unit 13's branch seated its include after group_policy.hpp on its own base -
  the integration converges the block).
- C2 tools/gen_region_map.py's MOVED dict: R16 appended after R21 - keep-all (the unit-7/8 append precedent;
  unit 13's R30 sits between R12 and R31 on its branch - auto-merge or adjacent keep-all, the int-14g/int-14h
  convergence the unit-9 review's O2 named).
- C3 engines/qfn/CMakeLists.txt: the strata_exec add_library block (in the GPU gate beside strata_mem - the
  strata_mem precedent's seat, not the CPU block's) + the strata link line (strata_exec appended after
  strata_mem) - keep-both with unit 13's split_search.cpp source line (the strata target's list, inside the
  gate) and units 14-19's libraries. At integration the manager may fold split_search.cpp into strata_exec
  (both are exec/'s); this unit does not presume it - unit 13's branch shape stands as it is.
- C4 engines/qfn/metal/CMakeLists.txt: the host-source list line (the unit-8/9/12 seat C4 names) - one line,
  same slot, keep-both.
- q1-qwen4-ep-build / q1-card-ep: their STAGE_SERVE guards sit in R14/R15 (the Drive structs) and the off-list
  guard block (base 19488-19498) - adjacent lines to Drive::stage's qualification and the serve_fn line, not
  the same lines; their `sv->drives.push_back(std::move(d));` and the poll/own sites are verbatim in this move,
  so their branch's edits there merge clean. Keep-both at worst.
- C5 (the env ledger): does not engage - the region has no env reads ("Env: none"); SAGUARO_STAGE_SERVE's read
  stays in main's stage-serve block (base 19469), allowlisted as at the base. check_env_ban rc 0 unchanged.
- C6 (unit 15/16's adm_parse seam): not this unit's.

## 6. Open questions, deviations

1. **The template-over-Drive design vs the map's "self-contained" phrasing.** The map says "State struct: none
   beyond the types - self-contained host thread pools", but StageServe holds `vector<unique_ptr<Drive>>` and
   its loop reaches drive_pool_stage - both file-local in generate.cpp and both staying (R14/R15). A pure
   verbatim move without a seam is not compilable; the template parameter + the one serve_fn member are the
   minimum mechanical resolution (unit 13's callable precedent), and "none beyond the types" holds in the sense
   that no new state struct was added - the types themselves carry the seam. Flagged for the manager's review;
   the alternative shapes (raw-pointer drives with ownership moved to main, or out-of-line bodies behind a
   device-free header) were rejected as larger changes to main() and less verbatim bodies.
2. **The unit's "the StageServe fwd decl" reading.** The region's own fwd line is `struct StagePools;` (the
   group member's type) - it moved as the template fwd decl. The separate `struct StageServe;` at base 1539
   (R14's territory, before Drive) became dead once Drive::stage names the header's type, and was dropped with
   that qualification - R14's contents line lists it, so the manager may want it kept for R14's sake; it is
   dead code either way (nothing between 1539 and the include references the bare name).
3. **strata_exec is GPU-gated, not a CPU-build library.** The moved code is host-only, but its header
   dependency (verify.hpp -> <cuda_runtime.h>) is device-typed - the strata_mem precedent (unit 12) is explicit
   on exactly this case ("NOT a CPU-only unit ... so it joins the GPU gate"). Consequence, disclosed as unit
   9's O4 was: no CPU test executable links strata_exec (the strata_obs/strata_platform pattern); the on-card
   exercise of SAGUARO_STAGE_SERVE stays owed (standing).
4. **The serve_fn binding point.** main binds serve_fn before start() inside the per-stage loop; a future
   reader might ask why it is not a start() argument - the member keeps start()'s signature verbatim and the
   binding visible beside the other sv-> setup. Behaviour is identical either way (the loop runs after start()).
5. **third_party/llama.cpp** was fetched by the repo's own setup.get_llama_cpp() for the builds' ggml (the
   house flow int-14i documents; gitignored, inside the worktree, 8.4 MB). SAGUARO_GGML_DIR had to be passed
   CWD-relative: CMake absolutizes relative PATH cache entries against the configure CWD (the first attempt,
   "../../third_party/llama.cpp", absolutized to a path above the worktree and failed configure - reconfigured
   as "third_party/llama.cpp", rc 0).
6. **The HIP syntax check is manager-owed** (section 4) - the run's worktree-only rule forbids the plan's
   two toolchain paths; in the unit-13 review's FIX-FIRST class as a deferred required item, with no code fix
   available on this branch.

## 7. Rules checked

- CPU-only: no GPU binary, no engine run, no nvidia-smi, no card time. The CUDA sm_75 build is build-only; its
  artifacts (libstrata_exec.a, saguaro-qfn) are listed and never run.
- Stayed in the worktree: every artifact is under scratch/ (scratch/u17/ - the extract, the verify script, the
  build/test logs) or is this report; no path outside it read, listed or written; relative paths only (the one
  absolute path typed is the sanctioned venv's python; TMPDIR's absolute form is the shell's $PWD expansion of
  an in-worktree path, after a relative TMPDIR broke the tests' temp_directory_path).
- No cd / cd .., no git stash, no pkill -f / pgrep -f, no sub-agents, no push, no questions asked (unattended).
- Named paths for git add (the six files of the move; this report force-added past the shared .git/info/exclude
  that names REPORT-*.md, the house pattern the plan says); never git add -A. Plain commit messages, no
  Co-Authored-By / Claude-Session / Assisted-by lines.
- serve/qfn_engine.py untouched: no serve/ code was edited, so the generated-file rule does not engage (the
  int-14i review's finding: qfn_engine.py self-declares its source; engines/qfn/serve/ and
  tools/saguaro/extract_qfn_engine.py have no referent here).
- One unit per commit; the move separate from any change: db4c0bf8e carries the move plus its 7 mechanical
  rewrite pairs and nothing else - no behaviour change, no test change, no ledger change.
- The plan's named test modules - the qfn ctest, the serve suite, the tools suite - were run, one at a time;
  the house lints (check_env_ban, gen_env_switch_table, check_hip_compat, gen_region_map, check_non_linux) are
  tool checks, not test modules (the unit-13 precedent), and each is listed with its rc above.