# REPORT-g3-baseline-tag-build

The gate's `--g3-baseline <tag>` form failed to build on the Mac (`ninja: unknown target 'saguaro-qfn'`); the
folder form worked.  Base: `saguaro/q1-int-14q` (ca9a857fb).  Branch: `saguaro/q1-g3-baseline-tag-build`.
Two commits, plain messages, no attribution lines (the two fixes; this report is committed separately).  Nothing
outside the worktree was read, listed or written;
no GPU, no engine, no `nvidia-smi` (the one sanctioned exception is the HIP syntax check's read of the
toolchain trees, run exactly as the task names it).

## 1. What was wrong

`--g3-baseline <tag>` drives `tools/gate/run.py --gate G3` -> `tools/gate/g3.py` (run mode) ->
`tools/maya_golden.py`'s `bench_command` -> `saguaro.py --bench --compare <tag>` -> `bench_compare` ->
`MB.other_root(spec, ROOT, exe, say, "saguaro-qfn", build_dir=bench_build_dir(cfg))`
(tools/maya_bench.py:1451).  `other_root` checks the tag out in `.bench-builds/<commit>` and builds the old
tree's engine with THIS build's CMake settings, picking (a) which build folder / CMake project to configure and
(b) which target to ask it for.  Two faults, both Mac-only in effect:

- **The folder pick** (`bench_build_dir`, saguaro.py:8328) returned the folder ONE ABOVE the exe whenever that
  folder held a `CMakeCache.txt` - the rule for the Linux top-project layout (`<build>/qfn` holds the engine,
  `<build>` the cache).  On a Mac the QFN engine is built by `engines/qfn/metal`'s OWN CMake project into
  `build-metal/qfn` (the exe's own folder holds that project's cache), while `build-metal/` itself may carry a
  DIFFERENT project's cache - `maya-metal`'s, the top project with `MAYA_ENABLE_METAL`.  When it did,
  `bench_build_dir` handed `other_root` `build-metal`, `other_root` read the TOP cache (home = the checkout's
  top, so no `engines/qfn` remap), configured the baseline's TOP project and asked it for `saguaro-qfn` - and
  no version's top project has a `saguaro-qfn` target on Metal (its `add_custom_target(saguaro-qfn ...)` lives
  only under the CUDA and HIP branches, CMakeLists.txt:3532/3556 here, v1.3.13's :2839/:2873).  Hence
  `ninja: unknown target 'saguaro-qfn'`.  The folder form worked because `other_root` returns a Saguaro folder
  as-is (its engines already built) and never configures anything.

- **The target was hardcoded.**  `other_root` remapped the engines/qfn family's target to `strata` by name
  (the old line 1464).  That is right for every 1.2.x-1.4 - `engines/qfn` and `engines/qfn/metal` both declare
  `add_executable(strata ...)` + `set_target_properties(strata PROPERTIES OUTPUT_NAME saguaro-qfn)` (verified
  at v1.3.4 / v1.3.9 / v1.3.13 and at HEAD) - but the plan's rule is that the tag form use the BASELINE
  version's own build entry / target name, not 1.4's.  A baseline that names the target differently would have
  failed `unknown target` the same way.

How the tag form builds the old tree, per host kind (the plan's ask):

| host | candidate's QFN build | other_root must configure (baseline) | target |
|---|---|---|---|
| Linux CUDA | top project, `add_subdirectory(engines/qfn)` into `<build>/qfn`, one cache at `<build>` | the baseline's TOP project (its `saguaro-qfn` custom target; v1.3.x builds it as the `qfn_engine` ExternalProject) | `saguaro-qfn` |
| Linux HIP | same, `<build-hip>` | the baseline's TOP project (HIP branch) | `saguaro-qfn` |
| Mac (Metal) | `engines/qfn/metal`'s own project into `build-metal/qfn`, cache in the exe's own folder | the baseline's `engines/qfn/metal` project - its own Metal CMake entry | read from the baseline's CMakeLists (`strata` in every 1.2.x-1.4) |
| standalone engines/qfn (P40) | `tools/qfn/build.sh` into `build-p40`, cache in the exe's own folder | the baseline's `engines/qfn` project | read from the baseline's CMakeLists (`strata`) |

## 2. What changed

### 2.1 The tag-form build (commit 2fcc4912b)

- **saguaro.py:8328 `bench_build_dir`** - for a qfn config it now returns None (the exe's own folder) whenever
  the EXE'S OWN folder holds the `CMakeCache.txt`, and only falls back to the folder above when it does not.
  The cache's presence is what says which project built THIS engine: the Mac's `build-metal/qfn` (metal project)
  and the P40's `build-p40` (standalone engines/qfn) both hold their own cache, so both get None; the Linux top
  layout (`<build>/qfn` has no cache under `add_subdirectory`, `<build>` does) still gets `<build>`.  Docstring
  rewritten to say so, naming the Mac failure.

- **tools/maya_bench.py:1416 `cmake_target_for_program`** (new) - reads a checkout's `CMakeLists.txt` and
  returns the target whose `OUTPUT_NAME` is the program's name (`saguaro-qfn`), or the executable named after
  the program outright (`add_executable(saguaro-qfn ...)`); None when the file names no such target (or is
  unreadable).  The block parse is deliberately shallow - a property value with a `)` would end the block early
  and cost a false negative (the caller's fallback), never a wrong answer.

- **tools/maya_bench.py:1499 `other_root`** - the engines/qfn remap now reads the target from the CHECKED-OUT
  tree's own CMakeLists: `cmake_target_for_program(wt / rel / "CMakeLists.txt", "saguaro-qfn") or "strata"`.
  The fallback keeps today's behaviour for a tree whose CMakeLists cannot be read.  `other_root`'s docstring
  records the Mac case.

Linux CUDA / HIP and the P40 standalone path are unchanged by construction (their cache homes are the top /
engines/qfn, and the read returns `strata` exactly where the hardcode did); the Mac now reaches the metal
project with the baseline's own target.

### 2.2 layer_pause.sh under bash 3.2 (commit 254d5e549)

- **tools/card_tests/layer_pause.sh** - the PYTHON pick that was on line 61, the line that did not parse under
  macOS bash 3.2.57: a brace group `{ echo "$p"; break; }` inside a `$( )` inside a `${PYTHON:-...}` default.
  It is now a plain `if [ -z "${PYTHON:-}" ]; then for p in ...; do if [ -x "$p" ]; then PYTHON=$p; break; fi; done; fi` - the same
  first-executable pick, readable by every bash.
- The rest of the bash-4-only syntax the script carried, so the WHOLE file is 3.2 clean (the plan's "make it
  bash-3.2 clean"): the four `mapfile -t X < <(...)` reads (TARGETS, STOPS, SERVED, REUSED) became
  `while IFS= read -r _line || [ -n "$_line" ]; do X[$_n]="$_line"; _n=$((_n + 1)); done < <(...)` loops
  (index assignment is bash 2+; the `|| [ -n ... ]` keeps a last line without its newline, as `mapfile` does -
  smoke-tested: fill, no-trailing-newline, empty input all correct).  The two `${STOPS[-1]}` (negative array
  subscripts are not 3.2's) became the explicit `${STOPS[$((${#STOPS[@]}-1))]}` - the last stop, at a point the
  checks above guarantee the array is non-empty (`${#STOPS[@]} -ge $CUTS`, CUTS >= 1).
- **tools/test_card_tools.py** (the card tests' bash -n gate) gains the two checks the plan names:
  - `LayerPauseBash32.test_layer_pause_sh_is_bash_n_clean` - an explicit `bash -n` on layer_pause.sh.
  - `LayerPauseBash32.test_layer_pause_sh_has_no_bash4_only_syntax` - a 3.2-safe lint: `BASH4_ONLY`'s patterns
    (mapfile/readarray, associative arrays, coproc, the `${v,,}`/`${v^}`/`${v@...}` forms, negative subscripts,
    `wait -n`, EPOCHREALTIME/SRANDOM) run over the script with `#` comments stripped (`strip_shell_comments`,
    quote-aware).  This host's `bash -n` is a bash 5 parser and cannot see 3.2's gaps, so the lint is the
    static stand-in.
  - `Bash32LintSelfCheck` runs known-bad and 3.2-safe-known-good snippets through the lint and pins the comment
    stripper, so a broken pattern cannot pass everything silently.

The sibling card tests still carrying bash-4 syntax - `ik2_kv_start.sh`'s `declare -A` (:128) and
`lost_read.sh`'s `mapfile` (:235/:239) - are left to the manager: the plan names layer_pause.sh only, and the
lint is scoped to it so those stay visible rather than silently passing.

## 3. Files

| file | change |
|---|---|
| saguaro.py | `bench_build_dir`: the exe's own folder's cache wins (Mac / standalone), docstring |
| tools/maya_bench.py | `cmake_target_for_program` (new); `other_root` reads the baseline's target; docstrings |
| tools/test_maya_bench_compare.py | Mac metal-project build, target-follows-the-tree, bench_build_dir wiring, `EngineTargetLookup` (5), module docstring |
| tools/test_bench.py | `test_bench_build_dir_the_exes_own_cache_wins_on_a_mac` |
| tools/card_tests/layer_pause.sh | line 61 pick, four mapfile reads, two negative subscripts, comments |
| tools/test_card_tools.py | `LayerPauseBash32` (bash -n + lint), `Bash32LintSelfCheck`, `BASH4_ONLY`, `strip_shell_comments`, module docstring |
| REPORT-g3-baseline-tag-build.md | this file |

Diffstat vs the base (excluding this report): 6 files, +318 / -21.

## 4. Tests run and their results

Run one at a time on `/opt/llm/saguaro/.venv/bin/python` (the suite's packages), CPU only; logs under
`scratch/` (gitignored).

- `tools.test_maya_bench_compare` - **39 OK** (the 5 new `EngineTargetLookup` + 3 new Mac/compare tests; the
  pre-existing standalone-qfn, top-layout, cmake-options and INFO-tolerance tests unbroken).
- `tools.test_bench` - **87 OK** (the new Mac `bench_build_dir` test; the existing top-layout / P40 / Windows
  tests unbroken).
- `tools.test_card_tools` - **12 OK** (the 5 new - `LayerPauseBash32`'s `bash -n` + 3.2 lint and
  `Bash32LintSelfCheck`'s 3; the readiness-probe and bash -n gate tests unbroken).  `bash -n
  tools/card_tests/layer_pause.sh` passes; the replacement
  constructs smoke-tested by hand (array fill / no-trailing-newline / empty / last-index / the PYTHON pick).
- `tools/check_non_linux.py` (the plan's check) - **rc 0**: phase 1 32 of 33 sources checked (the Linux and
  non-Linux worlds define the same strata:: symbols; 1 skipped - core/mtp.cpp, no in-tree ggml), stub syntax 15
  of 17 (2 skipped - stream.cpp's Darwin libc spellings, window.cpp's `mach-o/dyld.h`; the qfn-metal CI job
  compiles both with the real SDK), backend definitions 642 declared / 563 called, all defined in CUDA + HIP +
  Metal.  The skips are pre-existing (no in-tree llama.cpp; the Mac SDK headers are not on this Linux box) and
  named, not hidden; my changes touch no C++.  Log: `scratch/check_non_linux.log`.
- **HIP syntax check** (the task's mandated, never-deferred check), run exactly as named -
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` (the tool's own tempdir redirected under
  `scratch/` so no write lands outside the worktree) - **rc 0: `src/ 101 of 101, engines/qfn 82 of 82 HIP
  compiles clean for gfx1201`**, the baseline figures for this tree.  Log: `scratch/hip_syntax_check.log`.
- `tools/run_tests.py` (the plan's "tools suite") - **4045 tests in 1067 s: 3957 ok, 85 skipped, 3 failed
  (rc 1)**.  The 3 failures are the repo history's known pre-existing three, none caused by this change:
  - `test_rename_upstream.RealTree.test_check_passes_over_the_worktree` and
    `...test_internal_tool_check_passes_over_the_worktree` - the rename tools flag `strata::` / Maya naming in
    files this change never touched (serve/test_read_rate.py, src/ds4/ds4_arch_defaults.cpp, tools/..., ...);
    pre-existing tree state of this integration branch.
  - `test_repo_tidy.RepoTidy.test_no_task_files_tracked` - flags the tracked `REPORT-int-14q.md` (committed at
    the base, ca9a857fb).  `PLAN-g3-baseline-tag-build.md` is ignored/untracked.  This change's own report adds
    a second tracked task file when it is committed below (the house pattern: reports are `git add -f`'d and
    dropped at the merge); the test was already failing on the base, so its status is unchanged.
  My changed modules are all among the 3957 ok; the suite reported no errors (no import failures).  Log:
  `scratch/tools_suite.log`.

No CUDA or HIP source changed, so the HIP/CUDA compiles above are the baseline's, re-confirmed clean.

## 5. GPU / card work owed to the manager (not run here - the cards serve other work)

- **The Mac's P3 exit G3 with `--g3-baseline v1.3.13`** - the run that failed.  On the Mac (bash 3.2, Metal),
  confirm `saguaro.py --bench --compare v1.3.13` now checks out the tag, configures `engines/qfn/metal`'s
  project in `.bench-builds/<sha>/build-metal/qfn` and builds its `strata` target (the exe lands
  `.bench-builds/<sha>/build-metal/qfn/saguaro-qfn`), and the G3 gate then measures.  This is the only true
  end-to-end proof of the Mac fix; the unit tests pin the cmake commands `other_root` would run, not a real
  Metal compile.
- **layer_pause.sh on the Mac under `/bin/bash` 3.2.57** - the card test itself (P125j/P125m): a low read cut
  mid-chunk, the TTFT bound, the resume figures, the phase-C answer match.  The lint + `bash -n` here cannot
  substitute for a real 3.2 run; the sibling scripts' bash-4 syntax (ik2_kv_start.sh, lost_read.sh) is the
  manager's call whether to fix or leave.
- **A Linux CUDA and a Linux HIP `--compare <tag>` round** (mangonel / mortar / paul) - to confirm the top
  project's `saguaro-qfn` target still builds the baseline tag end to end on the card boxes (the unit tests pin
  the commands; a real ExternalProject/add_subdirectory build of an old tag is the manager's).

## 6. Open questions

- **The Mac install's `build-metal/CMakeCache.txt`** - the fix makes `bench_build_dir` immune to it (the exe's
  own folder's cache wins), but I could not confirm from the worktree WHY that top cache exists on the manager's
  Mac (maya-metal built there is the likely source).  If it is maya-metal, the Mac carries two Metal engines and
  the shared `build-metal/` is by design; the fix handles it either way.
- **The negative-subscript lint pattern is conservative.**  `${arr[-1]}` is treated as not-3.2's and flagged;
  if some 3.2 point-release does accept it, the lint is merely over-strict (the script no longer uses it, and the
  explicit form is clearer), so I kept the guard.
- **A stale `<build>/qfn/CMakeCache.txt` on a 1.4 Linux install** (a leftover from a pre-1.4 ExternalProject
  build in the same folder) would now send `bench_build_dir` to None and `other_root` would configure
  engines/qfn standalone there.  That is still a correct build of the engine, just a different project than the
  top layout intends; it is an edge case the standard layouts (and the tests) do not cover.  Flagging it rather
  than adding a cache-contents check the plan did not ask for.
- **The baseline's own saguaro.py build entry vs its target name.**  The plan offered either; I implemented the
  target-name route (`cmake_target_for_program`), which is the lighter of the two and needs no old-setup run.
  If a future baseline restructures engines/qfn/metal's project so the engine program is not declared with
  `OUTPUT_NAME saguaro-qfn` (or `add_executable(saguaro-qfn ...)`), the lookup returns None and falls back to
  `strata` - the failure would then be the old `unknown target`, named in `bench-build.log`.