# H1 (1.2.6) — `./saguaro.sh --bench --compare` harness fixes — REPORT (12-01)

Branch `saguaro/q1-h1-compare-harness` on dev (saguaro/qfn-first), three commits, one per PLAN-h1-compare-harness.md
defect. No GPU was touched: no engine, no test binary, no `nvidia-smi` - every check below is pure CPU Python.

## What changed

### Defect 1 - kept conversations leaked between rounds (commit `38f10fea5`)

After round 1 the fixed bench prompts were taken back from the slot/session folders (GLM/DS4/MM3 `*_SLOT_DIR`,
QFN `--session-dir`), so later rounds "read" a handful of new tokens and printed ~7 tok/s prompt lines (mangonel GLM
both builds, mortar DS4 on 1.2.5, which keeps conversations by default), and one side's slots answered the other's -
both sides run on the same pack. `LearnedState` snapshots learned files, but conversations are not learned state and
its `_files/_drop_new` never see a slot **directory**.

* `tools/maya_bench.py`: new `throwaway_conversations(cfg, folder, family)` (beside `map_cfg`) - a deep copy of the
  config with every `*_SLOT_DIR` its env names (GLM/DS4/MM3/Hy4/IK2 spellings) and QFN's `--session-dir` (in `args`
  **and** `user_args`, which win at the real start) pointed at a fresh folder; for `glm`/`deepseek` - the families
  that keep conversations without the config naming a folder (their default is the shared `<pack>/slots`) - the
  folder is set even when unnamed. Engines that save only where a folder is named (MM3, Hy4, IK2) gain nothing
  unnamed - a bench must not turn conversation-saving on for them.
* `saguaro.py` `bench_compare`: a `side_start(side, tag)` builds each side's start **per session** (priming starts
  included) through it, folders under `.bench-builds/conversations/<tag>-<side>` (git-ignored), `shutil.rmtree`d in
  the `finally`. The per-side fixed start tuples (`here`/`there`) are gone from the compare path; the single-build
  `--bench` path is untouched. The user's own conversation folders are now neither read by a bench nor written to it.

### Defect 2 - the other checkout built from part of the cache (commit `e674a71c4`)

`--compare <git ref>` configured the other checkout with a dozen whitelisted cache names: on mortar (HIP) the
configure lost `CMAKE_PREFIX_PATH` (an `UNINITIALIZED` entry - `find_package` never rewrites its type, so it is the
normal spelling of a `-D`-passed search path, and `CMakeLists.txt` feeds it to the ROCm find and to engines/qfn's
HIP sub-build) and the `MAYA_PREFILL_MMQ` build lost its companions; a pre-rename ref never saw the renamed
engines/qfn options; a standalone engines/qfn build (the P40's build-p40) could not build at all.

* `tools/maya_bench.py`: `cmake_options` now parses **every** `KEY:TYPE=VALUE` line and carries every entry CMake
  did not write or probe itself - options, flags, `UNINITIALIZED` paths, `DS4_CUDA_PEER_AR`, GGML entries - skipping
  `INTERNAL`/`STATIC` bookkeeping, the probed tools (`CMAKE_AR`..., `CMAKE_MAKE_PROGRAM` - a make program forced on
  a Ninja folder fails it), compiler-computed `_COMPILER_ID/_VERSION/_TARGET/_EXTERNAL_TOOLCHAIN/_SIMULATE_*`,
  `CMAKE_CUDA_TOOLKIT_*`, `CMAKE_SYSTEM*`/`HOST*` (forcing them means cross-compiling), `-NOTFOUND` and empty
  values, and the compiler's `_AR`/`_RANLIB` binutils - now scoped to `CMAKE_*`, where the old global `_AR` suffix
  would also have eaten `DS4_CUDA_PEER_AR`.
* Renames (the S11 table, `engines/qfn/cmake/saguaro_old_names.cmake`): every `MAYA_` keeps its `STRATA_` twin (top
  project's older spelling, accepted both ways with a deprecation note); with `old_engine_names=True` every
  `SAGUARO_` engine option also gets its `STRATA_` twin for a pre-S11 ref, while a post-S11 checkout - which
  **FATALs** on any `STRATA_` name - gets none. `other_root` decides the flag from the checked-out tree's
  `engines/qfn/cmake/saguaro_old_names.cmake`. `SAGUARO_QFN`/`SAGUARO_QFN_*` (the top's switch, never renamed) and
  the six kept `STRATA_` names (carried as themselves) get no twins.
* Standalone builds: new `cmake_home()` reads the cache's own `CMAKE_HOME_DIRECTORY`; when this build's cache was
  written from a **subproject** (a standalone engines/qfn configure), the other checkout is configured from that
  same subproject (`-S .bench-builds/<sha>/engines/qfn`) and its engine target - `strata`, OUTPUT_NAME
  `saguaro-qfn` (tools/qfn/build.sh), since the top project's `saguaro-qfn` custom target does not exist there.
  `saguaro.py` `bench_build_dir` gives `None` (the exe's own folder, cache and all) for such builds and the folder
  above only when the top project's `CMakeCache.txt` actually sits there.

### Defect 3 - the INFO start check and expert_slots (commit `ff798e10f`)

The strict pair check refused expert arenas differing by a few (4417 vs 4420, 4651 vs 4654, 1949 vs 1931).
`tools/maya_bench.py` gains `fingerprint_pair(a, b) -> (bad, note)`: every INFO number must still agree -
`batch_slots` (the batch window; like `parallel`, context and kv it changes the command) **strictly**, a
one-sided number too (a silent side is another engine) - while `expert_slots` may differ by 1 % or 32 slots
(`EXPERT_SLOT_TOL_PCT` / `EXPERT_SLOT_TOL_SLOTS`). `bench_compare` fails on `bad` with the same guidance as before
and, when a difference was allowed, says it: on the console and as an `engine start: expert_slots 4417 vs 4420
(+3): allowed within the 1 % / 32-slot tolerance - ...` line in saguaro-bench.txt.

## Files

* `tools/maya_bench.py` - `throwaway_conversations`, `SESSION_DIR_FLAG`/`KEEP_BY_DEFAULT`, `CMAKE_ENTRY`/`CMAKE_SKIP`
  + rewritten `cmake_options(cache_text, old_engine_names=False)`, `cmake_home`, `other_root` (subproject source,
  `strata` target, old-names decision), `fingerprint_pair` + tolerances; docstrings.
* `saguaro.py` - `bench_compare`: per-session `side_start` with throwaway conversation folders + cleanup, the
  tolerance check and its output line; `bench_build_dir` standalone-aware.
* `tools/test_maya_bench_compare.py` - **new** (16 tests, the plan's `tools/test_maya_bench*.py`): the redirect per
  family, untouched configs, the compare-loop shape; the carry/skip of a full cache, both rename directions,
  standalone `-S/-B/--target` and the flag following the checked-out tree (subprocess and git mocked); the
  tolerance pairs including the 11-30 pair and the boundary at exactly 1 %.
* `tools/test_bench.py` - updated to the new behavior: `cmake_options` carries `FOO:BOOL=ON` too (its name now says
  *both names* among everything carried); `bench_build_dir` with real temp folders (top cache above vs standalone);
  the builder-shape assertion follows `bench_start_command(c, tok)` in `side_start`.

## Tests run (CPU-only, one module at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest`)

* `tools.test_maya_bench_compare` - 16 tests, OK (pre-commit, and once more after all three parts).
* `tools.test_bench` - 61 tests, OK after each part (its one `ResourceWarning` line is the older unclosed
  `/proc/cpuinfo` read in setup.py:431, seen through bench_text - pre-existing, unrelated to these edits).
* `serve` tests: not run - nothing under `serve/` changed (all three defects live in `saguaro.py` +
  `tools/maya_bench.py`); `serve/qfn_engine.py` untouched, so no re-extract was needed either.
* `saguaro.py`/`tools/maya_bench.py` parse-checked (`ast`) and imported by both suites after every edit.
* No GPU work at all: no engine started, no test binary run, no `nvidia-smi` (the mock engines in the suites are
  a few lines of Python).

## Left for the manager (GPU / real-box checks)

1. A real `--bench --compare <ref>` on a kept-conversation family - DS4 (keeps by default) and GLM with
   `SAGUARO_GLM_SLOT_KEEP=1` - two rounds: round-2 prompt lines back at normal tok/s, and the user's
   `<pack>/slots` / `var/sessions` folders unchanged (timestamps) by the run.
2. mortar (HIP): `--compare <ref>` configures the other checkout **with** `CMAKE_PREFIX_PATH` +
   `MAYA_PREFILL_MMQ` (its bench-build.log configure line); P40: a `--compare` from the standalone build-p40
   builds `.bench-builds/<sha>/engines/qfn` (target `strata`) and A/Bs; also try a pre-S11 ref to watch both
   option spellings arrive and a v1.2.4-era ref to watch the old tree pick its own names.
3. An A/B whose sides differ by a few expert slots: refused before, now runs with the `engine start:` tolerance
   line in saguaro-bench.txt; a real batch mismatch must still refuse.

## Open questions

* A standalone engines/qfn ref is built with the single target `strata`; the CUDA `strata_kq`/`strata_kq_tab`
  libraries are not - the P40 A/B would start without the kq MMQ overlay on the other side (its INFO check, not a
  silent number, surfaces that). Building them too means trusting those target names in old checkouts.
* `cmake_options` cannot tell an option the manager set from one sitting at its default (CMakeCache does not
  record it), so a default that **changed** between the two refs is now carried across instead of taking the ref's
  new default - the same property the old whitelist had, just with more names. If that ever matters, the fix is
  recording the configure command line at build time, not guessing from the cache.
* The compare run's exactness verdict (tokens) is still the net for a conversation-behavior difference the
  redirects would mask; none was seen in the sweep.
