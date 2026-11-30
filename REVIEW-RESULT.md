# Review - PLAN-b1-bench-compare-qfn.md / REPORT-b1-bench-compare-qfn.md

Verdict: MERGE-WITH-NITS

Reviewed `git diff 48a1293b0709afe91cf276a1dc9b6cb1fe537990..HEAD` (net: `saguaro.py`,
`tools/maya_bench.py`, `tools/test_bench.py`, `REPORT-b1-bench-compare-qfn.md`; the q1/tax detour of the
interrupted first pass - `765e99d29` - is fully removed by `9037c1537`, nothing of it rides in the diff).

## Findings

### Minor

1. **Upgrading from the buggy version leaves a poisoned `.bench-builds` folder that the fix never cleans.**
   The old code's *configure* into `<checkout>/build-hip/qfn` succeeded (the 11-30 failure was the *build* step:
   "unknown target"), so a worktree from the failed run holds `wt/<rel_build>/qfn/CMakeCache.txt` whose
   source dir is the **top** checkout. With the fixed code, the `qfn_engine` ExternalProject (BINARY_DIR
   `wt/build-hip/qfn`, CMakeLists.txt:1989/2011) re-configures into that folder and CMake refuses a cache of a
   different source dir - the user sees the same "building <ref> failed" until they delete `.bench-builds/<sha>`
   by hand. `other_root` has no equivalent of `fresh_qfn_build` (saguaro.py:2392-2400, used by the main build
   path at saguaro.py:2481/2765) for this case; detecting a `bdir/qfn` cache whose `CMAKE_HOME_DIRECTORY` is the
   top checkout (or simply `fresh_qfn_build`-style hygiene at tools/maya_bench.py:1033-1044) would make the fix
   self-healing.

2. **Metal QFN is still not covered by the plan's "same check for every other family".** On Apple Silicon the
   QFN engine is built by `engines/qfn/metal`'s own project, straight into `build-metal/qfn`, target `strata`
   (saguaro.py:2817-2831, dispatched at saguaro.py:2863) - no top-project `saguaro-qfn` target exists there
   (CMakeLists.txt:1949 CUDA / :2003 HIP only). `--bench --compare` on a Metal QFN config therefore still
   configures the wrong project (`-S wt`, saguaro.py:5951-5952 via `bench_build_dir` saguaro.py:5687) and asks a
   target it does not have. Not a regression - the old code failed the same way - but the family audit the plan
   asked for (PLAN:8-9) is incomplete for Metal, and neither code nor report mentions it.

### Nits

3. **The other side's engine is now started with this build's `engine_args`.** Both sides go through
   `bench_start_command` (saguaro.py:5964 -> :5695-5701), i.e. this build's `serve/qfn_engine.py` code against
   the other commit's *binary*; only `effort_end_args` probes the binary for the flag it adds
   (serve/qfn_engine.py:3447-3452). A ref older than a flag `engine_args` now emits would die at engine start
   (a "stopped while loading" fail) rather than being caught by the INFO refusal (saguaro.py:5994-5999) -
   previously such a ref started with its own matching code (`MB.start_command`). This is exactly what the plan
   mandated ("ONE command builder (this build's...)", PLAN:20), and the 11-30 pair is near-contemporary, so:
   accepted; just know that very old refs may now fail to start. Follow-up: `MB.start_command`
   (tools/maya_bench.py:1081) has no production caller left - only pinned by tools/test_bench.py:687-690 -
   worth deleting or documenting as the fallback-of-last-resort it no longer is.

4. **`engine_start_fingerprint` takes the first line that matches, of the whole session** (tools/maya_bench.py:216-231).
   A line carrying `expert_slots=` before the load INFO line would win: today that cannot happen in a bench
   session (the only other emitter, generate.cpp:13966's VRAM reply, is only printed on a VRAM command), and the
   INFO line itself is first in `engine_lines` (stdout lines come before the log copy, tools/maya_bench.py:651,
   and are echoed there, tools/maya_bench.py:522). The regex is right: `\bexpert_slots=(\d+)` skips
   `expert_slots_primary=`/`expert_slots_full=` on generate.cpp:13443/13966, and `\bbatch_slots=` matches only
   the `o.batch > 0` tail of the same INFO line (generate.cpp:13469).

5. **Test gap:** nothing pins the `tok` pass-through `bench()` -> `bench_compare` -> `bench_start_command(ocfg, tok)`
   (saguaro.py:5891, :5948, :5964); the source-inspection test (tools/test_bench.py:803-808) pins only
   `bench_compare`'s own body. Likewise the INFO *refusal path* in `bench_compare` is tested only at the
   fingerprint level (`test_the_11_30_pair_disagrees`), not end-to-end - acceptable for a no-GPU box, but a
   `bench_compare`-level test with mock sessions would pin the whole net.

6. Pre-existing and already in the report (Q3): a QFN config whose exe is relative or outside the checkout loses
   the `qfn/` segment both in the already-built check (tools/maya_bench.py:1007 `rel_build / exe.name`) and in
   `map_cfg` (tools/maya_bench.py:1075) - such a config rebuilds every run and then fails the existence check
   (saguaro.py:5954-5955). Unchanged by this diff; keep as the report's follow-up.

## What checks out (with evidence)

- **Fault 1's mechanism is right.** The top project defines `add_custom_target(saguaro-qfn DEPENDS qfn_engine)`
  with `BINARY_DIR <build>/qfn` (CMakeLists.txt:1988-2002 CUDA, :2010-2022 HIP), so the cache and the target sit
  one level above `<build>/qfn/saguaro-qfn`: `bench_build_dir` (saguaro.py:5679-5687) returns exactly that and
  `other_build_paths`/`other_root` use it for `-B`, for the copied cache (saguaro.py:5952,
  tools/maya_bench.py:1032-1035) and for the already-built check (`wt/rel_exe`, tools/maya_bench.py:1034 - the
  ExternalProject's real output location).
- **One target spelling, as the plan demanded (PLAN:6-8).** `QFN_TARGET = "saguaro-qfn"` (saguaro.py:722) is
  what `compile_engine` (:2482) and `compile_engine_hip` (:2766) pass to `cmake --build`; `qfn_engine` never
  appears as a `--target` argument anywhere in saguaro.py (only CMakeLists' ExternalProject name). The copied
  options carry `SAGUARO_QFN`/`MAYA_*` through `CMAKE_KEEP` (tools/maya_bench.py:1053-1063) - without it the
  other checkout would define no `saguaro-qfn` target at all; no `MAYA_QFN`/`STRATA_QFN` spelling ever existed,
  so no rename-alias gap for it.
- **Other families verified, not just asserted:** `EXE`/`DS4_EXE`/`MM3_EXE`/`HY4_EXE`/`IK2_EXE` are all built
  straight into `BUILD` (saguaro.py:117, 579, 645, 759, 774); only `qfn_exe()` is in a subfolder
  (saguaro.py:817-820). For them `other_build_paths` reproduces the old strings exactly
  (`wt/rel_exe == wt/rel_build / exe.name`, tools/maya_bench.py:1005-1008 vs the removed `bdir / exe.name`), so
  behaviour for non-QFN families is unchanged.
- **Generator fix is the plan's mismatch case** (PLAN:10-11): a reused folder is configured with the generator
  its own cache carries (tools/maya_bench.py:1039-1042), a fresh one still takes Ninja; `CMAKE_GENERATOR` itself
  is not in `CMAKE_KEEP`, so there is no duplicate -D/-G fight.
- **Fault 2 matches the plan:** one command builder for both sides (saguaro.py:5964) and a refuse on disagreeing
  `expert_slots=`/`batch_slots=` at load (saguaro.py:5992-5999, tools/maya_bench.py:212-231); both INFO keys are
  real and printed at load (engines/qfn/src/program/generate.cpp:13441, :13469 - the report's line numbers are
  exact), line engines fingerprint `{}`==`{}` and pass. The refusal runs after `learned.finish()`
  (saguaro.py:5990-5991), and `fail` -> `sys.exit(1)` (setup.py:69-77) still runs `finally: MB.release_locks`
  (saguaro.py:5903-5906) - the GPU lock is released on this path.
- **Feature OFF unchanged (byte-identical paths):** everything touched is reachable only through
  `--bench --compare` (saguaro.py:5891 call site, :5947-5964; `other_root`/`other_build_paths` are called only
  from `bench_compare` and tests). `--bench` alone, the server start paths, `run_session`, `Session` and
  `MB.start_command` are untouched.
- **Locks / threads / stdout:** no new locks (no nested acquire anywhere in the diff), no new threads; the new
  console output (`say` in `other_root` unchanged, refusal after all sessions closed) cannot interleave with
  engine lines.
- **Generated file rule:** `serve/qfn_engine.py` is *not* changed by the diff (nor anything under `engines/` or
  `serve/`); the fingerprint relies on pre-existing engine output only - nothing needed the extractor.
- **No out-of-repo paths, no secrets** in the diff (test paths are tempdirs / fake `/m/...`; no credentials).
- **Tests run here (this box, one at a time, matching the report's numbers):**
  `python -m unittest tools.test_bench` - 60, OK (the plan's `tools/test_maya_bench*.py` does not exist;
  `tools/test_bench.py` is its bench module, as the report says); `tools.test_setup_hy4` - 35, OK;
  `tools.test_setup_ik2` - 58, OK (the two `test_setup_*` modules that mention bench). The 10 new tests do
  exercise the change: the `-B wt/build-hip` / `--target saguaro-qfn` / `-G Unix Makefiles` assertions
  (tools/test_bench.py:727-772) fail against the old code, and `test_compare_uses_this_builds_builder_not_the_others`
  (tools/test_bench.py:803-808) fails against the removed `MB.start_command(other` call.
- Not verifiable here, as the report says: the live `--bench --compare 50582ac95` on a ROCm box and the refusal
  message against a real pair - mortar still owes that run.
