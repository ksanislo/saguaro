# B1 (small, 1.2.5) - `--bench --compare <ref>` could not build the other commit's QFN engine - report

Branch `saguaro/q1-b1-bench-compare-qfn`, worktree `/data/llm/saguaro-q1-b1-bench-compare-qfn`, per
`PLAN-b1-bench-compare-qfn.md`. Two faults (both from mortar 11-30), fixed in `b3f081eb0`; this report is the plan's
last step.

## What changed

### Fault 1 - the other checkout's build folder and target (the "ninja: error: unknown target 'saguaro-qfn'")

`tools/maya_bench.py other_root` derived everything from `exe.parent`. For a QFN config that is `<build>/qfn`, so it
configured the **top** project (`-S <checkout>`) **into** `<checkout>/build-hip/qfn` and asked it for `saguaro-qfn` -
which only exists where the top project's own cache was read (the sub-build's cache carries engines/qfn's `SAGUARO_*`
options, not the top project's `SAGUARO_QFN`/`MAYA_ENABLE_HIP`): the other checkout had no qfn target. Now:

- `other_build_paths(here, exe, build_dir)` (new, pure) computes `(build folder, exe path)` relative to a checkout;
  `other_root(..., build_dir=None)` uses it for the `-B` folder, for the cache whose settings get copied, and for the
  "already built?" check (`wt/rel_exe`, so the ExternalProject's real output location).
- `saguaro.py bench_build_dir(cfg)` (new): QFN -> `Path(cfg["exe"]).parent.parent` (the folder with `CMakeCache.txt`
  and the `saguaro-qfn` target); every other family -> None (the exe's own folder, behaviour unchanged).
  `bench_compare` passes `build_dir=bench_build_dir(cfg)`; the target stays `family_target(config_family(cfg))` =
  `QFN_TARGET` = `saguaro-qfn` - exactly what `compile_engine` (:2482) and `compile_engine_hip` (:2771) pass to
  `cmake --build` (they never spell `qfn_engine`, the ExternalProject name; one spelling, as the plan demands).
- Same check for the other families: `EXE`, `DS4_EXE`, `MM3_EXE`, `HY4_EXE`, `IK2_EXE` all build **straight into**
  `BUILD` (:116-1125) - qfn is the only engine that lives in a subfolder of the build, so only it needs the fix.
  The vision programs (`build-vision/bin`, `build-vision-qfn/bin`) are never what `other_root` builds (it builds the
  config's engine, chosen by `bench_exe`/`family_target`).
- Generator match: a reused `.bench-builds/<sha>` folder is now configured with the generator its own
  `CMakeCache.txt` carries (`CMAKE_GENERATOR:INTERNAL`); a fresh one still takes Ninja when ninja exists. The mortar
  box's top build is "Unix Makefiles"; the old unconditional `-G Ninja` refused a directory the first run had
  configured the other way.

### Fault 2 - both A/B sides start from ONE command builder

`bench_compare` asked the **other** build for its start command (`MB.start_command(other, ocfg, ocfg_file)`, that
commit's own code). Batch 19b: this side ran `--batch 2` from the config's `"parallel": 2` (expert_slots=2443) while
the other started without it (expert_slots=2886) - the A/B read -25.9 % decode for the harness's own difference. Now:

- both sides come from this build's `bench_start_command` (the other config's mapped paths and all):
  `cmd, env = bench_start_command(ocfg, tok)`; `bench_compare` gained `tok` for that (its caller passes it).
- net: after the rounds, `MB.engine_start_fingerprint` (new) reads each side's own load INFO lines
  (`expert_slots=`, `batch_slots=`, engines/qfn/src/program/generate.cpp:13441/13469) and `bench_compare`
  **refuses** a pair whose numbers differ. Engines that print neither (the line engines) fingerprint `{}` == `{}` and
  pass, as before. `MB.start_command` itself stays (no caller in bench_compare; `test_bench` still pins its contents).

## Files

- `tools/maya_bench.py`: `other_build_paths` (new), `other_root` `build_dir` parameter + generator-from-cache,
  `INFO_START_KEYS` + `engine_start_fingerprint` (new).
- `saguaro.py`: `bench_build_dir` (new), `bench_compare` (build_dir, one command builder, INFO refuse, `tok`),
  its call site in `bench()`.
- `tools/test_bench.py`: `CompareBuildDir` (5 tests: qfn build dir + target with subprocess/git mocked, plain
  `<build>/saguaro-ds4`, Windows `saguaro-qfn.exe` + target-from-stem, reused-cache generator vs fresh Ninja,
  `bench_build_dir`), `OneCommandPerSide` (5 tests: both sides' commands equal but for the exe incl. `--batch 2`,
  `bench_compare` source no longer calls `MB.start_command(other`, fingerprint reads/empty/the 11-30 pair).

## Tests run (this box has no GPU, no ROCm and no QFN model - all no-GPU, as the plan asked)

- `python -m unittest tools.test_bench` - 60 tests, OK (50 before; the 10 new ones above).
  The plan names `tools/test_maya_bench*.py`: no such module exists; `tools/test_bench.py` is the bench module for
  saguaro.py + tools/maya_bench.py (its docstring says so) - that is what ran.
- `python -m unittest tools.test_setup_hy4` - 35, OK (a setup test that touches bench).
- `python -m unittest tools.test_setup_ik2` - 58, OK (the other one).
- `py_compile` on all three changed files.

Not run: the real `--bench --compare 50582ac95` itself - this worktree has no AMD toolchain (no hipcc/ROCm) and no
QFN model; mortar still owes that run (as does the fault-2 refusal message, which only a live pair can show).

## Open questions

1. The run was interrupted once and resumed. The first pass worked from a garbled reading of the plan and committed
   `engines/q1/tax/rt_levels.py` (`765e99d29`) - `9037c1537` removed it again; the tree carries no q1/tax module.
2. Fault 1 refuses or flags? The plan allowed either for fault 2's INFO mismatch; I made it **refuse** (`fail`).
   A pair where one side is so old its INFO says nothing while the other reports slots is refused too - right for a
   same-family A/B, tell me if an old-ref compare should only warn.
3. A CUDA QFN config with a **relative** exe (`build/qfn/saguaro-qfn`): `map_cfg` falls back to `build/<name>` and
   drops the `qfn/` subfolder (pre-existing; the HIP path `bench()` fixes the exe to an absolute `bench_exe` first,
   and the live CUDA configs are hand-made with absolute paths). Worth a follow-up?
4. The reused-folder generator fix reads `CMAKE_GENERATOR:INTERNAL` from the other checkout's folder only - if a
   `.bench-builds` folder ever holds a cache from a foreign source dir, cmake still refuses it the usual way; the
   plan's mismatch case (reused dir, disagreeing `-G`) is the one covered.
5. `bench_build_dir` for qfn takes `exe.parent.parent` literally; a QFN config whose exe sits deeper than the house
   `<build>/qfn/` layout would need the folder named in the config (nothing does today).
