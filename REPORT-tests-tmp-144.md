# REPORT-tests-tmp-144 - our tests leave no folders in /tmp

Base `saguaro/q1-int-144`, worktree `saguaro/q1-tests-tmp-144`. CPU build and tests only, as the plan
requires; no GPU was used or touched. The plan's four steps are done and committed:

| step | commit | what |
|---|---|---|
| 1 identify | (no tracked change - the sweeps live in the ignored `scratch/`) | `scratch/tmp144/sweep_py.py` ran all 440 Python test modules one at a time, each alone under its own fresh TMPDIR; `scratch/tmp144/sweep_cpp.py` ran all 460 ctest programs the same way; `scratch/tmp144/tree_diff.py` ran all 440 modules again listing the real tree (git status, `build/`, the four named real-tree paths) before and after each. Outputs: `scratch/tmp144/sweep_py.out`, `sweep_cpp.out`, `tree_diff.out`. |
| 2 fix | `1607bda922` (Python), `cf8837658d` (product: vision folder), `f3cd7eda04` (C++) | below |
| 3 check | `6a51e0dfdf` | `tools/test_tests_leave_nothing.py` |
| 4 real-tree writes | `15a096b993` | below |

## The table: test -> left before -> left after

"Before" is the step-1 sweep's own listing (a module's fresh TMPDIR after the module ended, alone);
"after" is the same run repeated after the fix - every row re-run, TMPDIR empty. The full re-run of
all 440 modules (step 4's tree pass) shows `tmp_left=0` for every module except the three artifacts
explained below.

### Python test modules (each `tmp*` folder is one leaked mkdtemp)

| test | left before | left after |
|---|---|---|
| tools/test_setup_ds4 | 103 | 0 (137 tests OK) |
| tools/test_setup_glimmer | 25 | 0 |
| tools/test_setup_mm3 | 14 | 0 |
| tools/test_setup_dash | 8 | 0 |
| tools/test_setup_matrix144 | 2 (+1 module-level `_scratch` per import) | 0 |
| tools/test_setup_qwen4 | 1 (module-level `_scratch`) | 0 |
| tools/test_setup_qfn | 1 (module-level `_scratch`; also `tools.test_setup_qfn`'s import of it: 1) | 0 |
| tools/test_setup_plan | 1 (test_setup_qfn's module-level `_scratch`, via the import) | 0 |
| tools/test_ds4_drafter | 3 | 0 |
| tools/test_ds4_vision_pack | 10 | 0 |
| tools/test_maya_quants | 4 | 0 |
| tools/test_qwen4_dmtp | 2 | 0 |
| serve/test_model_host | 8 standalone (the ctest paths' leaks are the same sites: the engine()/setUpClass roots) | 0 |
| serve/test_host_copies | 17 | 0 |
| serve/test_img1 | 5 | 0 |
| serve/test_hy4_vision | 1 | 0 |
| serve/test_ds4_vision | 1 | 0 |
| serve/test_mm3_vision | 4 | 0 |
| serve/test_priority | 3 | 0 |
| serve/test_update | 1 | 0 |
| discovery import of all of the above (one process, as CI does) | 12 `tmp*` | 0 (the three module-level `_scratch`es now remove at exit) |
| tools/run_tests.py serial suite run | 1 `saguaro-tests-hold-*` per run (never removed) | 0 (atexit removal; the parallel path already removed its own) |

The fixes: `self.addCleanup(shutil.rmtree, X, ignore_errors=True)` after every mkdtemp in the test
methods and setUps (36 sites in test_setup_ds4 alone, 23 in serve/test_model_host), explicit root
variables where the mkdtemp result was used through a subpath, `addClassCleanup` for the one
setUpClass, and `atexit.register(shutil.rmtree, ...)` for the three module-level `_scratch` folders
test_setup_qwen4/qfn/matrix144 make at import (addCleanup cannot reach module scope).

### C++ test programs

| test | left before | left after |
|---|---|---|
| host_loop_test | 4 per run: `host_loop_test-giveway-<pid>-{d,h}`, `host_loop_test-wpoints-<pid>-{d,h}` (the two blocks never removed; the box's `host_loop_test-giveway-*` pile) | 0 (end-of-block removes; startup sweep for killed runs - proven: kill -9 left `host_loop_test-older-<pid>-d`, the next run swept it) |
| idle_host_ram_test | CLEAN on the happy path; the box's 1.1 GB-each `saguaro-idle-ram-test-*` are failed-check and killed runs (check() exits, nothing removed) | 0 (atexit guard + pid in the name + sweep; kill -9 proven end to end) |
| conversation_file_test | same pattern (the box's 228 MB-each `strata-session-test-*`) | 0 (same guard; 293 checks OK) |
| session_dir_test | on a failed check: `strata-sessiondir-cap-*` + `strata-sessiondir-test-*` (the sweep caught exactly this: rc=8, 2 left) | 0 - and the guards are proven by the flake itself: the cap check's ~1-in-5 failure now leaves nothing (5-run loop: 1 failed, 0 left) |
| sm61_join_off_test (+ `_hip`) | `strata_sm61_join_off_test` (fixed name, never removed - both binaries, same name) | 0 (pid in the name, removed at main's end, sweep incl. the legacy fixed name - proven with a planted dead-pid dir and the legacy dir) |
| ik2_gguf_ik2_test | `ik2_gguf_ik2_synth.gguf` (fixed name, never removed) | 0 (pid in the name, atexit, sweep incl. the legacy fixed name - proven with a planted file) |
| ik2_metal_engine_test | `ik2_metal_engine_synth.gguf` | 0 (same) |
| direct_file_async_test (top + qfn), ds4_engram_reader_test, ds4_engram_ram, ds4_pool_test, pinned_shared_test | CLEAN on the happy path, but all six hardcoded `/tmp/...` - they ignored TMPDIR entirely (the plan runs everything under a TMPDIR; these wrote the real /tmp regardless) and leaked on abort/exit(1)/kill | 0, and now honour TMPDIR: template from `temp_directory_path()`, pid in the name, atexit removal, startup sweep (proven: a planted dead-pid file swept). ds4_engram_ram is not a ctest target; it was compiled and run directly |

The C++ guard, per the plan: a guard that removes on every way out including a failed check.
`check()`-style programs (`std::exit(1)`) get atexit-registered removal (exit() runs atexit handlers;
a local RAII object's destructor does not); count-style programs (host_loop_test, ik2, ds4_pool)
reach their end, so the end-of-run removal covers the failed checks; and every program whose name
carries its pid sweeps, at start, its own old entries - same prefix, pid gone by `kill(pid, 0)`
(the liveness answer engines/qfn/metal/src/engine/window.cpp:686 already uses), never a running
twin's, never another program's. Windows: the sweeps are stubbed out with a comment (the qfn tests
are Linux-only by the top CMake's own note; MAYA_BUILD_TESTS=OFF on Windows CI anyway).

## Product code changes (the plan says: say so)

1. `serve/qfn_engine.py` - `Vision.work_dir()`'s `saguaro-vision-*` folder (one of the box's named
   piles) was removed only on the normal way out (`shutdown()`); a kill -9 or a crash left it.
   `work_dir()` now applies `serve/server.py`'s `picture_dir()` contract to it: a `.saguaro-pid`
   file in the folder and an atexit removal, so the next server's existing `clean_stale_picture_dirs`
   (its `PICTURE_DIR_PREFIXES` already names `saguaro-vision-`) tells a killed engine's folder from
   a running one's and removes the former. Verified: `work_dir()` under a scratch TMPDIR leaves it
   empty after the process ends, pid file written meanwhile.
2. `saguaro.py` - `SAGUARO_INSTALL_LOCK_PATH`: the install lock file's folder, overridable by env -
   the same role `SAGUARO_HOLD_DIR` plays for the hold folder (tools/card_hold.py's established
   pattern). Needed because step 4's test_card_hold runs the real `saguaro.py` as a subprocess and
   its bare start takes the folder's lock; a test cannot patch a subprocess. Production behaviour is
   unchanged (the variable is never set in production; the lock stays `ROOT/.saguaro-install.lock`).

## The check: tools/test_tests_leave_nothing.py

16 Python modules + 10 C++ programs, each alone under its own fresh TMPDIR (hold folder beside it -
run_tests.py's split; both visible-device variables emptied). The folder must end empty: a leftover
fails the check by name, exit 1. A test whose own checks failed but whose folder is empty is
reported, not bad - session_dir_test's cap flake (~1 run in 5) is exactly that, and the guards are
what make even that flake leave nothing.

- Clean run: `26 clean, 0 bad, 0 failed-their-own-checks, 0 skipped`, exit 0 (the C++ programs
  found via `--build-dir scratch/tmp144/build-top --build-dir scratch/tmp144/build-qfn`; on the
  build machine, `--build-dir` or `SAGUARO_TEST_BUILD_TOP`/`SAGUARO_TEST_BUILD_QFN`).
- Proven by taking a fix out, as the plan requires: removing Config.setUp's addCleanup from
  test_setup_ds4 made the tool report `LEFT ... 14 entries` and exit 1; restored, green again.
  (`scratch/tmp144/mutation_run.out`, `clean_run.out`.)

## Step 4: the real-tree writes

Found by listing the tree before and after every test module (440 modules, six at a time: git
status, `build/`'s listing, the four named paths), then per test (the lock file persists once
written, so five modules looked guilty in the parallel pass - removing it before each test clears
them). The writers, and their folders of their own:

| writer | wrote | fix |
|---|---|---|
| test_setup_qwen4 `Metal.test_compiled_metal_build` | `build/saguaro-qfn.stamp` + `.clean` (compile_engine_metal's clean_build_done under the unpatched BUILD) | BUILD patched into the test's temp folder; the -B assertion follows it |
| test_settings_refusal_start `test_calibrate_refuses_before_it_loads_the_model` | `.saguaro-install.lock` (the real main()'s setup path takes the folder's lock) | install_lock_path patched into the test's temp folder |
| test_card_hold `SaguaroCli.test_a_held_production_start_refuses_before_any_gpu_work` | `.saguaro-install.lock` (the subprocess's bare start takes it) | `SAGUARO_INSTALL_LOCK_PATH` (product hook above), set by the helper into the test's folder |
| (the box's `build/MAYA-BUILD.json` entry in the plan's list) | no writer found in the 440-module pass: the STAMP path is patched in every module that reaches it (test_update_lock patches ROOT; test_maya_refresh_targets/test_shared_build_clean patch BUILD/STAMP) | none needed |

Verified: each of the three modules alone leaves the tree untouched (no lock file, `build/` empty).
`tools/test_setup_preview` - the module the plan says the lock broke - passes alone (26 tests, 331 s;
its rc=1 in the parallel passes was the collision). The checkout's current leftovers
(`build/saguaro-qfn.{stamp,clean}`, `.saguaro-install.lock`) were removed; `build/` is empty and
git status is clean.

## Builds and the plan's other verifications

- CPU: `scratch/tmp144/build-top` (736/736 targets, `-DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF`)
  and `scratch/tmp144/build-qfn` (`-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`).
- HIP (`tools/hip_syntax_check.py`'s own configure, `--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`; the tool's 668+-file sweep stopped
  as the instructions require - only the changed files' database entries were run, via its own
  `entry_command`): of the 13 changed C++ files, 11 are not compiled by the HIP build's configure
  (test targets off), and the 2 that are - `tests/ds4_engram_reader_test.cpp`,
  `engines/qfn/src/core/pinned_shared_test.cpp` - pass `-fsyntax-only`. The other 11 have no HIP
  part to check: they are test-only translation units the HIP configure excludes.
- CUDA: no target touched. No `.cu` file changed, and the changed files are C++ test translation
  units no CUDA build compiles (host_loop_test's CUDA-adjacent source `runtime/mem/src/backend_cuda.cpp`
  is untouched and is compiled as C++ by the CPU build, which built and ran the target).
- The changed C++ targets were rebuilt and re-run after the fixes (ctest: 6/6 top-level passed,
  4/4 qfn passed; each program also run alone under a fresh TMPDIR - empty after).

## Left for the manager

- **GPU tests**: none of the fixed tests needs a card (all were run with both device variables
  emptied). The GPU-side work this branch cannot do here: the 8 engines/qfn targets that do not link
  with `SAGUARO_NATIVE_EXPERTS=OFF` (undefined `strata::kernels::cpu::act_quant_q8_1_avx1` and
  `q2_0_gguf_rows_multi_avx1{,_legacy}` from `expert_layout.cpp.o` - they need the ggml configure):
  `group_policy_test`, `pool_test`, `pool_cores_test`, `pool_stress`, `pool_affinity_test`,
  `expert_multi_test`, `expert_parity`, `q2_bitplane_parity`. None of the eight creates a temp
  folder (verified by reading them), so none is in the table above; they should be run once on a
  ggml-configured build.
- `sm61_join_off_test_hip`: the same source as the verified `sm61_join_off_test` (its HIP shape is
  `SAGUARO_USE_HIP` on one define); the HIP binary needs the ROCm build.
- **The five macOS-only tests that hardcode `/tmp`** - `tests/metal/slot_index_test.cpp`,
  `slot_metal_test.cpp`, `prefix_test.cpp`, `slot_state_test.cpp`,
  `engines/qfn/metal/tests/wrap_split_test.cpp`: not buildable or runnable on this Linux box, so
  not fixed here. They ignore TMPDIR like the six fixed ones did, and clean only on the happy path
  (their asserts abort); `prefix_test.cpp` has no removal at all - it leaves
  `/tmp/maya-test-slots-*` on every macOS run. The six fixed files are the pattern to copy.
- **The box's `tmpxft_*`**: not reproducible here - zero `tmpxft_*` files appeared under any
  controlled TMPDIR/HOME/XDG_CACHE_HOME across hundreds of runs, including the two chromium page
  tests (the suite's only font enumeration; fontconfig is the only thing that writes `tmpxft_*`, and
  it does so when its cache dir is not writable). `tools/page_check.py` now pins chromium's
  `XDG_CACHE_HOME` into the profile its `finally` removes (verified: the 13 + 35 page tests pass and
  leave nothing) - if the box's `tmpxft_*` came from that path, they end with this; if not, the
  source is the box's fontconfig setup, outside the tree.
- **The `org.chromium.Chromium.*` folders**: a harness artifact, not a test leak - chromium's
  singleton socket path (`<TMPDIR>/org.chromium.Chromium.XXXXXX/SingletonSocket`) exceeds the
  kernel's 107-char `sun_path` under a long TMPDIR, so chromium aborts and leaves the empty folder.
  With a short TMPDIR both page tests pass and leave nothing (verified: 13 tests + 35 tests, empty).
  The check tool's modules do not include them for this reason.
- **`test_bench`'s `cards.hold.d`**: also a harness artifact - the sweep pointed
  `SAGUARO_HOLD_DIR` inside the checked folder and the hold code created it there. The suite's own
  hold folder (`run_tests.py`'s `saguaro-tests-hold-*`) is removed at exit by this branch's fix, and
  the check tool points the hold folder beside the checked one. No test-side leak.
- **session_dir_test's cap flake**: pre-existing (the step-1 sweep caught the same failed check
  before any fix; ~1 run in 5 here, load- or timing-sensitive - the check measures real disk use
  through `folder_bytes`). Out of scope to fix (a product/timing question); the guards make it leave
  nothing, and the check tool reports it as "failed its own checks but left nothing".
- **park_numa_test / platform_numa_test**: fail on this host - they assume a single NUMA node and
  this box has two (the CI notes say so). Environmental; they leave nothing.

## Rules and process

`ref/RULES.md` binds; its 12-28 addition ("a test removes every folder and file it creates in /tmp,
even on failure") is what step 2 implemented for both languages. No path outside the worktree was
read, listed or written, except the venv python the plan names and the two toolchain paths the plan
names for the HIP configure (passed as the tool's arguments). `/tmp` itself was never touched, and
nothing was deleted there. No `cd`, no `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no
questions asked. Every commit added named paths only (the report with `git add -f`, as the house
excludes it); no Co-Authored-By/Claude-Session/Assisted-by lines; nothing pushed. Scratch (the
sweeps, the verification folders, the build trees) lives in the ignored `scratch/tmp144/`.