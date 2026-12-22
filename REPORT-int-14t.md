# REPORT-int-14t - the 1.4 integration after int-14s: five branches, the review nits, the manager's two docs calls

Base: the local saguaro/q1-int-14s at 1929e4d48 (not pushed). Branch saguaro/q1-int-14t, worktree
/data/llm/saguaro-q1-int-14t. Every merge is --no-ff, in the manager's order. Nothing is pushed. The task papers
(REPORT-*, REVIEW-RESULT, BLOCKED) were git rm --cached in each merge commit. REPORT-int-14s.md is dropped by
5c9feb9db. This report is the one tracked paper, committed last. VERSION stays 1.4.0-beta.14. No GPU was used.
batch-slots-regrow and gdn-groups-keep-rows are left out, as briefed.

## The merges (first-parent order)

1. 0758aa564  saguaro/q1-card-hold (009c1ded4). The review is MERGE-WITH-NITS, with R1-R6 folded on the branch.
   No papers. Two conflicts:
   - CHANGELOG.md: the 1.4.0 bullets from both sides are kept.
   - saguaro.py bench(): bench-port-out (in HEAD) reworked the port probe and added out_dir, while card-hold split
     bench() into the checks plus the hold and `_bench_held()`. Resolved as HEAD's probe (health_is_saguaro,
     port_notes, anyway resolved before it), followed by card-hold's ProcessHold around `_bench_held()`.
     `_bench_held()` now also takes out_dir and port_notes, because both are read after the split.
   - An ast pass found no unbound name in either function. tools.test_bench, tools.test_card_hold and
     tools.test_cfg7_completeness pass: 144 tests.
2. 4507337f6  saguaro/q1-win-far-small-14 (e7dfab150). The review is MERGE-WITH-NITS, with N1 and N5 folded on the
   branch. No papers. CHANGELOG conflict: both bullets kept. check_win_macros.py is clean over this tree (1458
   files), so nothing that int-14s or card-hold brought in uses an SDK macro word.
3. d6538c2d9  saguaro/q1-qfn-dlcm-strip (136050249). The fix commits come in whole; the review commit's papers
   (BLOCKED.md, REPORT, REVIEW-RESULT) are dropped. CHANGELOG conflict: the branch was cut from int-14q, so it put
   its line under a "Fixed since beta.14" heading and still carried the "Changed since beta.14" P40 entry that
   int-14r had folded into 1.4.0. No beta.14 heading comes back; the #30 line is now a shortened 1.4.0 bullet.
   The review's one nit is folded (3cb5362c5). The =61 build arm is owed, and runs on Paul.
4. 6fef108de  saguaro/q1-g3-baseline-tag-build (5c45760ed). The review is MERGE-WITH-NITS. Paper dropped, no
   conflicts. N1 and N2 are folded (c05e2d6ab).
5. 84959dcfd  saguaro/q1-metal-draft-default-off (d606d2337), D-056. Paper dropped. The CHANGELOG conflict was the
   same beta.14-heading case. The line is merged with int-14s's Metal drafter-race bullet into one 1.4.0 bullet,
   because "drafting is repeatable" next to "off until a determinism fix lands" read as a contradiction. Reviewed
   here (below).

## metal-draft-default-off: reviewed here, verdict MERGE (one observation for the manager)

- **The default flips only on Metal.** The diff's code touches only Mac paths: `set_up_qwen4_mac` (its two draft
  rules, the compiled/resident one and the streamed one) and `set_up_qwen4_compiled_metal`'s setup line. On the
  same platform, the Models page's Drafting hint changes for `backend == "metal"` only. The `--drafting` help also
  names the Mac. The PC (CUDA / HIP / Pascal) setup paths, the catalog's `drafting` flag, the engine and the tuning
  tables are unchanged. The PC config tests in tools/test_setup_qwen4.py are untouched and still pin `--mtp`.
- **An explicit setting still turns it on.** With `--drafting on`, the old rule applies and drafting runs when the
  catalog flag is set and every expert is on the GPU or streamed. The new test_compiled_path_drafting_on pins
  `--mtp <shard 1>` both resident and streamed. A quant with a separate drafter file stays undrafted even when
  asked, as before. A hand-added `--mtp` in a config still drafts, since the engine is unchanged. `--drafting
  measure` (the default with `--yes`) now also means off on the Mac. That matches "off by default".
- **Docs and CHANGELOG say so.** METAL.md's Qwen4 Drafting paragraph, MODELS.md's DMTP note, the Models page hint,
  the setup line, the `--drafting` help, and the CHANGELOG bullet all cover it.
- **Observation for the manager (product call).** `--update` has no migration that touches `--mtp`, so a Mac config
  written by a 1.3.x or beta setup keeps its `--mtp` and keeps drafting after an update to 1.4.0. Only a new or
  re-run setup writes the new default. The CHANGELOG bullet now says this. If D-056 should also cover the Mac
  that is already installed, either re-run that Mac's setup after the update, or add a one-function `migrate_*`
  that drops `--mtp` from `backend == "metal"` Qwen4 configs. The coder's open question 3 is the reverse case and
  holds: a re-setup of an old config drops `--mtp` unless `--drafting on` is given.
- Not run: no Mac build or run. The change is Python plus one JS line; the setup tests cover it.

## Fixes folded (one commit each)

- 3cb5362c5  qfn-dlcm-strip nit: the CMakeLists comment no longer claims the compile line is byte-identical. The
  flags are the same, but the option now comes after the gencode flags.
- c05e2d6ab  g3-baseline-tag-build N1: the add_executable fallback matches the exact name, `(?![\w.-])`. N2:
  other_build_paths' docstring now says a QFN build_dir can be None (Mac, standalone). N3 was prose in the dropped
  report.
- 8607e7dce  tools/test_bench.py: the real-bench harness points SAGUARO_HOLD_DIR at its temp root. Since
  card-hold, bench() takes a card hold. tools/run_tests.py gives the suite a private hold folder, but running
  `python -m unittest tools.test_bench` directly wrote brief real all-card holds into the box's
  /tmp/saguaro/cards.hold.d. I saw this once on the first run here; the holds were released, and production
  (v1.3.x) does not read them. A re-run with the variable unset left the folder untouched.
- ef65fd7ee  The manager's calls on int-14s's owed items:
  - NemoChonk Nano's MXFP4+BF16 row is dropped (no published file), and the two fit-table cells that named it no
    longer do.
  - SETTINGS-TOML.md's CTX-3 bullet now says the planner reports a failing config and the load goes on: a WARNING,
    not a stop.
- 5c9feb9db  REPORT-int-14s.md removed from the tree.

## The checks (CPU only; cards hidden; nice -n 10, -j 12)

1. **CUDA sm_75 build:** rc 0, with no FAILED step. The configure is the stock line plus -DMAYA_BUILD_TESTS=ON,
   into the new dir scratch/build-14t, nvcc /usr/local/cuda-13.1. It built `all` (779 steps), then the 297 qfn
   executables (int-14s's set, the same 10 benches left out; 867 steps), then the 11 extra test binaries.
   qfn/saguaro-qfn links (117,773,368 bytes); it was never run. tools/check_qfn_dlcm.py over this build tree
   passes: arch 75, no -dlcm=ca in any Maya or qfn target, 0 hits in build.ninja.
2. **CPU ctest** (-j 4, cards hidden, a private SAGUARO_HOLD_DIR): 376 CPU / 149 GPU by ldd, 0 missing. 373 passed or
   skipped, 3 failed, all known:
   - mm3_lane_test: ILLEGAL (AVX2 code on this AVX1 box).
   - ggml_tq_overlay: CMake script mode.
   - ple_reader_selftest: "no read was held back" / keep-alive timing (the ple load class).
   ple_reader_stress, pool_tasks_test (1104 s) and async_log_test passed.
3. **HIP syntax check** (rocm-7.1-syntax, gfx1201, -j 12): rc 0. engines/qfn 264/264, ggml 56/56, models/ 17/17,
   runtime/ 6/6, scratch 6/6, src/ 186/186, tests/ 75/75, tools/ 2/2.
4. **check_non_linux:** rc 0. 35/35 sources. Stub syntax 15 of 17, with the known stream.cpp and window.cpp skips.
   Backend definitions: 642 declared / 564 called / all defined.
5. **check_env_ban:** rc 0, "3136 reads, all in the allowlist (2280 pairs)". **gen_* --check:** all five rc 0.
   **check_win_macros:** clean (1458 files).
6. **Serve suite** (venv python, the NVML stub, a hold folder under scratch/, 144 modules, 4 at a time): 143/144
   rc 0. 2545 tests, 24 skipped. The one failure is serve.test_starting.RealStart's last-good note, read from a
   module running beside it. Re-run alone, with its own hold folder, it passes 24/24 (see Owed).
7. **Tools suite** (tools/run_tests.py): 4147 tests in 1711 s, 85 skipped, 2 failed. Both are the known
   test_rename_upstream RealTree pair. test_repo_tidy and test_cfg7_completeness pass. The suite ran on the tree
   at 5c9feb9db, which is HEAD apart from this report.

## Owed

- The Mac --update case above (D-056 on an installed Mac).
- qfn-dlcm-strip: the =61 configure and build arm, and the P40 A/B, on Paul (the manager's). The review's
  observations: the CI cpu-ctest list lacks glm_live_pf_test; non-Maya CUDA targets lose the flag on a Pascal build,
  by the plan's design.
- win-far-small N2-N4: the guard's std::min / `<windows.h>` spelling coverage, the Win32 A/W API macros, and false
  positives in non-Windows code.
- card-hold R5: deploy the guard in front of mangonel's llama-swap llama.cpp profiles (`card_hold.py guard --`),
  and create /run/saguaro (the setup's root step) on the hosts. Until then a hold in the /tmp fallback binds only
  the same account's starts (R2's warning says so).
- g3-baseline-tag-build observations: a stale `<build>/qfn/CMakeCache.txt` on a 1.4 Linux install; bash-4 syntax in
  tools/card_tests/ik2_kv_start.sh and lost_read.sh.
- serve/test_starting.RealStart reads the repo's own last-good note. Run beside other modules it can read another
  test's note; it failed once here, run 4 at a time, and passed 24/24 alone. It needs a test-isolation fix.
- Everything int-14s and int-14r listed as owed is still open. models-docs N1 and the SETTINGS-TOML wording are now
  done.

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries, and the first run of the saguaro-qfn built here.
- card-hold: a real hold against production on mangonel, and on mortar under systemd (exit 75,
  RestartPreventExitStatus); the `guard` in front of llama-swap's llama.cpp profiles (R5).
- qfn-dlcm-strip: the =61 build and the P40 A/B on Paul.
- win-far-small: the Windows CUDA and AMD builds.
- g3-baseline-tag-build: the Mac's `--compare <tag>` and layer_pause.sh under bash 3.2 on the Mac.
- metal-draft-default-off: a Mac setup with and without `--drafting on`, plus the --update question above.
- Everything int-14s lists under its GPU section is still open.
