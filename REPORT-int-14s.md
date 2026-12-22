# REPORT-int-14s - the 1.4 integration after int-14r: five branches, the review nits, the docs nits

Base: saguaro/q1-int-14r (766747284, = the `saguaro` remote's tip). Branch saguaro/q1-int-14s, worktree
/data/llm/saguaro-q1-int-14s. Every merge is --no-ff, in the brief's order. Nothing is pushed (the manager pushes).
The task papers (REPORT-*, REVIEW-RESULT) were git rm --cached in each merge commit. REPORT-int-14r.md is dropped
by 75c61b9cd. This report is the one tracked paper, committed last. VERSION stays 1.4.0-beta.14. No GPU was used.

## The merges (first-parent order)

1. 9ca8c9c3e  saguaro/q1-bench-port-out (ec5e7e469). Papers dropped (REPORT, REVIEW-RESULT). No conflicts.
2. ce8ecb345  saguaro/q1-hip-syntax-models-glob (2818a6b66). Conflicts in tools/hip_syntax_check.py and
   tools/test_hip_syntax_check.py. Both were resolved to HEAD. The branch hand-mirrors models/nemochonk's
   per-library CMake flags in variants(). On this base (hip-full-build-check, int-14r) the tool no longer has
   variants() or sources(): every compile comes from a real CMake configure's compile_commands.json, so
   nemochonk_kernels / -moe / -mtp get their CMakeLists' own defines and include dirs, which is the branch's goal.
   The branch's three tests test functions this base does not have. The merge records the branch and carries no
   diff beyond dropping its paper. The HIP check below shows models/ 17 of 17 clean.
3. 24c4ab175  saguaro/q1-models-docs-14 (6a8d34496). Papers dropped. No conflicts.
4. 01cafb24c  saguaro/q1-kv-stream-28672-14 (7499f5ef3). GitHub #31. No papers on the branch.
   engines/qfn/CMakeLists.txt and mtp.cpp auto-merged; the CUDA build compiles them and builds
   qfn/mtp_prefill_pass_test. The review (saguaro/q1-kv-stream-28672-review f79b2f71a) was MERGE-WITH-NITS. On the
   branch, S1 (degrade, not fail) is fixed by e0063983a, the rope_off finding by 5ccdcc9f0, and N1 / N2 by
   1169429e0. N3 (the test models the header, not MtpDrafter's wiring), N4 (CHANGELOG, done here) and N5 (the
   verifier's host_epoch_stamp audit) are noted below.
5. b7736ac69  saguaro/q1-mac-mtp-stable at e6b114256 only (the Metal window.cpp fix). The tip dc1e9d063 adds only
   REPORT-mac-mtp-stable.md, which stays out of the tree. No conflicts.

## The Metal fix (e6b114256): reviewed here, verdict MERGE

`push()` sets `d.barrier = !nb_` and then clears `nb_`. So a `nb_ = true` lets the next pushed dispatch run beside
the previous one, and it is used up by that push.

- The bug is real. In the old code, with `mtp_nextn_` (Qwen4-35B-A3B's NextN block, no indexer projection) and
  `full == false`, the `nb_ = true` after v_proj was never used up: the indexer GEMV was skipped, and so was the
  q_proj one. qsa_prep was then pushed with no barrier. It ran beside the K and V GEMVs and read
  kcur_ / vcur_ while they were still being written.
- The barrier is in the right place. Each `nb_ = true` now sits just before the GEMV it pairs: the indexer one
  inside `if (!mtp_nextn_)`, the q one inside `if (full)`. The explicit `nb_ = false` before qsa_prep is
  redundant, since push already left it false, but it is harmless and it documents the rule. qsa_prep is now
  always behind a barrier, so it waits for k / v / (idx) / (q).
- Both `full == false` paths are covered. There are three call sites: `mtp_prefill` (window.cpp:2762) and the
  two `mtp_draft` catch-up paths (:2815, :2838). All three reach the fixed block through `mtp_encode`.
- The other paths encode the same dispatch list as before: `!nextn` (Flash-Next, which has the indexer GEMV) and
  `nextn && full`. Their `nb_` sequence is unchanged.
- I looked for any other leaked `nb_ = true` in mtp_encode and found none. After qsa_prep come qsa_attn, merge,
  o_proj, the gr_read_m triple, the router gate, and then three shared GEMVs beside each other. moe_route sits
  behind a barrier. swiglu_prep runs beside moe_route, and it reads gsh_ / ush_, which finished before that
  barrier. moe_gu has a barrier. The shared down GEMV runs beside moe_gu, and it reads XH_ from swiglu_prep,
  which is done. The down GEMV, combine, the mixer, the head GEMV and argmax all have barriers. Every
  `nb_ = true` there is used up by the very next push, and nothing reads a buffer that its unbarriered
  neighbour writes. The `!full` early return comes right after qsa_prep, with `nb_` false.
- Not run: Metal cannot build here. check_non_linux (rc 0) SKIPs window.cpp in its stub-syntax phase, because it
  includes a Mac SDK header. So the changed lines were not compiled on this box. The qfn-metal CI job / the Mac
  build is owed.

## Fixes folded (one commit each)

- 0841fee00  bench-port-out N1 and N2. `_run_real_plain_bench` now runs with SAGUARO_BENCH_DIR unset unless the
  test passes `env_dir`. Checked with the variable set in the outer env: 96/96 pass, and no directory is created.
  `--bench-out <a file>` is now a named fail() line, where it used to be a FileExistsError traceback; one test
  covers it.
- 8b79e2132  models-docs-14 N2-N5 (NemoChonk Nano's file table), taken from the sha256-pinned header read
  (ref/gguf-headers-nemochonk.md on saguaro/q1-nc-n1-7-setup):
  - UD-Q4_K_XL is 53.38 GB in 2 shards and has the MXFP4 file's composition.
  - The mmproj is 1.83 GB, Q8_0.
  - The 3.53 GB MTP drafter now has a row.
  - On mortar, the experts not on the CPU lane are on the card, not on the SSD.
- 8ddeb98be  The MANAGER ADD docs nits:
  - docs/DIVERGENCE.md:125 says the SAGUARO_GLM_CPU_PIN override is deleted (auto only).
  - docs/SETTINGS-TOML.md and SETTINGS-1.4.md no longer list force_config as a setting; they say it is withdrawn
    (D-041) and ignored with one warning. The "20 settings" heading became "the settings people change most",
    because removing the bullet leaves 19.
  - CHANGELOG: a `<!-- TODO(rc cut) ... -->` marker under `### Saguaro 1.4.0`, not a date. The heading still
    matches serve/test_update's version regex.
- a557a771a  CHANGELOG 1.4.0: two bullets after the P40 one. #31, adapted from rel-1314's 1.3.x wording. The Metal
  drafter race (Mac, Qwen4-35B-A3B; Flash-Next and the main model were not affected).
- 75c61b9cd  REPORT-int-14r.md removed from the tree (test_repo_tidy).
- 29f536f2f  config/env_reads_allow.txt admits `tools/maya_bench.py SAGUARO_BENCH_DIR`. check_env_ban failed on
  it: bench-port-out added the env read and no review ran the ban. The plan asked for this env form. It is a bench
  tool's switch, like its allowlisted siblings SAGUARO_BENCH_ANYWAY and SAGUARO_BENCH_LOCK_OK. The file was
  regenerated with --write: one pair added, nothing else changed.
- eee5853c0  tools/hip_syntax_check.py takes --rocm / --ggml / --build-dir as absolute paths. A relative
  --build-dir broke the configure, because CMake's HIP test could not find the stand-in hip-lang config, and then
  crashed the error report (`log.relative_to(REPO)` ValueError). I found it running this check with
  `--build-dir scratch/hip-syntax`. Re-checked with all three relative: the configure completes. I stopped that
  run once compile_commands.json was written. 18/18 unit tests pass.
- 0f5b0aca1  tools/test_cfg7_completeness.py pins saguaro.py's new `--bench-out` as an action flag, next to the
  other --bench-* flags. The tools suite failed on it, because bench-port-out added the flag. Its review ran only
  tools/test_bench.py.

## The checks (CPU only; cards hidden; nice -n 10, -j 12; load 75-85 from other agents)

1. CUDA sm_75 build: rc 0, with no FAILED step. The configure is the stock line (`tools/build.py --print`: Ninja,
   Release, arch 75, MAYA_ENABLE_CUDA / MAYA_NATIVE_EXPERTS / SAGUARO_QFN, ggml at
   /data/llm/toolchains/llama.cpp-3cf03257, nvcc /usr/local/cuda-13.1) plus -DMAYA_BUILD_TESTS=ON, into the new dir
   scratch/build-14s. What was built:
   - `all` (779 steps).
   - The 297 qfn executable targets, i.e. int-14r's 296 plus qfn/mtp_prefill_pass_test, minus the same 10
     EXCLUDE_FROM_ALL benches (867 steps).
   - The 11 top-level test binaries ctest needs.
   qfn/saguaro-qfn links (117,773,368 bytes). It was never run.
2. CPU ctest (-j 4, cards hidden). By ldd: 376 CPU tests (int-14r had 375; the extra one is #31's
   mtp_prefill_pass_test), 149 GPU, 0 missing. Of the 376, 373 passed or skipped and 3 failed. All three are on the
   known list:
   - mm3_lane_test: ILLEGAL (AVX2 code on this AVX1 box).
   - ggml_tq_overlay: CMake script mode.
   - ple_reader_selftest: "no read was held back" / keep-alive timing, 1868 s. This is the known ple load class.
   ple_reader_stress (144 s), pool_tasks_test (1002 s) and async_log_test all passed this time. mtp_prefill_pass_test
   passed.
3. HIP syntax check (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml <toolchain> --arch gfx1201 -j 12`, the
   default build dir): rc 0. "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6
   of 6, src/ 186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201". That is 612 files, the
   same set as int-14r. The run with a relative --build-dir is the bug fixed by eee5853c0.
4. tools/check_non_linux.py --ggml-dir <toolchain>: rc 0. 35/35 sources. Stub syntax: 15 of 17 compile. The two
   skips are the stream.cpp and window.cpp ones int-14q recorded. The window.cpp skip means the Metal fix was not
   compiled here. Backend definitions: 642 declared / 564 called / all defined.
5. check_env_ban: rc 0 after 29f536f2f, "3129 reads, all in the allowlist (2278 pairs)". Before that fix it failed
   on SAGUARO_BENCH_DIR.
6. gen_* --check: gen_env_switch_table, gen_kernel_registry, gen_region_map, gen_settings_doc and
   gen_tuning_table all rc 0.
7. Serve suite (/opt/llm/saguaro/.venv python, the NVML stub, module by module, 144 modules, 4 at a time): 144/144
   rc 0. 2533 tests, 24 skipped, no failure. The two load flakes int-14r recorded did not show here.
8. Tools suite (tools/run_tests.py on the same python): 4076 tests in 1893 s, 85 skipped, 3 failed.
   - test_rename_upstream RealTree x2: the known pair. Their --check output against int-14r's tree differs only in
     line numbers and in 3 more files read; the count is "changed: 54 internal" in both.
   - test_cfg7_completeness: `--bench-out` was unpinned. Fixed by 0f5b0aca1, and the module now passes.
   test_repo_tidy passed: REPORT-int-14r.md had already been dropped, and this report was not yet committed. By
   construction it flags this report once it is committed, as it did int-14r's. The suite ran before eee5853c0 and
   0f5b0aca1. Their modules were re-run afterwards, all OK: test_hip_syntax_check, test_cfg7_completeness,
   test_bench, test_maya_bench_compare, test_maya_hip, test_repeatable_switches, test_repo_tidy.

## Owed (not folded: not one-liners, or the manager's call)

- bench-port-out O1-O5. O1: `--compare`'s .bench-builds work folder stays under ROOT. O2: `--report` reads ROOT's
  files only. O3: an unreadable Saguaro 503 body means the run goes on, with the quiet check as the net. O4: the
  health-key list. O5 is satisfied: test_maya_bench_compare and test_maya_hip pass, both alone and in the suite.
- hip-syntax-models-glob N1 / N2 are moot, because the commented code is not on this base.
- models-docs-14 N1: the MXFP4+BF16 row (59.9 GB, BF16 dense) matches no published file. The BF16-dense offer is
  the manager's call; then re-derive the row from nc-n1-7's tools/nemochonk/models.json. O1 / O2 (the notice
  wording and the Glimmer size rounding) are for ship time.
- kv-stream-28672 N3: no test covers MtpDrafter::prefill's wiring; the header test covers only the model. N5: audit
  Verifier's `host_epoch_stamp()` if the verifier gets a new capture site.
- mac-mtp-stable: the Mac build of the merged tree (Metal compile + the drafting repeatability check). Its report
  (dc1e9d063) also records an open window-width / timing near-tie cause.
- docs/SETTINGS-TOML.md's over-allocation section still describes the CTX-3 planner as one that "stops the load".
  The CHANGELOG (and 1.3.10-rc5 on) says it warns. That is a wording pass outside this nit.
- From int-14r, still open: hip-full-build-check nits 1-3 and 6, p9 nits 2-3, bench-hold-unloaded nits 1 and 3
  and O4-O5, p40 N3/N4, mu-6a S1 plus the Metal-guarded direct seam calls, rel-140-notes M2 (the CHANGELOG's greedy
  "under investigation" cause, before rc1) and N1 (the date, now a TODO marker).

## GPU / card work left to the manager (none run here)

- The 149 GPU-linked ctest entries, among them #31's GPU paths, and the first run of the saguaro-qfn built here.
- #31 on a card: a long prompt with MTP drafting under a host K/V remap. The P40 on Windows with --kv-resident is
  the reported case. SAGUARO_KV_HOST_PREFIX=1 forces the recapture path; per review N2 it cannot reproduce the P40
  fault itself. Prompt speed with MTP should be unchanged; that is not measured.
- mac-mtp-stable: the Mac build plus its fresh-start repeatability check (Qwen4-35B-A3B, drafting on).
- bench-port-out's three card checks (its review): the bench beside llama-swap, --bench-out on a production
  install, the quiet check with a real Saguaro behind llama-swap.
- hip-syntax-models-glob: a real gfx1201 HIP build and link of nemochonk_kernels / -moe / -mtp on mortar.
- Quiet-box reruns of ple_reader_selftest (and ple_reader_stress, which passed here).
- Everything int-14r lists under its GPU section is still open.
