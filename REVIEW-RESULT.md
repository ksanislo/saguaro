# REVIEW-RESULT.md — port-glm-hc3-deadlock (review of ec20e9978..HEAD, 2026-12-08)

**Verdict: MERGE-WITH-NITS** — the two code commits are a faithful, byte-identical port of upstream PR #1545
(303c5e839 + 7dfbda196) onto saguaro/dev ec20e9978; the CUDA build is clean with zero new warnings; the repo's
CPU gates pass. One script-hygiene nit (N1) should be fixed before the manager relies on `MODE=test`'s PASS —
it can print a false PASS on the repo's one bitwise test — and two report inaccuracies (N2, N3) that change no
conclusion. No blocker in the shipped code. No GPU was run by this review (no binary, no engine, no nvidia-smi;
the CPU gates and `ctest -N` listings below are the extent of it).

## What was reviewed

`git diff ec20e9978..HEAD` — four commits, each touching only its named path (verified with `git show --stat`):

- **6cdaac926** `include/maya/hip_compat/cuda_runtime.h` +1: `#define cudaLaunchCooperativeKernel
  hipLaunchCooperativeKernel`, in the PR's exact spot (after `cudaLaunchHostFunc`, before `cudaMalloc` —
  cuda_runtime.h:104, diffed against pr1545.diff's hunk).
- **92af4d4d3** `src/kernels/cuda/glm_fast.cu` +29/-11: `coop_barrier_launch()` (glm_fast.cu:6096-6104) after
  `hc_mode`; `hc_rows`' one-launch branch (glm_fast.cu:6119-6122), `hc()`'s mode-3 branch (glm_fast.cu:6130-6132)
  and mode-2 branch (glm_fast.cu:6134-6137) take it; refusal says once on stderr and falls through to the
  barrier-free `hc_kernel` path (glm_fast.cu:6139-6141).
- **fe9e3a7a6** `scratch/port-glm-hc3-deadlock/run.sh` +382 (the manager's card script, force-added past
  scratch/, the house way).
- **386ec89a4** `REPORT-port-glm-hc3-deadlock.md` +185 (force-added past the shared REPORT-*.md exclude per the
  run's operator instruction, the recorded precedence; the PLAN stays uncommitted — `git ls-files` confirms).

No attribution lines in any of the four (checked `git log --format='%(trailers)'`). `serve/` untouched —
`serve/qfn_engine.py` not engaged, nothing owed to `tools/saguaro/extract_qfn_engine.py`. No CHANGELOG line
(the merger's, house practice). No new env read anywhere in the diff, so `tools/test_repeatable_switches.py`
is genuinely unaffected (it scans `getenv("SAGUARO_...")` read positions, test_repeatable_switches.py:25 — the
port adds none).

## Verified independently (file:line)

1. **Port fidelity — byte-identical.** The sorted `+`/`-` lines of this port's two-file diff vs
   `scratch/port-glm-hc3-deadlock/pr1545.diff`'s: identical (my comparison, saved as
   `scratch/port-glm-hc3-deadlock/review-{pr,mine}-lines.txt`); counts match (+30/-11 actual lines: 32/13 with
   the four `+++`/`---` headers). The one tree difference the report discloses is real: pr1545.diff:76-77 shows
   upstream's `hc()` carrying an `n_embd > 4096` `shape_refused` guard our tree does not — not this port's, and
   correctly left as ours (our `hc()`, glm_fast.cu:6127-6142, goes straight to the mode checks).
2. **The cited landmarks all exist where the report says.** `grid_barrier` glm_fast.cu:2457, `hc2_kernel` :2470,
   `hc3_kernel` :2705, `hc3_rows_kernel` :2714, `HC_THREADS = 256` :2341, `coop_barrier_launch` :6096, the three
   call sites :6121/:6132/:6136; callers `gf::hc`/`gf::hc_rows` at src/core/glm_fast_path.cu:8164/8237,
   src/core/glm_rows.cu:383/399/487, src/core/glm_window.cu:961 — all plain stream calls.
3. **No hc-family launch inside a graph capture** (the report's applicability claim). The only capture in the GLM
   path is src/core/glm_dflash.cu's 3-part draft graph (`cudaStreamBeginCapture` at :1661, the three
   `capture_seg` bodies at :1682-1689); their lambdas (`emit_pre` :1579, `emit_post` :1596, `emit_tail` :1625)
   call only `gf::mv` and the drafter's own kernels — no `gf::hc`/`hc_rows` anywhere inside. (The report cites
   "glm_dflash.cu:1660" — off by one and without the `src/core/` prefix; see N3.) No other file in the GLM path
   captures.
4. **Behaviour with the port's "off" state (the pre-port path) is unchanged by construction.** A successful
   cooperative launch runs the identical kernel on the identical grid, block dim (`dim3(HC_THREADS)` = the old
   `<<<..., HC_THREADS, ...>>>`), shared memory (0) and arguments (`&aa`/`&b` point at copies of the same
   `HcArgs`/`HcBatch` the old `<<<>>>` passed by value) — glm_fast.cu:6097 vs the removed launches in 92af4d4d3.
   The kernel bodies, `hc_mode`'s checks (:6059-6088) and the `hc_kernel` fallback (:6139-6141) are untouched.
   The only behavioural change is the refused-launch path: it falls through to the barrier-free path instead of
   deadlocking — the bug being fixed. Error handling is equivalent-or-better: `cudaLaunchCooperativeKernel`
   returns launch errors synchronously (the old `launch_check`'s job, glm_fast.cu:5487-5494, is report-and-count,
   never fatal) and `cudaGetLastError()` at :6099 clears the sticky error so a refusal cannot poison a later
   check.
5. **Locks/threads/stdout.** No locks acquired anywhere in the change; the said-once flag is a function-local
   `static std::atomic<int>` (:6100-6102) — race-free, no nested acquire. The refusal line goes to stderr once;
   the pre-existing "glm rows:" line (glm_fast.cu:6114-6116) still prints before the cooperative attempt, so on a
   refusal it can say "in one launch" while the run falls back per row — upstream's own behaviour, disclosed as
   the report's open question 6, not fixed per port-EXACTLY. Correct.
6. **The build evidence checks out.** `scratch/port-glm-hc3-deadlock/build.log` ends `[46/46] libmaya_kernels.a`;
   `build-engine.log` ends `[84/84] saguaro-glm`; the binary is 98,086,128 B and `nm -D` shows
   `U cudaLaunchCooperativeKernel@libcudart.so.13` (re-verified). `base_glm_fast.cu` is byte-identical to
   HEAD~2's `glm_fast.cu` (re-verified), and `base_w.txt` vs `port_w.txt` are warning-identical modulo the file
   name (re-verified with a normalized diff — 6x #177-D + the #549-D prof_h line, both ways). The recovered
   source report is identical to both f39bb5dcd and 44e0be4bf's `REPORT-up-maya-1207.md` (re-verified).
7. **The gates re-run here (CPU-only, one at a time).** `tools/check_hip_compat.py` (venv python,
   `CUDA_VISIBLE_DEVICES=`): rc 0, "every CUDA name and header the HIP build compiles has a mapping".
   `tools.test_hip_compat`: Ran 5 tests, OK (16.3 s). `bash -n run.sh`: clean. `MODE=dry run.sh`: rc 0, writes
   nothing.
8. **run.sh's dependencies are real.** `health_status` exists in `tools/card_tests/health.sh:21`; `serve.server`
   takes `--config`/`--port` (serve/server.py:11820/11831) and reads `cfg["exe"]` (:3093); the DONE regex is
   identical to `tools/card_tests/dflash_vs_mtp.py`'s `DONE_RE` (group 1 = generated, group 4 = decode_ms, and
   run.sh's parser uses exactly those — run.sh:192-198); `glm_rows_kernels_test` is a real test target
   (CMakeLists.txt:774-779, gated on `MAYA_BUILD_TESTS AND MAYA_ENABLE_CUDA`) and `tests/glm_rows_kernels_test.cu`
   compares `gf::hc_rows` against per-row `gf::hc` bitwise (:137-138) — it really exercises the changed launches
   (both sides now go through `coop_barrier_launch`). The PYTHON fallback and the kill-the-port-holder cleanup
   trap match the house card-script convention (`tools/card_tests/glm_pinned_start.sh:51`,
   `ds4_w4a8_kl.sh:99-104`). The production port (5812) and an occupied port are refused (run.sh:78, :173).
   `write_test_config` drops `api_key` and rewrites exe/log/slot-dir under OUT (run.sh:101-117) — no secret
   leaves, no write outside OUT. No paths outside the repo in the committed diff (the `/opt/llm/saguaro/.venv`
   reference is the house's own, on the manager's machine).
9. **The switch decision (none, ON unconditionally) is sound per the plan's rule.** No arithmetic moves, so a
   successful launch is bit-identical by construction; the fallback only replaces a deadlock (upstream #1447);
   upstream ships no switch; the survey's grading is "correctness fix (same intended tokens)". The plan's
   "prove with the repo's exact tests" is the two GPU items the plan's own "No GPU runs" forbids here — they are
   the manager's (below), and the script's ab mode falsifies the claim with exit 2 on any token diff. The honest
   caveat stands: a REFUSED launch's `hc_kernel` bits can differ from hc3's — the refusal grep (run.sh:232, :321)
   discriminates that case, and on an idle card the count should be 0.
10. **License.** NOTICE.md:3-7 already credits Project Maya and Strata with their MIT notices kept unchanged —
    the report's "no separate NOTICE paragraph" reasoning holds (same as the #7884 port's).

## Findings by severity

### N1 (script, the top nit — fix before the manager trusts `MODE=test`)

`run.sh`'s `mode_test` (:327-335) checks only `[ -d "$BUILD_DIR" ]`, and its default `BUILD_DIR`
(`scratch/build-port-glm-hc3`, run.sh:73) is the porter's **TESTS=OFF** build: `CMakeCache.txt:921` says
`MAYA_BUILD_TESTS:BOOL=OFF`, and its `CTestTestfile.cmake` registers 112 tests — none of them
`glm_rows_kernels_test` (gated at CMakeLists.txt:774). `ctest -R "^glm_rows_kernels_test$"` against a build dir
with no matching test exits **rc 0** printing "No tests were found!!!" — verified here two ways: an empty
scratch project (`scratch/review-ctest-empty`, rc 0) and `ctest -N` over the real dir ("Total Tests: 0", rc 0,
ctest 3.31.6). So `MODE=test` with the defaults prints **"PASS: glm_rows_kernels_test (the cooperative-launch
rows produce hc()'s bits)"** having run nothing — a false PASS on the one on-card proof of the port's
bit-identity claim. Mitigations that keep this a nit, not a blocker: the script's own header (:43-44) and the
report (§4, §7) both say BUILD_DIR must be configured `-DMAYA_BUILD_TESTS=ON`; the `mode_build` flow does
configure that way (run.sh:341); ctest's "No tests were found!!!" lands in the log right before the false PASS;
and the primary exactness gate (`MODE=ab`) does not depend on BUILD_DIR at all. One-line fix: before the run,
`ctest --test-dir "$BUILD_DIR" -N -R "^glm_rows_kernels_test$" | grep -q "glm_rows_kernels_test" || fail "..."`
(or fail when the test binary is absent). Related, same failure class, loud not silent: `mode_build` builds
`--target maya` only (:350), which does not build the test executable — pointing `MODE=test` at that dir fails
with the test registered but its binary missing (ctest fails, mode_test fails loudly). The manager should build
the test target too (`cmake --build ... --target glm_rows_kernels_test`) or just run the header's recipe.

### N2 (report §4 — inaccurate warning attribution, conclusion unchanged)

"the engine build's 8 warnings are all in glm_fast_path.cu" is not what `build-engine.log` shows: of its 8
lines containing "warning", 3 are pre-existing g++ `-Wmissing-field-initializers` warnings in
`src/program/generate.cpp` (:1634/:1785/:1853), 3 are nvcc warnings in `src/core/glm_fast_path.cu`
(#549-D :5845 twice — the TU compiles twice — and #177-D :10737), and 2 are "Remark: The warnings can be
suppressed" lines. The substantive claim holds — neither file with a warning is touched by the port, and the
changed TU's warnings are proven identical pre/post (finding 6) — but the sentence should read "all in files the
port does not touch (glm_fast_path.cu and generate.cpp), none in the changed TU".

### N3 (report nits, no consequence)

- §0 cites "glm_dflash.cu:1660's 3-part draft graph": the capture is in `src/core/glm_dflash.cu`
  (`cudaStreamBeginCapture` at :1661, the three `capture_seg` bodies at :1682-1689) — off by one line, directory
  prefix omitted. The claim itself is verified (finding 3).
- §4's "the same 7 warnings (6x #177-D unused + 2x #549-D prof_h)": 7 unique warning lines but 8 instances (the
  prof_h line carries count 2) — the sets are identical either way, which is the point.
- run.sh:96's Q1 says `"Fizz"`/`"Buzz"`/`"FizzBuzz"` in double quotes while `dflash_vs_mtp.py:46-47`'s
  `CODE_PROMPT` uses single quotes, though the comment (:95) calls them "the dflash_vs_mtp pair". Harmless: the
  questions only need to be fixed across the arms, and they are (Q2 is byte-identical).

## GPU tests for the manager (none run here — listed per the run's rule)

All from `scratch/port-glm-hc3-deadlock/run.sh`, on the boxes named:

1. **T4 sm_75 (4x) — the primary class** (GLM DFlash2 is served here, docs/SPEEDS.md's 4x-T4 row's GLM cell
   17.3/364): `MODE=ab` (before/after arms alternating, REPEATS 2, the two greedy questions — exactness via
   answer-identity with exit 2 on any diff, speed via the DONE lines' decode tok/s, plus the "cooperative launch
   refused" count, expect 0 on an idle card); `MODE=test` — `glm_rows_kernels_test` from a
   `-DMAYA_BUILD_TESTS=ON` build (see N1 for the trap and the fix); `MODE=stress` — the survey's S8 recipe
   (ROUNDS x PAR concurrent STRESS_MAXNEW-token requests, the first half cut mid-stream, then /health + a final
   question), post-port binary only unless `ALLOW_BEFORE_STRESS=1` (the pre-port binary is the one that can pin
   the card, upstream #1447 — the manager's explicit choice).
2. **RX 9070 XT gfx1201 — build only**: `MODE=build BUILD_KIND=hip BUILD_ARCH=gfx1201` — the first real HIP
   compile of this change (upstream never compile-tested the mapping; this box has no ROCm). GLM is not served
   there (SPEEDS.md's GLM column), so no exactness/speed applies.
3. **P40 sm_61 — build only**: `MODE=build BUILD_KIND=cuda BUILD_ARCH=61` with a CUDA 12.x toolkit (CUDA 13
   refuses sm_61). GLM not served there; the change is arch-neutral (cooperative launch is sm_60+).
4. **Mac Metal — N/A**: CUDA/HIP sources only.

## What this review ran (CPU-only)

`tools/check_hip_compat.py` (rc 0), `tools.test_hip_compat` (5 OK), `bash -n` + `MODE=dry` on run.sh (rc 0),
`ctest -N` listings (rc 0, "Total Tests: 0" on the default BUILD_DIR — the N1 evidence), an empty scratch cmake
project's `ctest -R` (rc 0 — the N1 evidence), and the file comparisons above. No GPU binary executed, no engine
run, no nvidia-smi. The plan names no test module; the two gates run are the repo's own CPU checks for the
changed header, named by the report. Scratch evidence (`review-{pr,mine}-lines.txt`, `review-ctest-empty/`)
stays uncommitted under `scratch/`, the house way. No sub-agents; relative paths only (plus the allowed venv
python); nothing outside the worktree read, listed or written.

**Recommendation:** merge the two code commits as they stand (byte-identical to upstream, clean build, gates
pass); apply N1's one-line guard to run.sh before the manager's `MODE=test` run; the N2/N3 report wording can
ride along or be left to the merger. The CHANGELOG 1.3.6 line is owed at merge (the report's §6 Q3 substance is
sound). The PR is OPEN upstream — re-diff against `pr1545.diff` if it is amended before merge.