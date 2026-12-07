# REVIEW-RESULT.md - win2-tools (items F + G), diff ec20e9978..HEAD

**Verdict: MERGE-WITH-NITS** - no correctness bug found; two cosmetic nits (N1, N2) below. The change is
Python-only, three fixes + three test commits + the report, all Linux-identical by construction, and every
check the report claims was independently re-verified or re-run here.

## Scope reviewed

`git diff ec20e9978..HEAD`: 4 commits over 5 files - tools/qwen4_dayone.py (+18/-3), tools/test_qwen4_dayone.py
(new, 84 lines), tools/ds4/drafter_pack.py (+9/-1), tools/test_ds4_drafter.py (+28), REPORT-win2-tools.md.
Read against PLAN-win2-tools.md and REPORT-win2-tools.md.

## Verification performed (all CPU-only, no GPU, no engine run)

- **Correctness of the three fixes.** exe() (tools/qwen4_dayone.py:42-45) appends .exe only on
  `sys.platform == "win32"`; engine_default() (:48-50) and quantize_bin() (:199-205) go through it. The fix is
  real: step 5 gates on `engine.is_file()` at :315, which could never see saguaro-qfn.exe under the old bare
  default. default_lib() (tools/ds4/drafter_pack.py:169-173) picks ggml-base.dll on Windows, the --lib default at
  :183 flows into requant() at :190 unchanged. The quantize_bin() fallback keeps the old build-qwen4-first order
  and the same miss-behaviour (returns a path that may not exist, as before).
- **Linux behaviour unchanged (byte-identical paths).** On non-win32 exe() returns the bare name, so
  engine_default() yields the same string as the old inline default `str(ROOT / "build" / "qfn" / "saguaro-qfn")`
  (compare the diff hunk at tools/qwen4_dayone.py:230), quantize_bin() the same two probes with the same
  strings, and default_lib() the same `~/llama.cpp/build/bin/libggml-base.so` expansion (same folder, same
  expanduser, same str()). No other call site changes: saguaro.py's qwen4_dayone invocation (saguaro.py:11083)
  passes no --engine, and drafter_pack is invoked with --dir only (saguaro.py:8013), never --requant, so the
  changed default is not on any setup path here.
- **Tests exercise the change, host-independently.** Both new modules patch sys.platform in BOTH directions
  (win32 for the Windows side, linux for the bare-name side), so neither asserts on the host's own platform -
  needed because .github/workflows/windows.yml:101 runs `unittest discover -s tools -p "test_*.py"` on a Windows
  runner. The wiring test (tools/test_ds4_drafter.py's test_main_wires_the_default) patches DP.requant and checks
  main() hands default_lib()'s value through - it really drives the argparse default. test_setup_qwen4.py's
  DayOne class (tools/test_setup_qwen4.py:1526-1592) was re-inspected as the report says: its assertions touch
  none of the changed defaults (the dry-run outputs it checks never name the engine path or the quantizer).
- **Test runs here (repo venv, CUDA_VISIBLE_DEVICES=, one at a time, at HEAD).**
  `tools.test_qwen4_dayone`: **9 OK** (matches the report). `tools.test_ds4_drafter`: **11 OK** (matches).
  py_compile clean on all four changed files.
- **The plan's engine build, as claimed.** The artefacts are in the tree and git-ignored:
  scratch/build-win2-tools/qfn/saguaro-qfn exists, 108,629,656 bytes, stamped 2026-12-07 00:45 in
  scratch/build-win2-tools/QFN-BUILD.json (sm_75, cuda-13.1 nvcc, target saguaro-qfn), and build-engine.log's
  de-duplicated warning sites are exactly the nine the report names - layer.cpp 609/3255/3326/3618/3768,
  conversation_file.cpp 1395/1540, verify.cpp 3778, generate.cpp 17535 - none reachable from a Python-only
  change. The build was not re-run (its evidence is consistent; a Python-only diff cannot alter it).
- **Audit spot-checks.** The report's category claims hold where checked: the three sched_getaffinity sites carry
  the (AttributeError, OSError) fallback (tools/calibrate_ds4_tp.py:93, tools/calibrate_glm.py:130,
  tools/ds4/ref_gguf.py:437-438); both expert pools use an explicit spawn context (tools/ds4/ref_gguf.py:324,
  tools/ds4/ref_ernie55.py:422); maya_bench.py's /proc reads are all guarded (_detect_container :351-373 with
  per-read OSError guards, proc_said's comm read :432-435, cpu_load_now :533-545 falling back to getloadavg then
  None); the Windows desktop list is at :329-330 and the .exe-tolerant ENGINE_NAME at :345; saguaro.py's own
  Windows spelling is qfn_exe() at :930-933 ("saguaro-qfn.exe" if WIN); mm3/calibrate.py:40's TP gate uses the
  same sys.platform check the new code does. No fcntl, no os.fork, no signals, no shell=True in the named files
  (swept the diff and the two changed tools in full).
- **Generated file, locks, threads, stdout.** serve/qfn_engine.py untouched (the diff touches no serve/ file, so
  the generator rule is not engaged). No new locks, no nested acquire, no new threads or stdout writers - the
  diff adds only two pure name-picking functions and tests.
- **Paths and secrets.** No path outside the repo in any changed code line; the out-of-repo paths in the diff
  are inside REPORT-win2-tools.md's observations about pre-existing files (slot_api_image_test's LOG,
  maya_quant's --ggml defaults), not new code. No token/secret material; test_setup_qwen4's HF_TOKEN test is
  pre-existing.
- **Commit hygiene.** Each commit touches only its named paths (6548e99cc: the two qwen4_dayone files;
  3477c23f7: the two drafter files; 42a2dba92: the two test files; 4cf7f539c: the report alone). No
  Co-Authored-By / Claude-Session / Assisted-by lines in any of the four messages. Worktree clean; the build
  artefacts and build-engine.log are git-ignored (git check-ignore confirms).

## Findings

### Blockers

None.

### Nits (non-blocking)

- **N1 - missing EOF newline.** tools/test_qwen4_dayone.py ends at `unittest.main()` with no trailing newline
  (the diff's last line is "\ No newline at end of file"). Cosmetic; some linters flag it.
- **N2 - --lib help text now half-stale on Windows.** tools/ds4/drafter_pack.py:184 still reads
  `help="(--requant) libggml-base"` while the default it describes is ggml-base.dll on Windows. Disclosed in the
  report ("--lib keeps its help text"); a one-word help tweak would be exact, but the help is not wrong about
  what the library is.

### Info (no action)

- The report's "maya_bench.py:432-435" for proc_said points at the /proc/<pid>/comm read; the def starts at
  :422. Immaterial - the cited range is the guarded read the claim is about.
- default_lib()'s Windows name assumes llama.cpp's single-config (Ninja) bin/ layout; a multi-config generator
  would put the dll under bin/Release/ etc. The report discloses this as open question 1 with --lib as the
  override and the Windows PC as the confirmation - sound deferral.
- VERSION stays 1.3.5-dev with "(1.3.6)" read as the milestone tag - consistent with the 1.3.5 tasks'
  precedent the report cites; a release-commit matter, not this diff's.

## GPU / Windows tests left to the manager (none runnable here)

1. On a real Windows PC: tools/qwen4_dayone.py steps 4-5 - llama-quantize.exe found in build-qwen4/bin (or
   build/bin) and the --engine default resolving to build/qfn/saguaro-qfn.exe (the dry run prints the engine's
   path; a full run converts and quantizes).
2. On a real Windows PC: tools/ds4/drafter_pack.py --requant loading ggml-base.dll from a ~/llama.cpp build -
   and if that build used a multi-config generator, whether bin/Release/ needs an explicit --lib (open question 1).
3. windows.yml's discover run covers both new suites on the Windows runner without further action (both sides
   of every platform assertion are patched, verified host-independent here).
4. No GPU test is implied by this diff: no engine behaviour, no card use; nothing to re-run on cards.