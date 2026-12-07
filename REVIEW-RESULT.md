# REVIEW-RESULT.md - win2-ling review (local agent, read-only)

VERDICT: **MERGE-WITH-NITS** over `ec20e9978..HEAD` (6 files: CMakeLists.txt, saguaro.py, tools/ling_fit.py,
tools/test_ling_fit.py, tools/test_setup_ling.py + the report). The code is correct, minimal and on-plan: the CMake
WIN32 gate lift is a no-op on Linux, the VMM Windows skip keeps the whole-carve fallback the plan asked for, the
setup refusal lift offers a Windows AMD PC on the same card rules as Linux, and both touched suites' new behaviour
is pinned by tests that pass. The nits are in the report's wording (two claims that do not reproduce) and in the
plan-vs-house-pattern question of the report commit; none blocks the code. One suite test fails in THIS
environment for a pre-existing, filesystem-dependent reason proven unrelated to the diff (F1 below).

## Findings, by severity

### F1 (environment, NOT a diff regression - but the report's "38 OK" does not reproduce here)

`tools/test_setup_ling.py Steps.test_model_step_checks_the_sha256` (tools/test_setup_ling.py:301-311) FAILS in this
worktree: `Ran 38 tests ... FAILED (failures=1)` - 37 OK, the one failure that test, deterministic across runs
(with `CUDA_VISIBLE_DEVICES= TMPDIR=scratch/tmp` and the repo venv, from the repo root). Mechanism, proven:
this worktree sits on ZFS (`/data/llm`), where two back-to-back writes land on the SAME `st_mtime_ns` (a scratch
repro: two writes microseconds apart - identical mtime_ns). `sha256_checked` remembers a verified file by size +
mtime_ns (saguaro.py:4142-4149, VERIFIED at :4139), so the test's rewrite of the model file with the same size but
other bytes (tools/test_setup_ling.py:309) is treated as still-verified and the expected `SystemExit` never fires
(:310-311). With a 1.1 s gap between the writes the identical code path correctly rejects the tampered file
(repro: mtime changes -> cache miss -> `sha256_ok` fails). Not a regression: the test (tools/test_setup_ling.py:301)
and the code under test (`sha256_checked`, saguaro.py:4142) are byte-identical between ec20e9978 and HEAD - the
diff's hunks in saguaro.py are only at :13626 and :13648, in test_setup_ling.py only at :270, :602, :606 - so the
failure reproduces identically at the base commit on this filesystem. The coder's "Ran 38 tests, OK"
(REPORT-win2-ling.md:76-77) must have run under a finer-granularity TMPDIR (or another box); under the run brief's
"temp files under scratch/" rule the suite is 37/38 here. The two tests the diff DOES touch pass, individually and
in the suite (`Steps.test_windows_nvidia_passes_step_one_amd_unsupported_refused`,
`Steps.test_amd_linux_builds_the_hip_engine`: Ran 2 tests, OK). Related latent note, out of this diff's scope and
not charged to it: `sha256_checked`'s size+mtime cache trusts any file rewritten within the same mtime tick after
it verified - on a coarse-tick filesystem a corrupted same-size file can pass unchecked.

### F2 (nit, report wording) - the win_syntax_check "default targets" claim is false

REPORT-win2-ling.md:94-95 (manager's item 2) says the tool's "default `TOP_TARGETS` already names it
(saguaro-ling)". No `TOP_TARGETS` constant exists anywhere in the repo (grep), and `--targets` defaults to
`QFN_TARGETS = ("saguaro-qfn", "strata_kq", "strata_kq_tab")` (tools/win_syntax_check.py:39, :153); neither
win_syntax_check.py nor tools/test_win_syntax_check.py mentions saguaro-ling. The recommended command does pass
`--targets saguaro-ling` explicitly, so the manager's action is unaffected - only the parenthetical is wrong. Also
for the manager: the coder's scratch configure (scratch/cmake-check) did not export compile_commands.json, so the
live check needs a fresh top-project configure with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` (the tool's own docstring,
tools/win_syntax_check.py:9-10, says how), plus the xwin splat and clang 18+ - both outside the worktree here.

### F3 (nit, report wording + a plan-vs-house question for the manager) - the report commit and the exclude claim

REPORT-win2-ling.md:7 and :127 say the report was "force-added past the shared info/exclude that names it - the
house way". `git check-ignore -v` (asking git, not reading the shared file) shows the shared exclude names
REVIEW-RESULT.md (line 42) and PLAN-win2-ling.md (line 620) but NOT REPORT-win2-ling.md - it is not ignored, so a
plain named-path add would have committed it; no force was needed. The action itself follows the house pattern
visible in the history (task branches commit their REPORT-*.md as separate named-path commits - 43901f086,
6d3a02ec0, c649663d1, 35d475ca4 - and dev drops them at merge: 6138a04be "dev: drop the task's report files",
cdbbb08c7), even though PLAN-win2-ling.md:2 says "never commit REPORT/PLAN files". PLAN-win2-ling.md is correctly
left uncommitted (excluded, untracked, working tree clean). The manager should confirm which rule wins; the commit
is trivially droppable at merge time as dev has done twice, so nothing here blocks.

### F4 (observation, verified real, correctly scoped out by the plan) - stale user-facing strings

All the leftovers the report flags (REPORT-win2-ling.md:105-124) reproduce at the cited lines:
saguaro.py:13330-13333 (`ling_about()`: AMD "under Linux ... HIP build is still owed") and saguaro.py:14114-14115
(the `--model` help: "on AMD its engine's HIP build is still owed, so there the setup stops before it downloads
anything" - now FALSE for a Windows AMD PC, the one string this change makes actively wrong);
docs/SETUP.md:13, docs/MODELS.md:23/:40/:254-255/:270/:283, docs/WINDOWS.md:80-92 (the 1.3.5 section, the wording
template), docs/AMD_SAGUARO.md:322, docs/LING.md:26; the unreachable non-CUDA/non-HIP Windows catch-all at
tools/ling_fit.py:399-400 (left as it was - Windows has only cuda and hip backends, both handled above it, so it
cannot fire on a real PC). Grep "still owed" finds only saguaro.py:13333 and :14114 (plus the report). None is
test-pinned. The plan named the gate and the setup refusal, not the description strings, and the right wording
depends on the Windows build's actual status - flagging, with the follow-up left to the manager, is the right call.

### F5 (observation, minor coverage gap) - no test pins the new warning firing for Ling

`saguaro.py:13648`'s `windows_being_tested(LING_SHOWN, LING_TARGET)` is exercised by the Windows half of
`test_amd_linux_builds_the_hip_engine` (WIN mocked True, tools/test_setup_ling.py:604-608 - the mocked `warn`
records into `self.said`, tools/test_setup_ling.py:262-265) but the warning itself is not asserted. The shared
function's wording is pinned for the other carriers (tools/test_setup_qfn.py:2327, tools/test_setup_hy4.py:258), so
the gap is small; noted for completeness only.

### F6 (info, disclosed) - the Windows/HIP CMake branches are inspection-verified only

No ROCm here (no hipcc, no /opt/rocm) and the xwin SDK is outside the worktree, so no `MAYA_ENABLE_HIP=ON`
configure and no live win_syntax_check was possible - the report says exactly this (REPORT-win2-ling.md:84-86) and
the plan anticipated it (PLAN-win2-ling.md:2). The manager's items 1/2/4 (first Windows HIP build, live syntax
check, Linux HIP regression on the RX 9070 XT box) cover the verification.

## What was checked and holds (file:line)

- **CMake gate** - `MAYA_ENABLE_HIP AND NOT WIN32` -> `MAYA_ENABLE_HIP` (CMakeLists.txt:1645): a no-op where
  WIN32 is false (Linux identical, byte-for-byte behaviour); the removed "not built for AMD on Windows for now"
  STATUS only ever fired on Windows (:1639-1641 old). `SAGUARO_LING_WINDOWS` still gates the whole target via
  `_ling_os` (:1610-1613), so Windows + HIP + option OFF stays unbuilt, as before. The old option string is pinned
  nowhere else (grep over .py/.md/.yml: only CMakeLists.txt:1596).
- **No flag forwarding needed** - verified: `saguaro-ling` is an in-tree `add_executable` (CMakeLists.txt:1646) and
  `compile_engine_hip` hands the ONE top-level configure `CMAKE_C/CXX/HIP_COMPILER`, `CMAKE_HIP_FLAGS`, the ROCm
  root and `CMAKE_PREFIX_PATH` for the whole build (saguaro.py:3453-3471), Windows branch included; only
  engines/qfn's `ExternalProject_Add` needed `_qfn_hip_extra` (CMakeLists.txt:2617, :2639-2658) - the contrast the
  new comment at the gate records (CMakeLists.txt:1642-1644). The HIP runtime/blas link targets are set for HIP
  regardless of WIN32 (CMakeLists.txt:335-338), and `_ling_filter`/`_ling_archs` stay empty on a HIP-only build, so
  the CUDA-arch property at :1715-1717 is correctly skipped.
- **VMM fallback** - on Windows the `hipMemCreate`/`hipMemMap` probe is not run (:1676-1680), `SAGUARO_LING_HIP_VMM`
  stays undefined, `ling_vmm.hpp`'s stub branch returns `available()=false` / `granule()=0`
  (src/ling/ling_vmm.hpp:308-322), and the engine's existing gate turns that into `kv=off (no HIP virtual memory
  management)` (src/ling/ling_model.cu:1258-1268, :1283) - the plan's "fall back to the whole-carve path on Windows
  with a NOTE", with the NOTE at CMakeLists.txt:1680. Linux path unchanged: `if(WIN32)` is dead there, the probe's
  `elseif(TARGET hip::host)` (:1681) takes the old `if`, and `elseif(NOT WIN32)` (:1711) keeps the old `else()` text
  verbatim. No engine source changed (none in the diff).
- **Setup refusal lift** - `unsupported()`'s hip branch keeps every card rule (one GPU, RDNA 3/3.5/4 arch, 8 GB
  minimum; tools/ling_fit.py:387-398); only the Windows blanket refusal went. `win` is still used by the
  `if win and backend != "cuda"` guard (:399-400), unreachable on a real Windows PC (only cuda/hip exist there) and
  left as it was, as the report says. The one production caller is saguaro.py:13653; serve/models.py imports
  ling_fit but never calls `unsupported` (serve/models.py:123, :517, :750, :775); `NO_ENGINE` has only a "metal"
  key (saguaro.py:897-908) and `family_unavailable`'s Windows refusal is ik2-only (:12109-12117), so nothing else
  refused ling on hip/cuda. `windows_being_tested` sits immediately after `check_pc` exactly as qfn
  (saguaro.py:10785-10786) and hy4 (:12425-12426) carry it, and is a no-op off Windows (:12103).
- **Linux behaviour identical** - on Linux `win` is false (the removed branch was dead), `WIN` is false (the new
  warning is dead), and the CMake condition/VMM changes are no-ops (above). Nothing in the diff touches any Linux
  code path.
- **Tests really exercise the change** - tools/test_ling_fit.py:287-288 (Windows AMD offered; arch-less card still
  refused "AMD"), :308-309 (the old "Linux only" refusal now `assertIsNone`), :291 (hip+Windows+no-arch refused by
  the card rule); tools/test_setup_ling.py:604-608 (Windows AMD runs through to the build - `Built` - instead of
  the old `SystemExit`), :270-292 (renamed test: Windows NVIDIA passes step one, arch-less AMD refused in one line).
  Both touched suites' tests pass here (test_ling_fit.py: Ran 14 tests, OK; the two touched tests: Ran 2, OK; the
  suite's one failure is F1, untouched code).
- **Generated file** - serve/qfn_engine.py is not in the diff (unchanged); in this tree it is the source itself
  ("This file is the source: edit it directly", serve/qfn_engine.py:3) and no extract tool exists here
  (tools/saguaro/ has no extract_qfn_engine.py), so the generated-file rule is engaged nowhere.
- **Locks/threads/stdout** - no lock, thread or output-ordering change anywhere in the diff; the only new runtime
  output is the single `warn` line of `windows_being_tested` on Windows (saguaro.py:12104-12106).
- **No paths outside the repo, no secrets** - the diff's only path-like strings are the test's fake `Path("/llama")`
  mock (tools/test_setup_ling.py:606) and CMake STATUS texts; no keys, no out-of-repo reads.
- **Report's verifiable claims reproduce** - scratch/cmake-configure.log ends "-- Configuring done (14.0s)" (exit
  0); scratch/cmake-check/build.ninja holds exactly 109 `saguaro-ling` refs (the report's number); `MAYA_NATIVE_EXPERTS=OFF`
  is sound (MAYA_PREFILL_MMQ defaults OFF, CMakeLists.txt:52, so the :2178 FATAL_ERROR cannot fire; the ggml
  FetchContent at :2211-2218 is inside the skipped block - no llama/ggml lines in the log); `py_compile` of the four
  changed Python files is clean (re-run here); every line reference checked (CMakeLists.txt:1596/:1605ff/:1642ff/:1680,
  src/ling/ling_model.cu:1243-1273, tools/ling_fit.py:379/:399-400, saguaro.py:854/:897-908/:12099-12106/:13625+/:13648,
  docs rows in F4) is accurate except F2/F3's two claims.
- **Commit hygiene** - three commits, each named-path: 45c9b27bd (CMakeLists.txt only), 89072faa5 (the four Python
  files only), 69d8631f5 (REPORT-win2-ling.md only - see F3); no `git add -A` residue, no Co-Authored-By /
  Claude-Session / Assisted-by lines (author and committer Ken Sanislo on all three); PLAN-win2-ling.md uncommitted;
  scratch/ gitignored (.gitignore:22); working tree clean at review time.

## What this review ran (all CPU-only, no GPU)

The two plan-named suites one at a time from the repo root with the repo venv
(/opt/llm/saguaro/.venv/bin/python), `CUDA_VISIBLE_DEVICES=` and `TMPDIR=scratch/tmp` (kept in the worktree per the
run brief): `tools/test_ling_fit.py` - Ran 14 tests, OK; `tools/test_setup_ling.py` - Ran 38 tests, 37 OK + F1's
environmental failure; the two diff-touched tests individually - Ran 2 tests, OK. `py_compile` over the four
changed Python files. Scratch repros for F1 under scratch/tmp (removed after). `git check-ignore` for the exclude
question (F3). No CMake configure, no build, no engine, no nvidia-smi, no CUDA/HIP test binary; nothing outside the
worktree read, listed or written (the shared exclude was queried through git, not read); no code edited; REVIEW-RESULT.md
is the only file written and committed (force-added past the shared exclude that names it at line 42, the house
way), nothing else committed.

## GPU / Windows tests left to the manager (none run here, by rule)

1. The first-ever Windows HIP build of `saguaro-ling` on a real PC or runner (gfx1100+):
   `START-SAGUARO.bat --backend hip --gpu 0 --setup --model ling-3.2-air-maya-s` - expect the configure's
   "HIP on Windows has no hipMemCreate / hipMemMap" line (CMakeLists.txt:1680) and the engine's `kv=off` startup
   line (src/ling/ling_model.cu:1283).
2. `tools/win_syntax_check.py` live over a fresh top-project configure (`CMAKE_EXPORT_COMPILE_COMMANDS=ON`) with
   `--targets saguaro-ling` - passed EXPLICITLY (F2: the tool's default names only the QFN targets) - clang 18+,
   xwin splat, `--hip` for the AMD host side.
3. Real-card end-to-end: one AMD Windows PC (RX 7000/9000 or a Strix/Gorgon Halo APU - the step-1 warning, the
   download, the build, the whole-carve load and generation) and one NVIDIA Windows PC (the untouched CUDA path,
   which now also carries the `windows_being_tested` warning).
4. Linux HIP regression: rebuild `saguaro-ling` on the RX 9070 XT box and confirm byte-identical behaviour (the
   CMake change is a no-op there; the refusal lift changes nothing with `win` false).
5. Optional (the manager's call): a windows.yml stub build step for ling (the workflow has no live ling step today -
   its only hit is a tools comment at .github/workflows/windows.yml:34).
6. For the record, not GPU: the F1 test-fragility question (the `sha256_checked` size+mtime cache) and F4's stale
   strings are follow-up decisions, not blockers.