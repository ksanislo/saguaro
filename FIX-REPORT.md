# FIX-REPORT - win-setup-clangcl (the review: REVIEW-RESULT.md, diff ec20e9978..HEAD)

The review's one blocker (F1) and both nits (N1, N2) are fixed - one commit each, below, plus this report.
Nothing else in the review's checklist needed a change. No GPU was run for any of it: the checks are CPU-only
(the plan's test module, mocked; and the two CMakeLists blocks the review could not see from Python, run under
`cmake -P` in script mode). The real-PC and other GPU / Windows checks are the manager's, listed at the end.

## F1 (BLOCKER) - clang-cl never reached the engines/qfn sub-build on modern GPUs - FIXED, review option (a)

What was wrong (the review's finding, confirmed): ExternalProject does not pass CMAKE_C_COMPILER /
CMAKE_CXX_COMPILER down to a sub-build by itself, and the top CMakeLists forwarded them to the qfn_engine
ExternalProject only inside the Pascal / Volta branch `if(_qfn_old AND NOT _qfn_new)`. `_qfn_new` is ON for
every arch that is not a bare number < 75, so on a Turing-or-newer card - every current NVIDIA GPU - the
engines/qfn sub-build configured itself fresh in the vcvars64 environment, picked cl.exe, its clang-cl feature
flags (keyed on `CMAKE_CXX_COMPILER_ID STREQUAL "Clang"`) never fired, and generate.cpp - the saguaro-qfn
binary's main source - was still compiled by cl: the exact failure this change exists to fix. The report's
stated reason it should work ("ExternalProject passes the two compilers down by default") was a false claim
about CMake; the 12-08 hand build worked because it set CC / CXX in the environment, which the sub-build's
compiler detection honours - the -D flags on the top configure line alone did not reach it.

What changed (commit 30d8b6866):

- CMakeLists.txt: the forwarding moves out of the Pascal / Volta branch into
  `if(WIN32 OR (_qfn_old AND NOT _qfn_new))`, right after the CMAKE_CUDA_HOST_COMPILER block
  (CMakeLists.txt:2586-2594), so the top project's C and C++ compilers go into `_qfn_extra` - and from there
  into the sub-build's CMAKE_ARGS - on every Windows arch list, and elsewhere only on the all-pre-Turing list,
  exactly as before. The Linux / Mac outcome is byte-identical: the same two flags, in the same position in
  `_qfn_extra` (the branch appends nothing else to it), and a modern Linux list still forwards nothing. The
  Windows all-pre-Turing case - the one that worked through the branch's own append - gets the same flags from
  the one block, with no duplication (one append site, pinned by a count assertion).
- saguaro.py: compile_engine's Windows comment (saguaro.py:3215-3219) no longer claims the ExternalProject
  "takes the two compilers from the top project" by itself; it names the real mechanism - the top CMakeLists
  forwards them on Windows, ExternalProject does not pass them down by itself.
- The check the review asked for, because the Python tests could not see it (tools/test_setup_clangcl.py,
  QfnSubbuildForwarding, tools/test_setup_clangcl.py:187): the real forwarding block is extracted from
  CMakeLists.txt and run under `cmake -P` (system cmake 3.31.6, script mode - no configure, no compile, no
  GPU, no CUDA). A Windows modern-GPU arch list - F1's case, `_qfn_new` ON with no `_qfn_old` - now forwards
  clang-cl for C and C++; the Windows and the Linux all-pre-Turing lists forward as before; a Linux modern
  list still forwards nothing (the sub-build keeps self-detecting there, as it always did). Alongside, the
  structural pins: the block sits outside `if(_qfn_old AND NOT _qfn_new)`, the two compilers are appended
  exactly once in the CUDA branch, and `${_qfn_extra}` still reaches CMAKE_ARGS. Move the block back into the
  branch or delete it and these tests fail loudly - the failure mode the 17 original tests could not see.
- The review's option (b) - set CC / CXX in compile_engine's build environment, the 12-08 hand build's way -
  was NOT taken: option (a) keeps the mechanism explicit and visible on the generated qfn_engine configure
  line, and it is what the new cmake -P check exercises; (b) would leave it implicit in the environment. Both
  keep the 12-08 split (the engine's C++ by clang-cl, nvcc's host by cl): the Windows QFN line still names no
  -DCMAKE_CUDA_HOST_COMPILER (pinned by test_cuda_s_host_code_stays_cl_on_windows).
- vision-qfn.exe is not affected (the review: compile_vision_qfn configures engines/qfn/tools/vision directly,
  so its -DCMAKE_C/CXX_COMPILER flags already applied) - nothing changed there.

## N1 - find_clang_cl read ProgramFiles - FIXED (commit 521ebfea4)

What changed: find_clang_cl (saguaro.py:3137) reads ProgramW6432 first - the 64-bit Program Files on any
Windows bitness - and falls back to ProgramFiles, then the literal default, then PATH. Under a 32-bit (WoW64)
Python, ProgramFiles resolves to 'C:\Program Files (x86)' and a 64-bit LLVM under 'C:\Program Files\LLVM'
would have been missed, dropping to PATH; on a 32-bit Windows, where ProgramW6432 is unset, ProgramFiles (and
the literal) take over as before. Tests: ClangClFound's find() now patches both keys, so a real ProgramW6432
cannot leak into the mocked tests on a dev PC; two new tests pin the WoW64 case and the key precedence
(test_wow64_python_still_finds_the_64_bit_llvm, test_program_w6432_wins_over_program_files).
docs/WINDOWS.md's 'C:\Program Files\LLVM or PATH' stays accurate - ProgramW6432 is C:\Program Files on
64-bit Windows - so no doc change. Every find_clang_cl call site is Windows-gated (check_pc inside `if WIN:`,
compile_engine's `if WIN and target == QFN_TARGET`, compile_vision_qfn's `if WIN and ...`, tools/build.py's
`if SG.WIN and a.backend == "cuda"`), so Linux / Mac behaviour is untouched.

## N2 - the second clang-cl feature-flag block re-appended flags - FIXED (commit 0f2d299b3)

What changed: engines/qfn/CMakeLists.txt's closing clang-cl pass (the block from the merged q1-win-builtins
branch) collected the flags to add and appended them unconditionally, so expert.cpp and q2_avx2.cpp carried
-mavx512vnni / -mavx512vbmi / -mf16c / -mfma (and -mfma / -mf16c) twice - harmless to clang, but the line
said them twice. The flags to add now go into `_add`, and each is appended only when the file's options do not
carry it yet (engines/qfn/CMakeLists.txt:2745-2759, `if(NOT _flag IN_LIST _o)`). The net flag set per file is
exactly what it was; the files the P6 block leaves at a bare /arch: level (iq_avx512.cpp, nvfp4_avx512.cpp,
tq_avx512.cpp and the AVX2 / AVX set) still get the whole set, as before.
Test: ClangFeatureFlagDedupe (tools/test_setup_clangcl.py:267) runs the real append loop, extracted from
engines/qfn/CMakeLists.txt, under `cmake -P` - with the project's own cmake_minimum_required(VERSION 3.24)
ahead of it, so CMP0057 / IN_LIST behaves as in the real build (bare script mode defaults it OLD and the loop
does not run): the expert.cpp and q2_avx2.cpp cases come out duplicate-free with the complete set, and a bare
/arch:AVX512 file gets every flag.

## Tests run - all CPU-only

- tools/test_setup_clangcl.py - the module the plan names - run after each fix and once more at HEAD:
  17 OK before -> 22 OK (F1) -> 24 OK (N1) -> 27 OK (N2, at HEAD: `Ran 27 tests ... OK`). No GPU, no engine,
  no nvidia-smi, no network; WIN and the which/where probes are mocked; the cmake -P checks use the system
  cmake 3.31.6 in script mode only.
- py_compile clean: saguaro.py, tools/test_setup_clangcl.py, tools/build.py.
- Not run here: any engine, CUDA or HIP binary, and any Windows build - this box has no GPU work to do, no
  Windows, no clang-cl and no nvcc on PATH. The manager's list is below.

## Not changed, and why

- REPORT-win-setup-clangcl.md's false claim (its lines 23-26, that ExternalProject forwards the compilers
  'by default'): left as the historical record of that report; the correction lives here and in
  compile_engine's comment. The claim is moot now - the forwarding is explicit and pinned.
- host_compiler_defs' docstring sentence "engines/qfn's ExternalProject inherits these from the top project":
  pre-existing (it is in the base ec20e9978), about the POSIX path, and not flagged by the review; touching
  it would risk the Linux behaviour the review verified as byte-identical. (The clause this branch added to
  the same docstring - "the engine's C++ is clang-cl's - see find_clang_cl and compile_engine" - is accurate
  after F1.)
- The OFF paths: untouched, as the review verified - every edited block is Windows- or QFN-gated, and the
  Linux / Mac and non-QFN Windows configure lines are still pinned by test_linux_and_mac_lines_are_unchanged
  and test_the_other_windows_targets_keep_visual_studio.
- serve/qfn_engine.py and engines/qfn/serve/server.py: not touched, no regeneration due - the engines/qfn
  changes are CMake-only (the review confirmed the same).

## For the manager - the GPU / Windows checks not run here

1. The real-PC stock build on the mortar win11 VM - the end-to-end confirmation of F1 on real hardware:
   `START-SAGUARO.bat --setup --model qwen3.8-flash-next` (and qwen4). On a Turing-or-newer card, watch that
   engines/qfn's configure line carries the clang-cl pick (build/qfn's CMakeCache.txt: CMAKE_C_COMPILER and
   CMAKE_CXX_COMPILER = ...\clang-cl.exe), that generate.cpp compiles with clang-cl, and that
   saguaro-qfn.exe comes out. Before this fix this was expected to FAIL on such a card (cl + generate.cpp's
   'lambda class type redefinition'); it should now pass. The build is compile-only; running the engine is
   the manager's call.
2. A pre-Turing (Pascal / Volta) Windows PC, if one is to hand: the same build - that path worked before the
   fix through the branch's own append; confirm no regression (the flags now come from the one WIN32 OR
   block; the cmake -P tests pin the logic, a real build confirms it end to end).
3. `--check` on that PC: with LLVM absent (the winget problem line for the qfn / qwen4 families) and present
   (the ok line). N1's ProgramW6432 key only matters under a 32-bit Python, which docs/WINDOWS.md does not
   support - nothing extra to do.
4. The merged engines/qfn changes under a real MSVC / clang-cl compile - tools/win_syntax_check.py or the
   merge's CI - specifically the CPU kernel files with N2's de-duplicated flag set (expert.cpp, q2_avx2.cpp,
   iq_avx512.cpp and the rest): the net set is unchanged, a compile confirms.
5. Optional, cheap: a Linux QFN rebuild (the T4 box) - the forwarding moved but the outcome is identical; the
   configure log should show engines/qfn receiving -DCMAKE_C/CXX_COMPILER only on an all-pre-Turing arch
   list, as before.

## Run constraints honoured

No GPU runs (no CUDA / HIP test binaries, no engine, no nvidia-smi); everything inside the worktree, relative
paths only; the test module's own temp files are its established tempfile pattern, cleaned up by the tests,
and scratch/ was left empty; only the plan's test module was run, one at a time; serve/qfn_engine.py was not
hand-edited; named-path commits (git add of the changed files only, never -A), no attribution lines; this
report is force-added past the shared exclude that names FIX-REPORT.md - the house way the branch's REPORT
commit (10ce254c9) set, against the plan's 'never commit REPORT' and this run's 'commit it'.