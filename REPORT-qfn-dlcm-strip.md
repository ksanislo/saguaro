# REPORT-qfn-dlcm-strip - the Pascal -Xptxas -dlcm=ca flag kept out of engines/qfn (GitHub #30; 1.4.0 rc1 fix)

Base: saguaro/q1-int-14q (ca9a857fb). Branch: saguaro/q1-qfn-dlcm-strip. Four commits, plain messages, no
attribution lines:

- 2247ea0b5 - the fix: CMakeLists.txt, the global append out, a per-target block after the
  Maya targets' definitions in
- 6b0fa018a - the build-tree check: tools/check_qfn_dlcm.py + tools/test_check_qfn_dlcm.py + the
  tools/ci/build_matrix.sh wiring + tools/ci/README.md
- cd8444e3d - CHANGELOG.md, the 1.4.0 beta section's Fixed since beta.14 list
- 7fc7bfd69 - tools/ci/README.md, the stale "ExternalProject" phrase in the paragraph the check step joins

## What changed and why

**The bug (the plan's prose; ref-issue30.md is not in this tree - see open question 1).** Since beta.2
engines/qfn joins the top build with `add_subdirectory` (CMakeLists.txt:3554/3575 - it used to be an
ExternalProject), so the root's Pascal append of ` -Xptxas -dlcm=ca` to `CMAKE_CUDA_FLAGS` - #212's L1-caching
of global loads, measured on the Maya engines' decode GEMVs - reached every CUDA target of the build, engines/qfn
included. On two P40s the flag alone cost QFN ~5 %, decode and prompt reads alike (p40_down_q6 80 -> 81
registers loses a block per SM); 1.3.x built QFN as an ExternalProject and never got it.

**The fix (2247ea0b5, CMakeLists.txt only)** - the plan's preferred mechanism, the per-target property
(docs/design/arch14/arch14-kernel-libs.md:18 heads it):

- the detection block (CMakeLists.txt:253-275) keeps the sm_6x test but sets `_maya_pascal_dlcm` instead of
  `string(APPEND CMAKE_CUDA_FLAGS ...)`; its STATUS line now reads "(-Xptxas -dlcm=ca, per Maya target)".
  The append was the file's only use of CMAKE_CUDA_FLAGS (grepped: one hit tree-wide), so nothing else read it.
- a block after the Maya targets' definitions and before the sub-projects (CMakeLists.txt:3394-3410) applies
  `target_compile_options(<t> PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -dlcm=ca>)` to maya_core, maya_kernels,
  maya_engine, maya_prefill, maya, maya-ds4, maya-mm3, maya-hy4, ik2_kernels, saguaro-ik2, saguaro-ling,
  maya_mmq - each behind `if(TARGET ...)` (maya-mm3 / maya-hy4 are arch-filtered out of a 61-only build;
  maya_mmq exists only where the prefill MMQ library is configured). The genex keeps the flag off the HIP pass and off every C++ file.
- engines/qfn, the model families' libraries (nemochonk) and the test programs carry no flag on any configure.
  A Maya target's compile line on a Pascal build is byte the same as before: the option carries the flag string
  the append carried (verified on a minimal project, scratch/cto: both spellings and the global append generate
  the identical ninja FLAGS line).

**The build-tree check (6b0fa018a)** - the plan's "a ctest or tools/ check run in CI":

- tools/check_qfn_dlcm.py reads a configured build tree's own command database - `ninja -t commands`, what the
  plan names - and asks: a Pascal configure (CMAKE_CUDA_ARCHITECTURES naming an sm_6x, native resolved through
  CMAKE_CUDA_ARCHITECTURES_NATIVE) carries -dlcm=ca on every CUDA compile of every Maya target present, and
  none of it on saguaro-qfn's whole closure (strata, saguaro_kq, saguaro_kq_tab); any other configure carries it
  nowhere. An arch-filtered target is named, not failed; a tree with no CUDA in it SKIPs with 77. Exit 0/1/77.
- tools/ci/build_matrix.sh runs it after each leg's configure (the old leg is the Pascal one, the new leg the
  sm_75+ one): `<leg>-dlcm.log`, a SKIP named not failed, a FAIL failing the leg. The two-toolchain matrix is
  where a Pascal configure exists in CI - GitHub's runners have no CUDA toolkit (tests.yml: "no runner can build
  CUDA for sm_61"). tools/ci/README.md's build_matrix section names the step.
- tools/test_check_qfn_dlcm.py (13 tests, all pass) pins the cache reading and the Pascal test, both arms'
  verdicts on synthetic command databases including the two regression shapes (the #30 leak in saguaro-qfn's
  commands; a Maya target that lost the flag), and the pin that keeps check and CMakeLists together: the tool's
  Maya list IS the root CMakeLists' foreach list, and the global append is pinned out of it.

**CHANGELOG (cd8444e3d).** A "Fixed since beta.14" section at the top of the 1.4.0-beta section (the newest
position, as the release commits add sections): the P40 line - the ~5 % gone (issue #30; from beta.2), the flag
a per-target option of the Maya engines, the build-tree check naming the tool, and "No other build changes: an
sm_75-and-newer configure carried no flag before and carries none now."

## The checks (CPU only; no GPU, engine or nvidia-smi; the cards serve other work)

Toolchains on this box: CUDA 13.1 only (saguaro.py's nvcc_candidates: /usr/local/cuda{,-13,-13.1}; no 12.x
anywhere, /usr/bin/nvcc absent). llama.cpp at the pinned commit 3cf03257 fetched into scratch/llama.cpp (the
worktree carries no third_party/llama.cpp; the FetchContent default would have cloned twice).

**configure + build, CMAKE_CUDA_ARCHITECTURES=75 (nvcc /usr/local/cuda-13.1/bin/nvcc, -j 16, nice -n 10).**
Configure RC 0 (scratch/configure-75.log: "Saguaro: CUDA enabled, arch 75", no Pascal line - correct for 75).
Build: 414/414 edges, zero errors (scratch/build-75.log), every artifact: saguaro-glm, saguaro-ds4,
saguaro-mm3, saguaro-hy4, saguaro-ik2, saguaro-ling, qfn/saguaro-qfn, qfn/libsaguaro_kq.so,
qfn/libsaguaro_kq_tab.so. (Slow wall-clock - the box ran at load ~156 from other sessions' builds; the four
ds4_iq.cu edges took over an hour each under contention.) A no-op ninja re-run after: RC 0, nothing to do.

**Grep counts, =75** (scratch/dlcm-grep-counts.txt; `ninja -t commands <t> | grep -c -- -dlcm=ca`):
build.ninja FLAGS lines carrying -dlcm=ca/-Xptxas: **0**; saguaro-qfn **0**, strata **0**, saguaro_kq **0**,
saguaro_kq_tab **0**, maya **0**, maya-ds4 **0**, maya-mm3 **0**, maya-hy4 **0**, saguaro-ik2 **0**,
saguaro-ling **0**. A sm_75 configure carries the flag nowhere - as before the fix (the append fired only on an
sm_6x list).

**configure + build, CMAKE_CUDA_ARCHITECTURES=61 - the build half cannot run here; the command-database half
ran through a documented shim.** With the real nvcc 13.1 the configure itself dies: CMake passes
`--generate-code=arch=compute_61,code=[compute_61,sm_61]` to its compiler test and nvcc 13.1 answers
"Unsupported gpu architecture 'sm_61'" (reproduced on a minimal project, scratch/arch61; CUDA 13 dropped
Pascal). This is the standing machine gap bl24/bl38/bl51 recorded - "the sm_61 compile the tree owes since
1.2.5" (REPORT-bl51-cmake-native-arch.md open question 2, in the git history: a full sm_61 configure "needs a
CUDA 12.x host"). What unblocks it is a CUDA 12.x toolkit on the build host - not available here, and not
something to install under this run's rules.
  What I did instead, for the check's substance: scratch/nvcc61shim/nvcc - a wrapper that rewrites
  compute_61/sm_61 to compute_75/sm_75 in nvcc's argv only, so CMake's probes pass with the real nvcc. The
  tree's own CMake then makes every arch-driven decision for real from CMAKE_CUDA_ARCHITECTURES=61
  (scratch/configure-61.log: "Saguaro: CUDA enabled, arch 61", "Saguaro: Pascal (sm_61): global loads cached in
  L1 (-Xptxas -dlcm=ca, per Maya target)", "saguaro-qfn for sm_61;61 (engines/qfn's Pascal / Volta tier)");
  the generated build.ninja carries the real sm_61 gencode (242 compute_61 entries) - the shim touched no
  generated file. Nothing was built from it (a real sm_61 build needs the 12.x host; sm_75 objects labelled 61
  would prove nothing).
  **Grep counts, =61** (scratch/dlcm-grep-counts.txt): build.ninja FLAGS lines carrying -dlcm=ca: **77** (all
  Maya); saguaro-qfn **0**, strata **0**, saguaro_kq **0**, saguaro_kq_tab **0**; maya **55**, maya-ds4 **31**,
  saguaro-ik2 **5**, saguaro-ling **34** (transitive compile lines). Per target (the check tool's own counting,
  scratch/check-61.log): maya_core 2/2, maya_kernels 24/24, maya_engine 53/53, maya_prefill 55/55, maya 55/55,
  maya-ds4 31/31, ik2_kernels 3/3, saguaro-ik2 5/5, saguaro-ling 34/34, maya_mmq 20/20 CUDA compiles carry the
  flag; maya-mm3 / maya-hy4 absent (their sm_70+ filters - named, not failed); nemochonk_kernels / nemochonk_moe
  / nemochonk_mtp **0** (the plan scopes the flag to the Maya engines); the qfn side **0** everywhere. The check
  tool on this tree: **PASS** (scratch/check-61.log, rc 0). This is the issue #30 shape the plan's check asks
  for: the Pascal configure's `ninja -t commands saguaro-qfn` carries no -dlcm=ca while the Maya targets still
  do.

**The check tool on both real trees:** PASS at =61 (above) and at =75 (scratch/check-75.log, rc 0 - the flag
carried nowhere). **tools/test_check_qfn_dlcm.py: Ran 13 tests - OK** (python3 -m unittest, CPU only, temps
under scratch/). The plan names no test modules to run; this one tests the plan's own new check deliverable.

**CPU ctest** (scratch/build-cpu: no CUDA/HIP, -DMAYA_BUILD_TESTS=ON, -DMAYA_GGML_DIR=scratch/llama.cpp - the
CI cpu-ctest job's shape, .github/workflows/tests.yml:131-163): build 380/380 RC 0, then the ten EXCLUDE_FROM_ALL
programs by name (the CI job's list) RC 0, then `ctest --output-on-failure`: **152/153 passed**; the one
non-pass was glm_live_pf_test "(Not Run)" - its executable is EXCLUDE_FROM_ALL (CMakeLists.txt:1044) and is not
in the CI job's ten-target by-name list, so no build produced it. Pre-existing on the base branch (be41c8ea8
added the test and its registration without updating the CI list; this task's diff touches none of it - see open
question 4). Built by name and re-run: **1/1 passed**. Effectively 153/153. No card anywhere near it: a
CPU-only configure registers CPU tests only (the CI job hides the cards outright; this run had no CUDA in the
tree to register a GPU test with).

**HIP syntax check** (the plan's exact command): "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean
for gfx1201" - the tool's summary, no failed compile (it exits 1 only on one).

**check_non_linux** (--ggml-dir scratch/llama.cpp): **RC 0** - "33 of 33 source(s) checked (the Linux and
non-Linux worlds compile and define the same strata:: symbols)", "stub syntax: 15 of 17 ... 2 skipped",
"backend definitions: 642 entry point(s) ... all defined in every backend (CUDA, HIP, Metal)". The four SKIPs
are the tool's designed ones (stream.cpp's Darwin libc spellings, window.cpp / generate.cpp's Mac-SDK headers,
pool.cpp's Mac-approximation world - each named in its output; the qfn-metal CI job compiles them with the real
SDK). None of these files is touched by this task.

## GPU / card work left to the manager (none run here)

1. **The real sm_61 build** - the plan's =61 leg's build half, owed by any CUDA 12.x host (this box has none;
   CMake's compiler test refuses sm_61 on CUDA 13.1, verified). On the CI box or the P40's build host:
   `tools/ci/build_matrix.sh --only old --old-nvcc <CUDA 12.x nvcc> --llama-dir <checkout>` - its old leg
   configures for 60;61;70 and now runs tools/check_qfn_dlcm.py after the configure (the check is the plan's
   deliverable; the build is the compile proof). Or by hand: a CUDA 12.x `cmake -DCMAKE_CUDA_ARCHITECTURES=61
   -DSAGUARO_QFN=ON ...` + `ninja -t commands saguaro-qfn | grep -c dlcm` (expect 0) + the Maya targets'
   greps (expect the counts above).
2. **The P40 A/B** (the plan: "the P40 A/B on Paul is the manager's"): QFN decode + prompt speed on the P40s
   with the fix against the reporter's ~5 % (the flag was the cost; the answers are unchanged - a caching hint
   only), and the Maya engines' speed unmoved (they keep the flag byte for byte).
3. Optional, on the 12.x host: a Pascal configure's STATUS line "Saguaro: Pascal (sm_61): global loads cached in
   L1 (-Xptxas -dlcm=ca, per Maya target)" and `python3 tools/check_qfn_dlcm.py <build-dir>` -> PASS, closing
   what bl51's open question 2 asked for.

## Open questions

1. **ref-issue30.md is not in this tree.** The plan cites it as the reporter's evidence; it is in no worktree
   file and no git history (`git log --all -- '*issue30*'` empty, `ref/` absent). The plan's own prose carries
   the load-bearing numbers (two P40s, ~5 %, p40_down_q6 80 -> 81), so the work proceeded on those; if the file
   lives elsewhere, its numbers should be reconciled against this REPORT's.
2. **The =61 build arm - the BLOCKED.md judgment call.** The plan's Checks line names "=61 ... build" and this
   box cannot do it (no CUDA 12.x; the wall is nvcc's, predating this task, recorded by bl24/bl38/bl51). I did
   not write BLOCKED.md and stopped: the plan's work itself (the fix, the check, the CHANGELOG) and every other
   named check are fully runnable here and were run; the plan itself puts the Pascal hardware work on the
   manager ("No card time (the P40 A/B on Paul is the manager's)"); and the tree's history treats the sm_61
   compile as a standing manager-side debt, never a BLOCKED. The check's substance - the Pascal configure's
   command database - was produced here through the documented shim and passes; the build half is listed above
   with its exact commands. If the operator reads the instruction as covering this arm too, the facts for a
   BLOCKED.md are all in this section.
3. **Non-Maya CUDA targets lose the flag on Pascal builds** (nemochonk's kernels, the tests/*.cu programs): the
   global append carried it to them since beta.2; the per-target scope (the plan's: "the flag applies to the
   Maya engines' targets that #212 measured, NOT to engines/qfn") does not. They are not #212's targets and the
   design doc scopes the flag to the Maya engines; the tests' speed is irrelevant and nemochonk's Pascal tier is
   not a shipped claim today. If nemochonk ever ships on a Pascal card and its GEMVs starve, the same one-line
   addition to the foreach covers it.
4. **The CI cpu-ctest job's by-name list lacks glm_live_pf_test** (pre-existing, be41c8ea8): its full ctest run
   reports "Not Run" for it. Out of this plan's scope; flagged for whoever owns tests.yml.
5. **docs/design/arch14/arch14-kernel-libs.md** (the inventory the plan cites): left as it is - it is an
   INVENTORY snapshot whose file:line references this edit shifts, and the plan names no doc change. Its line 18
   row ("per-target property, not a global flag") is the direction this fix implements; the 1.4 rework's pass
   over the doc can mark it done.

## Notes on the run

- No GPU, no engine, no nvidia-smi; the ctest run was the CPU suite only (a no-CUDA configure registers
  CPU tests only); nothing touched a card, and no built binary was run on one.
- Nothing outside the worktree was read, listed or written except the two operator-named toolchain paths
  (/usr/local/cuda-13.1/bin/nvcc as the compiler; the HIP check's --rocm/--ggml arguments verbatim) and the
  network fetch of the pinned llama.cpp commit into scratch/llama.cpp (the worktree carries no checkout;
  FetchContent would have cloned it twice into the build trees).
- serve/qfn_engine.py untouched (the diff: CMakeLists.txt, tools/check_qfn_dlcm.py, tools/test_check_qfn_dlcm.py,
  tools/ci/build_matrix.sh, tools/ci/README.md, CHANGELOG.md - `git diff ca9a857fb..HEAD --stat`).
- Temp files and logs under scratch/ (git-ignored): build-75/, build-61/, build-cpu/, llama.cpp/, arch61/, cto/,
  nvcc61shim/, the configure/build/ctest/check logs and dlcm-grep-counts.txt.
- PLAN-qfn-dlcm-strip.md left uncommitted (the house rule the exclude list and bl51's report state); this
  REPORT force-added past the exclude that names it.