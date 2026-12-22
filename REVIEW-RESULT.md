# REVIEW-RESULT - qfn-dlcm-strip

Verdict: FIX-FIRST

The one ground: the plan's Checks line requires the =61 configure+build arm, and it was not run - it cannot run on
this host (no CUDA 12.x toolkit; CUDA 13.1's nvcc refuses sm_61, reproduced here). That is a missing tool the coder
cannot fix, so BLOCKED.md is written alongside this result for the manager. The diff itself is correct and complete:
the fix, the build-tree check, the CHANGELOG, and every other plan-named check are done, and I re-ran or re-derived
every one of them myself (results below). No correctness bug found. One report-accuracy nit and two out-of-scope
observations follow.

Rules checked: none touched

## Plan conformance (binding)

PLAN-qfn-dlcm-strip.md carries no numbered items; its requirements, each with status:

1. **The fix** - the Pascal `-Xptxas -dlcm=ca` flag kept out of engines/qfn, preferably as a per-target property
   (docs/design/arch14/arch14-kernel-libs.md heads there), else stripped from CMAKE_CUDA_FLAGS at the top of
   engines/qfn's CMake.
   **DONE (2247ea0b5)** - the plan's preferred mechanism. CMakeLists.txt:264-275 keeps the sm_6x detection but sets
   `_maya_pascal_dlcm` instead of the global append; the per-target block CMakeLists.txt:3403-3410 applies
   `target_compile_options(<t> PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -dlcm=ca>)` to the twelve Maya targets
   (maya_core, maya_kernels, maya_engine, maya_prefill, maya, maya-ds4, maya-mm3, maya-hy4, ik2_kernels,
   saguaro-ik2, saguaro-ling, maya_mmq), each behind `if(TARGET ...)`. The block sits after every one of those
   targets' definitions (CMakeLists.txt:1075-3250) and before the sub-projects (engines/qfn joins at
   CMakeLists.txt:3554/3575), so each target exists when the option is applied. The global append was the file's
   only CMAKE_CUDA_FLAGS use - grepped tree-wide (*.txt, *.cmake, *.sh, *.py, *.yml): the only remaining hits are
   the new tool's docs/tests and two comments. engines/qfn carries no flag on any configure.
2. **A build-tree check** (a ctest or tools/ check run in CI) that a Pascal configure's `ninja -t commands
   saguaro-qfn` carries no -dlcm=ca while the Maya targets still do.
   **DONE (6b0fa018a)** - tools/check_qfn_dlcm.py reads a configured tree's own `ninja -t commands` database (what
   the plan names), wired into tools/ci/build_matrix.sh:159-169 after each leg's configure (SKIP named not failed,
   FAIL fails the leg), documented in tools/ci/README.md. tools/test_check_qfn_dlcm.py pins the tool's Maya list to
   the CMakeLists foreach list and pins the global append out. I ran the tool on both real trees myself: PASS at
   =61 (scratch/rev-check-61.log: maya_core 2/2 ... maya 55/55, maya_mmq 20/20 carry the flag; maya-mm3/maya-hy4
   absent-named; saguaro-qfn/strata/saguaro_kq/saguaro_kq_tab 0) and PASS at =75 (scratch/rev-check-75.log: flag
   carried nowhere). This is the issue #30 shape the plan asks for, on a real Pascal command database.
3. **CHANGELOG line (1.4.0 Fixed).**
   **DONE (cd8444e3d)** - CHANGELOG.md, the 1.4.0-beta section's "Fixed since beta.14" list: the P40 ~5 % gone
   (issue #30), the flag a per-target option of the Maya engines, the build-tree check naming the tool, and "No
   other build changes" for sm_75+.
4. **Checks: configure + build twice - CMAKE_CUDA_ARCHITECTURES=75 and =61 (nvcc /usr/local/cuda-13.1/bin/nvcc,
   -j 16, nice) - and show the grep counts for both.**
   **=75 DONE, re-verified by me**: scratch/build-75 builds RC 0 (ninja), every artifact present
   (saguaro-glm/ds4/mm3/hy4/ik2/ling, qfn/saguaro-qfn, libsaguaro_kq.so, libsaguaro_kq_tab.so); grep counts all 0
   (build.ninja: 0 `-dlcm=ca`; per-target saguaro-qfn/strata/saguaro_kq/saguaro_kq_tab/maya/maya-ds4/saguaro-ik2/
   saguaro-ling: 0 each) - matching scratch/dlcm-grep-counts.txt.
   **=61 build MISSING - the FIX-FIRST ground.** It cannot run on this host: the real nvcc 13.1 refuses sm_61 at
   CMake's compiler test (I reproduced it on a minimal project, scratch/rev-arch61: "Configuring incomplete"), and
   no CUDA 12.x is installed (/usr/local holds only cuda/cuda-13/cuda-13.1). The command-database half I verified
   myself through the coder's documented nvcc shim tree (scratch/build-61): tools/check_qfn_dlcm.py PASS and the
   grep counts (build.ninja 77, all Maya; saguaro-qfn/strata/saguaro_kq/saguaro_kq_tab 0) reproduce
   scratch/dlcm-grep-counts.txt exactly. BLOCKED.md names the missing tool and the unblock path; the =61 build is
   listed for the manager in REPORT "GPU / card work left to the manager" item 1 with its exact commands.
5. **CPU ctest.**
   **DONE, re-verified by me**: `ctest --test-dir scratch/build-cpu --output-on-failure` -> 153/153 passed, RC 0
   (scratch/rev-ctest-cpu.log). The coder's one "Not Run" (glm_live_pf_test) is the pre-existing EXCLUDE_FROM_ALL
   CI-list gap (CMakeLists.txt:1044, added be41c8ea8, an ancestor of the base, untouched by this diff); the binary
   is in the tree (the coder built it by name), so my run passes it.
6. **HIP syntax check.**
   **DONE, re-verified by me** with the plan's exact command: `python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` ->
   RC 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (scratch/rev-hip-check.log).
7. **check_non_linux.**
   **DONE, re-verified by me**: `python3 tools/check_non_linux.py --ggml-dir scratch/llama.cpp` -> RC 0; 33/33
   sources, stub syntax 15/17 (2 designed SKIPs, each named), 642 entry points defined in every backend
   (scratch/rev-check-non-linux.log) - matching the coder's report.
8. **No card time (the P40 A/B on Paul is the manager's).**
   **HONORED.** No GPU, engine or nvidia-smi touched in this review; per the report, none in the coder's run either.
   The P40 A/B is left to the manager and listed in REPORT item 2.
9. **Commits on the local branch; plain messages, no attribution lines.**
   **DONE.** Five commits (2247ea0b5, 6b0fa018a, cd8444e3d, 7fc7bfd69, 64a8fd494); grepped: no Co-Authored-By /
   Assisted-by / Claude-Session lines. Push is the manager's job (REVIEW-BRIEF) - not a finding.

The one missing item (=4's =61 build arm) is FIX-FIRST per the brief's binding rule ("any required item missing ...
is FIX-FIRST ... whatever the reason given"). Its ground is a missing tool on the host, not a code defect, so
BLOCKED.md goes to the manager at once.

## Findings by severity

### Blocker (goes to the manager; BLOCKED.md written)

- **The =61 configure+build check arm (PLAN Checks line) cannot run on this host.** CMake's compiler test with
  /usr/local/cuda-13.1/bin/nvcc refuses `--generate-code=arch=compute_61,code=[compute_61,sm_61]` ("Unsupported gpu
  architecture 'sm_61'" - CUDA 13 dropped Pascal); I reproduced it on a minimal project (scratch/rev-arch61). No
  CUDA 12.x is installed (/usr/local: cuda, cuda-13, cuda-13.1 only). The command-database half - the issue #30
  shape the plan's check asks for - passes here through the coder's documented shim (tools/check_qfn_dlcm.py PASS,
  scratch/rev-check-61.log; grep counts reproduce scratch/dlcm-grep-counts.txt). Unblock: a CUDA 12.x host
  (the manager's CI box / the P40 build host) running `tools/ci/build_matrix.sh --only old ...` or the by-hand
  commands in REPORT item 1; or the manager accepts the arm as standing debt (bl24/bl38/bl51 precedent) and merges.
  Details in BLOCKED.md.

### Nits (no merge impact)

- **REPORT-qfn-dlcm-strip.md:34-36 (and the CMakeLists.txt:3401-3402 comment) claim a Maya target's Pascal compile
  line is "byte the same as before" / that the global append "generate[s] the identical ninja FLAGS line".** Not
  byte the same. I reproduced both spellings on a minimal project: the global append emits
  `FLAGS = -Xptxas -dlcm=ca "--generate-code=..."` (flag before gencode; scratch/rev-cto/b/build.ninja), the
  per-target option emits `FLAGS = "--generate-code=..." -Xptxas -dlcm=ca` (flag after; scratch/cto/b/build.ninja).
  The flag set and nvcc semantics are identical (independent options; same object code), so there is no functional
  impact - but the wording overstates and should not be read as a byte-level guarantee of the compile line. The
  coder's scratch/cto compared the two per-target spellings against each other, not against a global-append build.

### Observations (out of scope; not findings against this diff)

- **The CI cpu-ctest job's by-name list lacks glm_live_pf_test** (pre-existing, be41c8ea8, an ancestor of the base;
  CMakeLists.txt:1044 registers it EXCLUDE_FROM_ALL + add_test). My ctest run passes 153/153 because the coder
  built it by name. Flagged for whoever owns tests.yml (REPORT open question 4).
- **On a Pascal configure, non-Maya CUDA targets (nemochonk's kernels, tests/*.cu) lose the flag** the global
  append carried to them since beta.2. This follows the plan's wording ("the flag applies to the Maya engines'
  targets that #212 measured, NOT to engines/qfn") and the design doc's per-target scoping; the check tool pins the
  Maya list and deliberately excludes nemochonk (REPORT open question 3). Acceptable per plan; recorded.
- **docs/design/arch14/arch14-kernel-libs.md left as-is** (REPORT open question 5): an inventory snapshot whose
  line references this edit shifts; the plan names no doc change. Fine.

## Correctness / brief checks

- **Correctness bugs: none found.** The per-target block (CMakeLists.txt:3403-3410) is inert when
  `_maya_pascal_dlcm` is OFF/undefined (a non-Pascal or non-CUDA configure - the variable is set OFF at
  CMakeLists.txt:264 inside `if(MAYA_ENABLE_CUDA)` and only ON when an sm_6x arch is found, CMakeLists.txt:272);
  each target is behind `if(TARGET ...)`; the `$<$<COMPILE_LANGUAGE:CUDA>:...>` genex keeps the flag off the HIP
  pass and off every C++ file. The check tool's Pascal test (tools/check_qfn_dlcm.py:82-89, `^6[0-9]$` after
  suffix strip) mirrors the CMakeLists test and resolves native through the cache's own resolved list
  (tools/check_qfn_dlcm.py:64-79). Its qfn closure (saguaro-qfn + strata + saguaro_kq + saguaro_kq_tab,
  tools/check_qfn_dlcm.py:46) matches the saguaro-qfn custom target's dependencies (CMakeLists.txt:3555).
- **Behaviour with the feature OFF unchanged (byte-identical paths).** A non-Pascal configure carried no flag
  before (the append fired only on an sm_6x list) and carries none now - verified: scratch/build-75 (sm_75)
  build.ninja has 0 `-dlcm=ca` lines and every target's command database carries none (grep counts above;
  tools/check_qfn_dlcm.py PASS). On a Pascal build the Maya targets keep the same flag set (only its position in
  the FLAGS line - the nit above); non-Maya, non-qfn targets lose it per the plan's scope (observation above).
- **Locks / threads / stdout interleaving.** None introduced: the diff adds no concurrency; the check tool runs
  `ninja -t commands` sequentially (tools/check_qfn_dlcm.py:102-106) and prints one line per target; build_matrix.sh
  runs the check to its own log file then one summary line (tools/ci/build_matrix.sh:159-169).
- **Generated file.** serve/qfn_engine.py untouched (`git diff ca9a857fb..HEAD --name-only`: not in the change
  set). No generated file changed other than via its source + generator.
- **Tests exercise the change.** tools/test_check_qfn_dlcm.py pins the CMakeLists foreach list to the tool's
  MAYA_TARGETS (test_target_list_is_the_cmake_foreach_list, :185-190), pins the global append out and the
  per-target option in (:192-197), and pins both arms' verdicts on synthetic command databases including the two
  regression shapes - the #30 leak (:147-153) and a Maya target that lost the flag (:155-161). The assertions are
  real. I did not run it (the plan names no test module to run; the run rules limit me to plan-named modules) -
  read instead; the tool itself I ran on the two real trees (PASS, above).
- **No paths outside the repo, no secrets.** build_matrix.sh uses $TREE/$bd/$OUT; check_qfn_dlcm.py and its test
  use relative/scratch paths only; nothing in the diff hard-codes a host path or a credential.
- **No weakened assertions; no test changed from answered to refused/fails.** The diff adds no test modification -
  it adds a new tool and its new test file.