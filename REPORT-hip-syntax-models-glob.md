# REPORT-hip-syntax-models-glob

Base: saguaro/q1-int-14o (44f97cb49), branch saguaro/q1-hip-syntax-models-glob. Plan: PLAN-hip-syntax-models-glob.md
(tools/hip_syntax_check.py's source glob to walk models/*/ with each family's CMakeLists include dirs, fix whatever
new files fail on gfx1201, unit test for the file list, commits on the local branch). No ref/ directory present.

## The plan's premise, checked against the base

One point of the plan's premise was stale at the base commit: the sweep already walked models/. sources() had
carried "models" since nc-n0-10 (ecb6ce787) put back the models/ sweep the n0-7 merge's --theirs had dropped
(63ec85aca's engines/qfn commit already called the list "the src/ + models/ trees"), and variants() had a
models/nemochonk arm. What the arm carried, though, was not the family's CMake flags, and that is the work the
plan's parenthetical actually asks for ("each family's include dirs from its CMakeLists, as the tool does for
src/"):

- the arm gave EVERY models/nemochonk/*.cu `-DNEMOCHONK_MOE_GPU=1 -I models`. Against models/nemochonk/CMakeLists.txt
  that matches none of the family's three GPU libraries:
  - nemochonk_kernels (its NEMOCHONK_KERNELS_GPU_SRC: kernels/{gdp,gdp_chunk,mm,hc,dsa,dsa_launch,mqa,mqa_launch}.cu)
    takes models/ PUBLIC and, on the HIP build, NEMOCHONK_BACKEND_HIP=1 PUBLIC - not NEMOCHONK_MOE_GPU;
  - nemochonk_moe (moe/moe_gpu.cu) takes NEMOCHONK_MOE_GPU=1 PUBLIC over models/ + third_party/ggml;
  - nemochonk_mtp (mtp/mtp.cu) links both libraries, so it carries both defines over both include dirs.
- the consequence was that the sweep compiled the family's kernels WITHOUT the backend define their own dispatch
  reads (gdp_chunk.cu:1378's `#if defined(NEMOCHONK_BACKEND_HIP)` branch, gdp_chunk.hpp:100-109's tier table),
  i.e. it checked the CUDA path of those files under a HIP compiler - and gave moe_gpu.cu's define to files that
  never read it.

Glimmer has no .cu files at all (its CMakeLists builds the header-only glimmer_ref + the loader's .cpp); its
include dir (models/, glimmer_ref's INTERFACE) is what the generic models/ arm already carries.

## What changed

1. tools/hip_syntax_check.py (commit 3c933effa) - variants()'s models arms made faithful to
   models/nemochonk/CMakeLists.txt's three GPU libraries:
   - models/nemochonk/kernels/* (the kernels library): `-DNEMOCHONK_BACKEND_HIP=1` + `-I models`;
   - models/nemochonk/moe/moe_gpu.cu: `-DNEMOCHONK_MOE_GPU=1` + `-I models` (third_party/ggml rides the base
     command's -I already, and so does maya_hip_runtime's whole INTERFACE - MAYA_USE_HIP, MAYA_HAS_WMMA,
     MAYA_HIP_ARCHS, the hip_compat include dir, the cuda_runtime.h force-include - which every family library
     links);
   - models/nemochonk/mtp/mtp.cu: both defines + `-I models`;
   - the generic `models/` arm (`-I models`, per each family's CMakeLists include dir) stays for families
     without a .cu yet (glimmer's).
   The module docstring now names models/nemochonk's libraries among the flag sources. No source file under
   models/ needed a fix (below).

2. tools/test_hip_syntax_check.py (commit f57b9fa95) - the plan's unit test for the file list, three tests in the
   module's own shape:
   - DiscoveryTests.test_file_list_covers_every_models_cu: every models/ .cu on disk is in the sweep and the
     sweep carries nothing the disk does not (the tree has no skip list - a new family file is swept the moment
     it lands, as the engines/qfn coverage test pins that tree);
   - VariantTests.test_models_walk_takes_each_family_cmake_flags: the per-target matrix above, one entry per
     file, moe_gpu.cu explicitly WITHOUT the backend define;
   - CommandTests.test_models_commands_carry_the_hip_runtime_interface: command()'s models arm carries
     maya_hip_runtime's INTERFACE (the hip_compat include dir, the cuda_runtime.h force-include as its one
     -include, MAYA_USE_HIP) plus third_party/ggml and models/ on the path, for one file of each library.

## Runs (CPU-only throughout: -fsyntax-only, no GPU, no engine, no nvidia-smi)

Toolchain: /data/llm/toolchains/rocm-7.1-syntax + the pinned llama.cpp-3cf03257, --arch gfx1201, -j 16 (logs under
scratch/: baseline-models.log, faithful-models.log, full-check.log).

- Baseline, the 10 models/ .cu files under the OLD coarse flags: 10 of 10 clean (scratch/baseline-models.log).
- The 10 files under the faithful per-target flags: 10 of 10 clean (scratch/faithful-models.log). The plan's
  "fix whatever new files then fail on gfx1201 (report each)" step therefore had NOTHING to fix - no file in
  models/ failed, old flags or new. The HIP branches the backend define newly turns on compile clean for
  gfx1201: gdp_chunk.cu's path_of_hip dispatch and gdp_chunk.hpp's HipWmma tier table (the base command's
  MAYA_HAS_WMMA=1 the gfx1201 arch list carries), and mtp.cu under both defines.
- The full check, the manager's exact command (scratch/full-check.log): `src/ 101 of 101, engines/qfn 82 of 82
  HIP compiles clean for gfx1201`, rc 0. (The 101 is the src/ + models/ bucket - 96 files, the multi-compile
  src/ files' extra configs; the 10 models/ files are in it, each once.)
- tools/test_hip_syntax_check.py: 18 tests OK (the 15 the module carried at the base, none broken, + the 3
  above), run after each of the two commits.

## Files changed

- tools/hip_syntax_check.py (variants()'s models arms + docstring)
- tools/test_hip_syntax_check.py (3 tests + docstring line)
- REPORT-hip-syntax-models-glob.md (this file)

Commits on the local branch: 3c933effa (the tool), f57b9fa95 (the tests), then this report's commit. No push
(the plan asks for commits on the local branch only; as with int-14o, the push is the manager's).

## Left to the manager (the GPU work this run could not do)

1. A real HIP build of the root project with the family enabled (MAYA_ENABLE_HIP=ON, gfx1201): the tool mirrors
   the flags but never links; nemochonk_kernels / nemochonk_moe / nemochonk_mtp's real compile + link, and the
   hip_compat shim's behaviour under the real build, are the card-side half.
2. Any on-card run of the family's device tiers (the repo's nemochonk tests exercise the CPU backends; the
   HipWmma tier's kernels need a gfx1201 card to run).

## Open questions

- The summary line prints the non-qfn bucket (src/ + models/ merged) and the engines/qfn bucket separately, per
  the docstring's "the two counts printed separately"; models/ has no count of its own. Left as-is (cosmetic,
  the plan does not ask for a third count); say the word if a models/ count is wanted.
- glimmer carries no .cu yet; if it gains device sources, the generic models/ arm (-I models, glimmer_ref's
  include dir) already sweeps them - its own defines, if any, would join variants() the way nemochonk's did.
- The CUDA half of the family (nvcc sm_75) stays outside this tool's scope (it is a HIP syntax check), as at the
  base; the family's CUDA-side check remains the manager's nvcc runs.