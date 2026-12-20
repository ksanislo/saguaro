# REPORT-mu5-samplers-linux-build - MU-5's sampler dedup build-checked on Linux (CUDA sm_75 + CPU ctest + the HIP syntax check), no card

Branch saguaro/q1-mu5-samplers-linux-build, base 99626f4f6 (saguaro/q1-mac-mu5-samplers: MU-5's code commit
f03a4f934, off saguaro/q1-mac-mu-fixes). The change under test: the engine's strata/platform/mac_memory.hpp
moved to runtime/mem/platform/mac/mac_memory.hpp (header-only, namespace saguaro::mem, every sampler answering
its unknown off macOS) and runtime/mem joined the include paths where "platform/mac/mac_memory.hpp" is
included. The Mac verified the header with __APPLE__ undefined only; this run is the Linux CUDA/HIP tree's.

Host: Linux x86_64, no card - no CUDA/HIP test binary was built or run, no engine run, no nvidia-smi. g++
14.2.0 (Debian), cmake 3.31.6, ninja 1.12.1, nvcc V13.1.115 (/usr/local/cuda-13.1/bin/nvcc), ROCm 7.1 syntax
toolchain (/data/llm/toolchains/rocm-7.1-syntax), llama.cpp 3cf03257 - the setup's pinned checkout, fetched
into the worktree's third_party/llama.cpp by setup.get_llama_cpp() (the HIP check reads
/data/llm/toolchains/llama.cpp-3cf03257). 40 cores.

Verdict: the move builds clean on Linux in every seat it reaches - the top-level CPU tree (379/379), the
top-level CUDA sm_75 tree (369/369), the engine's saguaro-qfn (223/223, qfn/saguaro-qfn links), and all 183
HIP sources through ROCm's clang (src 101 + engines/qfn 82, gfx1201). CPU ctest 153/153, all 17 of MU-5's
CPU ctests among them. The one Linux-side break found was in the check tool itself - tools/check_non_linux.py's
include path had not followed the move - fixed in fa9bfbed9. Apple code untouched; the tree needed no fix.

## 1. The CPU tree (the CI cpu-ctest job's recipe, the one REPORT-int-14i names)

Configure (cmake -B scratch/build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
-DMAYA_GGML_DIR=<worktree>/third_party/llama.cpp) rc 0. ggml 0.24.0. The configure log's "ggml commit" stamp
shows the worktree's HEAD (99626f4f6) - the zip-extracted checkout has no .git, so the stamp walks up;
cosmetic, the same note int-14i's report carries. expert_parity is not registered (pack/full/experts.bin
absent - the EXISTS guard working as designed).

Full ninja: 379/379 targets, rc 0 (int-14i: 332 on beta.9; the tree grew by the MU stack and the integrations
after it). The one warning in the whole build: engines/qfn/metal/tests/mtl_ledger_test.cpp:294's g_free_mid
defined but not used (GCC -Wunused-variable). It dates to 7f5382634 (MU-1 round 3), not MU-5 - MU-5's only
change to that file is the namespace at :287, inside the __APPLE__ block - and clang does not warn on a
namespace-scope variable, which is why the Mac build never saw it. Left as it stands: a warning, not a break,
and not MU-5's to clean (open question 1).

The 11 EXCLUDE_FROM_ALL test programs built by name, as the CI job does (its ten plus glm_live_pf_test, which
this tree registers at CMakeLists.txt:1038): clean.

ctest (CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cpu --output-on-failure): 153/153 passed, 0 failed,
169.60 s. All 17 of MU-5's CPU ctests pass (REPORT-mac-mu5-samplers section 5's list): broker, giveway_order,
host_arena, host_signals, kv_grow, mac_facts, mac_pressure, mem_binding, mem_ledger, mem_overheads,
mem_planner, mem_reconcile, mem_worker, mtl_ledger, pressure, unified_drain, granule_arena. lock_test - the
moved header's read_pin_figures arm through runtime/platform/src/lock.cpp - passes here (on the Mac it fails
by environment, the wired-limit read; REPORT-mac-mu5-samplers section 5). libsaguaro_platform_lock.a builds
([30/379] + [39/379]); saguaro_mem_mac_pressure is APPLE-only and no Linux seat.

## 2. The CUDA sm_75 tree (the setup's recipe, build-only)

Configure (cmake -B scratch/build-cuda-sm75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=OFF
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.1 -DSAGUARO_QFN=ON
-DSAGUARO_QFN_GGML_DIR=<worktree>/third_party/llama.cpp) rc 0: "Saguaro: saguaro-qfn for sm_75;75-virtual
(this build's arch list)", "Strata: CUDA enabled, arch 75;75-virtual", the trellis MMQ overlay on the pinned
ggml-cuda, SAGUARO_MMQ_TAB on (the engine, and saguaro_kq_tab for q4_k;q5_k;q5_1;q6_k;q8_0). The log's
"stamp_cc: no closure pass" lines are the build-stamp tool noting it cannot preprocess some .cu files for the
stamp record; informational, the build's rc stands on its own.

Full ninja: `all` 369/369 rc 0, then the saguaro-qfn target (strata, saguaro_kq, saguaro_kq_tab - the three
the parent's custom target names, CMakeLists.txt:3526) 223/223 rc 0: qfn/saguaro-qfn links, 117 MB. The four
engine host sources that include the moved header all compile on Linux through the __APPLE__-off stubs:
core/conversation_memory.cpp [123/223], core/expert_source.cpp [125/223], platform/host_telemetry.cpp
[192/223], program/generate.cpp [221/223]. Zero warnings in any file MU-5 touched.

The build's 27 warnings are all pre-existing and none in an MU-5 region: src/core/weights.cpp 9 (%llu against
uint64_t* on LP64, since the v1.1.75 rename f784321fd), engines/qfn/src/core/layer.cpp 5, src/program/
generate.cpp 3 (glm_pack_generate's Slot::data initializers), engines/qfn/src/core/verify.cpp 3, src/ds4/
ds4_kernels.cu 2, engines/qfn/src/core/conversation_file.cpp 2, src/hy4/hy4_model.cu 1, a system
stl_algobase.h 1, and engines/qfn/src/program/generate.cpp 1 - the why == "no VRAM for its YaRN RoPE rows"
-Waddress at :18710, which stood at :18721 before MU-5 (MU-5's hunks in that file are at 1, 103, 2632, 2642,
23765).

## 3. The HIP syntax check (gfx1201)

python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16: PASS - "src/ 101 of 101, engines/qfn 82 of 82
HIP compiles clean for gfx1201" (ROCm's clang, -fsyntax-only, host and device passes, no GPU, no link). Its
file list is the .cu set (sources() globs *.cu under src, models, engines/qfn); the host .cpp sources are
covered by section 2's CUDA build (the same shared sources) and by section 4's both-worlds compile.

## 4. check_non_linux.py - the one break, found and fixed

First run: "30 of 33 source(s) checked", three SKIPs the tool's docstring does not document -
engines/qfn/src/core/expert_source.cpp, core/conversation_memory.cpp, platform/host_telemetry.cpp, each
"platform/mac/mac_memory.hpp: No such file or directory". MU-5 moved the header to runtime/mem/platform/mac/
and put runtime/mem on the engine's include path (engines/qfn/CMakeLists.txt:45, engines/qfn/metal/
CMakeLists.txt:53-54 PUBLIC), but the check's host_includes() - which mirrors the Metal build's paths - had
not followed. The three sources SKIPped in both phases (the Linux world's compile died on the include, so the
stub comparison was skipped), and phase 2's generate.cpp SKIP named the same missing header.

Fixed in fa9bfbed9: host_includes() gains runtime/mem - the one path the Metal build's CMakeLists puts PUBLIC.
Re-run: rc 0 - "33 of 33 source(s) checked (the Linux and non-Linux worlds compile and define the same
strata:: symbols)", with only the two SKIPs REPORT-int-14i documents by name (kernels/cpu/pool.cpp: the
platform header declares nothing in this box's Mac-approximation world; program/generate.cpp:
settings_file.hpp's strata_fmt/sf_json.h). Backend definitions: 642 entry points declared in
strata/kernels/*.hpp, 564 called by the sources the builds compile, all defined in every backend (CUDA, HIP,
Metal).

generate.cpp's phase-2 SKIP is pre-existing, not MU-5's: before the move it included
"strata/platform/mac_memory.hpp" (reachable through qfn/include, which the check has) and SKIPped on the same
sf_json.h header - the tool's paths lack the repo-root src/ that engines/qfn/metal/CMakeLists.txt:236 adds
("the include path crosses the trees"). MU-5's move only changed the SKIP's named header; fa9bfbed9 restored
the pre-MU-5 verdict. Closing that coverage hole (generate.cpp is the Mac link's largest caller) is a
follow-up outside this plan - the check names the SKIP and exits 0 either way.

## 5. The gates

check_env_ban rc 0: 3131 reads, all in the allowlist (2280 pairs). gen_env_switch_table --check,
gen_kernel_registry --check, gen_region_map --check (R01-R91 resolve), gen_settings_doc --check,
gen_tuning_table --check: all rc 0.

## 6. What broke and how

- The tree: nothing. The move compiles clean on Linux in every seat it reaches (sections 1-3), the stubs
  answer their unknowns (the 17 ctests, and check_non_linux's both-worlds symbol comparison over the three
  shared sources), and the engine links.
- The check tool: tools/check_non_linux.py's host_includes() (fa9bfbed9 - one path beside the comment that
  names why). The smallest change; Apple code untouched.

## 7. Owed to the manager (no card time taken in this run)

- The on-card CUDA sm_75 engine run: qfn/saguaro-qfn is built here (117 MB, linked) and not run.
- The full HIP build (tools/qfn/build_hip.sh in the ROCm 7.1 image; the CI's qfn-hip-compile job, manual
  until Ken decides). The syntax check passed here; the full compile+link on a real ROCm image is that job's.
- engines/qfn's full ctest suite (180 seats on int-14i's host): not run - no card, and the plan names the
  top-level CPU ctest. The engine's CPU-side change is compile-verified (section 2) and the top-level mem
  group covers the samplers' Linux behaviour (section 1).
- load_plan_test (engines/qfn): compiled by hand on the Mac (31 checks, REPORT-mac-mu5-samplers section 5);
  here it is configured (the CUDA configure forces SAGUARO_BUILD_TESTS=ON for the engine, CMakeLists.txt:3452)
  but not built or run - a CUDA-configured test binary is outside this run's no-CUDA-test-binaries limit.

## 8. Open questions

1. g_free_mid: one dead line in engines/qfn/metal/tests/mtl_ledger_test.cpp:294, GCC-warned on every Linux
   build since 7f5382634. Delete it (a MU-stack cleanup, not MU-5's) or leave it - the manager's call.
2. check_non_linux's generate.cpp coverage hole (the repo-root src/ path the Metal build crosses through):
   pre-existing, documented, rc 0. Worth a ticket to close - the Mac link's largest caller is unchecked on a
   Linux box.
3. int-14n's exact recipe is not in the tree (saguaro/q1-int-14n carries no REPORT-int-14n.md); this run used
   the CI cpu-ctest job's recipe for the CPU ctest - the one REPORT-int-14i names - and the setup's recipe
   (saguaro.py / tools/build.py --print) for the CUDA configure. If int-14n's session differed, the difference
   is the build directories and the job count.

No card time, no tags, no VERSION change. The tree is clean apart from fa9bfbed9 (the check tool) and this
report; the build trees and logs are under scratch/ (cpu-configure.log, cpu-build.log, cpu-build-extra.log,
cpu-ctest.log, cuda-configure.log, cuda-build.log, hip-syntax-check.log, check-non-linux.log,
check-non-linux.rc).