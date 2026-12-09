# REVIEW-RESULT - qsa-tc-sm86

**VERDICT: FIX-FIRST** - one build break on a supported backend (H-1), then two medium items (M-1, M-2) and five nits. The root cause is found and fixed correctly, the cause analysis checks out link by link, and the CUDA side is clean (I re-ran the plan's tests). H-1 must be fixed before merge: it breaks the wave32 AMD build of `engines/qfn`, which nothing in the report's checks or in the automatic CI would have caught.

---

## 0. Range reviewed

The brief's `ec20e9978..HEAD` is **365 commits**, of which 361 are the fast-forward to `d4762a34c` (v1.3.5-rc5) and already-reviewed / already-released work (the previous review, `f85d416c7`, records the same). The task's own change is **`d4762a34c..HEAD`: 4 commits, 9 files** (`8f266928b`, `a297c7200`, `7c1dffb73`, `a0909098c`). Reviewed that; `git diff --stat d4762a34c..HEAD` is the whole of it.

What I ran (CPU only, no GPU of any kind, all output under `scratch/review/`):

- `image_arch_test` rebuilt from the committed tree: `g++ -std=c++17 -Wall -Wextra -Werror -O2` -> **`image_arch_test: ok`, rc 0**.
- The plan's compile checks, both archs, all three touched TUs: `nvcc -std=c++17 -arch=sm_86|sm_75 -c` on `qsa_select.cu`, `qsa_prompt_attn.cu`, `prefill/kernels.cu` -> **all rc 0**, the only diagnostics the two pre-existing warnings in `qsa_select.cu`'s topk code (`:2386`, `:2429`), far from the guards. The report's §4 claim reproduces. (The `_qwen4.cu` copies are `#include`s of the same files - `qsa_prompt_attn_qwen4.cu:1-3`, `kernels_qwen4.cu:1-3` - so one guard covers both shapes, as claimed.)
- `scratch/review/arch_check.cmake`: a replica of the committed `CMakeLists.txt:2586-2644` block run under `cmake -P` over 14 arch lists. It reproduces the report's nine cases and adds the ones the report did not test (M-1, L-3).

---

## H-1 (blocking) - the new guard in `qsa_prompt_attn.cu` is not HIP-guarded: it breaks the wave32 AMD build

`engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu:2553-2555` declares `cudaFuncAttributes fa{}` and calls `cudaFuncGetAttributes(&fa, prompt_attn_i8v3_kernel)`. Neither name exists in a HIP build:

- The block sits at `:2543-2566`, **after** the HIP early return at `:2489-2498` (`#if defined(__HIPCC__) ... return launch_wmma(...); return false; #endif`). Unreachable at run time under HIP - but still compiled, and an undeclared type is a hard error whatever the reachability.
- Under `SAGUARO_ENABLE_HIP` every `src/*.cu` is compiled as HIP: `engines/qfn/cmake/hip_backend.cmake:136-142` globs `src/*.cu` and sets `LANGUAGE HIP` ("CMake does not infer HIP from Strata's existing CUDA-shaped .cu suffixes").
- `#include <cuda_runtime.h>` in that file (`qsa_prompt_attn.cu:16`) resolves to `include/maya/hip_compat/cuda_runtime.h`, which is both first on the include path (`engines/qfn/cmake/hip_backend.cmake:103-105`) and force-included into every TU (`:122-133`, `_strata_hip_force`). I read all 180 lines of that shim: it maps `cudaFuncSetAttribute` (`include/maya/hip_compat/cuda_runtime.h:164-167`) and `__trap` (`:175`), and declares **no** `cudaFuncAttributes`, no `cudaFuncGetAttributes`, no `ptxVersion` / `binaryVersion`. Nothing else on the HIP include path supplies them (`engines/qfn/include/strata/platform/hip_compat/` is on the path only for the gfx906 build, `engines/qfn/CMakeLists.txt:271-286`; `intrinsics.hpp` and `cuda_runtime_api.h` do not either).
- The file is really built for AMD: `qsa_prompt_attn.cu` is in `strata_kernels` (`engines/qfn/CMakeLists.txt:644`), which is under `if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)` (`:558`, `:602`), and the top level configures the sub-build with `-DSAGUARO_ENABLE_HIP=ON` at `CMakeLists.txt:2668-2698` (`:2693`).

**Every other `cudaFuncGetAttributes` site in the tree is CUDA-only**, which is what makes this one new:

| site | guard |
|---|---|
| `qsa_select.cu:2323-2324` (`block_topk_cluster`) | inside `#if defined(__HIPCC__) ... return false; #else` at `:2304-2307` |
| `sampler.cu:1220-1221` | inside `#if defined(__HIPCC__) ... return false; #else` at `:1191` |
| `verify_kernels.cu:1733-1734`, `:1761` | `:1718` / `:1743` |
| `moe_fused.cu:654-655` | inside the `#else` at `:644` |
| `moe_fused_iq.cu:1220` | inside `#if !defined(__HIPCC__)` at `:1205` |
| `device.cu:248-249` | behind `#if defined(SAGUARO_USE_HIP) ... #else` at `:244` |

The two other new guards are correctly placed and need no change: `qsa_select.cu:2232-2246` is inside the `#else` of `#if defined(__HIPCC__)` at `:2148/:2181`, and `kernels.cu:2560-2579` is inside the `#else` of `#if defined(__HIPCC__)` at `:2547`.

Why nothing caught it: the report's checks (§4) were nvcc CUDA compiles for sm_86 / sm_75 only, and the one CI job whose stated purpose is "a HIP compile break fails here" (`.github/workflows/tests.yml:145-166`, `qfn-hip-compile`, gfx1201 in ROCm 7.1) is `workflow_dispatch`-only (`:148`), so it does not run on a push.

**Fix (smallest, and the house shape):** wrap the new block in `#if !defined(__HIPCC__)` / `#endif` - the i8v3 path is CUDA-only in effect anyway (`:2489-2498` returns before it on AMD), so the guard needs no AMD meaning. Alternatively add `cudaFuncAttributes` / `cudaFuncGetAttributes` to `include/maya/hip_compat/cuda_runtime.h`, but that widens the shared shim for one call site. Either way, run `qfn-hip-compile` (or `tools/qfn/build_hip.sh`) before merge, and add it to the manager's list.

---

## M-1 - `CMAKE_CUDA_ARCHITECTURES=all` / `all-major` now reaches engines/qfn verbatim

`CMakeLists.txt:2591-2599` sends any entry whose base is not a number `< 75` into `_qfn_new_archs` unchanged. `all` and `all-major` are explicitly tolerated by the validation loop at `CMakeLists.txt:297-299` (`continue()`), and the two sibling sub-builds expand them before passing them down (`CMakeLists.txt:1446-1449` for ik2, `:1630-1633` for ling, via `CMAKE_CUDA_ARCHITECTURES_ALL` / `_ALL_MAJOR`). The new `elseif(_qfn_new)` at `:2636-2643` does not expand them, so `-DCMAKE_CUDA_ARCHITECTURES=all` on the top level now hands `all` to engines/qfn - a build for every arch the toolkit knows, where it used to get `75`.

`scratch/review/arch_check.cmake` confirms: `all` -> `all`, `all-major` -> `all-major` (before: `75` for both). Reachability is narrow - the stock setup cannot produce it (`saguaro.py:3099-3103` `arch_setting` joins plain ints, and `native` is normalised to a concrete list at `CMakeLists.txt:249-291` before `_maya_archs` is read at `:313`) - so this needs a hand-run cmake. Three lines mirroring `:1446-1449` close it. Not a merge blocker on its own, but it is a behaviour change the report's "Unchanged behaviour" list (§2a) does not mention.

## M-2 - the root-cause fix has no committed test

The plan's CPU test covers the *selection rule* (`engines/qfn/src/core/image_arch_test.cpp`, registered at `engines/qfn/CMakeLists.txt:1725-1727`, re-run green here). The *root cause* - the arch-list pass-through - is verified only by `scratch/qfn_arch_check.cmake`, and `scratch/` is gitignored (`.gitignore:22`), so the evidence leaves with the worktree and a later edit to `CMakeLists.txt:2586-2644` has nothing to fail. The house already has the idiom for this and it is CPU-only: `tools/test_qfn_cmake.py` and `tools/test_setup_clangcl.py:196-231` slice the real block out of `CMakeLists.txt` and run it under `cmake -P`. My `scratch/review/arch_check.cmake` is a working template (14 cases, including the two the report missed). The plan did not ask for this, so it is a gap rather than a plan violation - but it is the one change in the diff that actually fixes the reported bug.

---

## Lows

**L-1 - the "one line saying why" is not one line under concurrency.** `qsa_select.cu:2236-2245`, `qsa_prompt_attn.cu:2548-2560`, `kernels.cu:2560-2579`: the per-device cache is read, queried and written with no atomicity, and the diagnostic is printed inside that window, so two threads arriving before either stores can both print (and the `fprintf` itself can interleave). The decision is safe - only 0/1/2 are ever stored, so no wrong kernel - and the unsynchronised static matches the neighbours (`qsa_select.cu:2248` `attr[64]`, `kernels.cu:2560` `ok_dev[64]` before this change). But the file already carries the one-shot idiom for exactly this hazard at `qsa_select.cu:2164-2167` (`static std::atomic<bool> said` + `exchange`). The plan says "one line saying why"; an `atomic` flag or moving the print outside the cache window would make it true.

**L-2 - `sm80_kernel_selected` is used by one of the three sites.** `image_arch.hpp:34-36` states the card+image rule and the report (§2b) says the header "states the rule once", but `qsa_select.cu:2240` is the only caller: `qsa_prompt_attn.cu:2555` uses `image_sm80_or_newer` alone and `kernels.cu:2571-2574` re-composes `card && code` by hand. All three are correct *in place* (the prompt-attn site is already inside `!turing` at `:2543`; the `kernels.cu` site needs the two terms separate because its message distinguishes them at `:2576`), so this is cosmetic - but the `qsa_select.cu` call's card term is provably always true there (the guard is only reached when `cc_major[dev] >= 8`, after the `< 8` returns at `:2196-2231`), so the header's combined helper earns its place only in one of the three.

**L-3 - stale comment in `saguaro.py`.** `saguaro.py:2472-2474` still says "a mixed list keeps _qfn_archs 75, so the build serves the newer cards and the pre-Turing one gets a binary with no kernel image for it." After the fix a mixed `61;86` list gives engines/qfn `86`, not `75` (`scratch/review/arch_check.cmake`: `mixed 61;86` -> `86`; `60;86` -> `86`; `70;75` -> `75`). The user-facing warning at `:2477-2480` is still accurate (asserted by `tools/test_setup_qfn.py:2593`) and the report discloses the mixed-list behaviour (§2a, open question 1), but the comment now describes the old rule. One sentence.

**L-4 - stale doc range / count.** `docs/design/arch14/gpuless-ci.md:134` pins the engines/qfn arch/spec test block as "`:1670-1698` arch/spec | `SAGUARO_BUILD_TESTS` | 9 |" and lists the nine registrations by line. `image_arch_test` makes it ten and shifts the range by three (`engines/qfn/CMakeLists.txt:1725-1727`). Nothing reads the file - the only reference is a comment at `.github/workflows/tests.yml:116` - so documentation only.

**L-5 - both new files lack a trailing newline** (`engines/qfn/include/strata/core/image_arch.hpp`, `engines/qfn/src/core/image_arch_test.cpp`; git reports `\ No newline at end of file` on both). Cosmetic.

---

## Info

**I-1 - the `ptxVersion` / `binaryVersion` encoding is an assumption no host in the fleet has confirmed, and the report says so.** `image_arch.hpp:10,16,24` states it as `major * 10 + minor` with `kSm80Image = 80`. That is consistent with every pre-existing guard in the tree (`qsa_select.cu:2323-2324` `>= 90`, `sampler.cu:1220-1221` `>= 90`, `verify_kernels.cu:1733-1734,1761` `>= 90`, `moe_fused_iq.cu:1220` `< 75`, `moe_fused.cu:655` `< (d.cc >= 80 ? 80 : 75)` where `d.cc` is itself `10 * major + minor` at `:649`), so the change introduces no new inconsistency. But the report flags it as an assumption (§1 evidence, §6.3) and no host here has an sm_80+ card (T4 sm_75, P40 sm_61, AMD, Metal), so it has never been observed; the worktree's own evidence shows the PTX carrying `.version 9.1` / `.target sm_75` (`scratch/trap_probe_sm75.ptx:8-9`), so the field name alone does not settle it.

The risk is one-sided and benign, which is why this is Info and not a finding: under every plausible encoding an sm_86 image passes `>= 80` (86, 860, or the PTX ISA 9.1), so the guard cannot false-fire on the 3070 after the CMake fix and silently drop the tc path; the worst case is that it is inert. The report's GPU test 1 already discriminates this ("**no** `qsa select: keeping the warp kernel` line appears"). Suggest the manager also print the raw pair once on the 3070 so the encoding is settled tree-wide - if it turns out to be `major * 100 + minor * 10`, then `kSm80Image` must become 800 **and** the five pre-existing `>= 90` / `< 75` guards are inert too (they would then be a separate, older finding).

**I-2 - the report's line references have drifted** against the post-change tree: `qsa_block_scores_tc` is at `qsa_select.cu:2144` (report says 2143), `STRATA_SEL_SM80` at `:220-227` (report says ~222), the `cudaFuncSetAttribute` opt-in at `:2253` (report says 2237 - a pre-change number), `block_topk_cluster`'s guard at `:2302-2327` / `:2323` (report says 2295-2312 / 2295), `mma16816` at `qsa_prompt_attn.cu:65` (report says 66). The `prefill.cpp` references are right (`:4538-4542` for the warp fallback, `:4280` for the `bf16_proj` fallback). Trivial, but the drifted ones are the ones a reader would follow first.

**I-3 - checked and clean** (so the manager knows what was covered):

- **Feature-OFF byte-identity.** `scratch/review/arch_check.cmake`: `75` -> `75` (the T4 box), `61` -> `61` (the P40 / pre-Turing tier), `61;70` -> `61;70`, and an empty list still falls through to the seeded `75` (`CMakeLists.txt:2587`). At run time: `SAGUARO_QSA_WARP=1` forces `cc_major = 7` (`qsa_select.cu:2193-2194`) and returns at `:2196-2231` **before** the new guard, so the tester's workaround is untouched and prints no new line; `SAGUARO_PROMPT_ATTN_IMMA` defaults off (`qsa_prompt_attn.cu:2539-2542`) so the whole new block is skipped; `gr_upmix` on a sub-sm_80 card sets `ok_dev = 2` with no line, because the print at `kernels.cu:2576` requires `card`. On an sm_80+ card with a correct image all three take their old path.
- **The caller contracts hold.** `qsa_block_scores_tc` returning `false` really does drop to the warp scorer (`prefill.cpp:4538-4542`), and `gr_upmix` returning `false` to `bf16_proj` (`prefill.cpp:4280`) - both as the report's table claims.
- **The fallbacks are real code, not traps.** `launch_i8` -> `prompt_attn_i8_kernel` uses `mma16816`, whose below-800 branch is two real `m16n8k8` f16 MMAs at sm_75+ and traps only below 750 (`qsa_prompt_attn.cu:65-81`), with register staging instead of `cp.async` (`:648`, `:683`, `:696`, `:726`, `:838`) - so the "keeping the FP16 kernel" wording at `:2558` is accurate (the kernel is named `i8` for its int8 K/V codes, its MMAs are f16). `qsa_block_scores_tc`'s fallback is the caller's warp kernel. `gr_upmix`'s is `bf16_proj`.
- **Generated file.** `serve/qfn_engine.py` is not in the diff; the generator rule is moot here.
- **Locks / threads / stdout.** No lock is added and none is nested; all three new diagnostics go to `stderr`, like the neighbouring ones (`qsa_select.cu:2166`, `:2267`), so no stdout interleaving. The only thread item is L-1.
- **No paths outside the repo, no secrets** in any changed file (the only absolute-looking strings are the prose `driver_types.h` reference in `image_arch.hpp:10` and the report's mention of the toolkit's `nvcc`).
- **Commit hygiene.** Four commits, named paths only (`git show --stat` per commit: 1 / 6 / 1 / 1 file), single author, zero trailers (no Co-Authored-By / Claude-Session / Assisted-by), `scratch/` ignored, the PLAN uncommitted, the REPORT force-added past the shared exclude that names it.
- **Existing tests that parse the changed block still hold** (read statically; I ran only the plan's modules): `tools/test_qfn_cmake.py:29` compares against the first `message(STATUS "Saguaro: saguaro-qfn for sm_${_qfn_old}` (`CMakeLists.txt:2635`), which the new `_qfn_new_archs` message at `:2643` does not shadow; `tools/test_setup_clangcl.py:203-236`'s regexes and counts (`-DCMAKE_C_COMPILER=` / `-DCMAKE_CXX_COMPILER=` once each in the branch, `if(WIN32 OR` before `if(_qfn_old AND NOT _qfn_new)`) are untouched by the diff; `tools/test_setup_qfn.py:661`'s `assertIn("if(_qfn_old AND NOT _qfn_new)")` still matches at `CMakeLists.txt:2625`. The new configure line `Saguaro: saguaro-qfn for sm_<list> (this build's arch list)` is new output on every CUDA build (nothing printed it before for the 75+ case) - no test asserts on it, and the report's GPU test 1 keys on it.
- **The cause analysis is sound.** Each link checks out: `arch_setting` joins the cards' own CC (`saguaro.py:3099-3103`, no Windows branch), the old `_qfn_archs` block seeded `75` and overrode it only under `if(_qfn_old AND NOT _qfn_new)` (`CMakeLists.txt:2587-2599` pre-change), a bare `75` emits `compute_75,code=[compute_75,sm_75]` (the report's `scratch/archprobe/`), the `__trap()` is baked into the compute_75 PTX and absent from the sm_86 cubin (`scratch/trap_probe_sm75.ptx:23` `trap;`), the host picks the tc kernel from the *device* CC (`qsa_select.cu:2186-2195` -> `:2263`), and the kernel's 49920 bytes of dynamic smem are opted in at `:2251-2259`. Fix (3) of the plan ("the kernel is wrong on sm_86") is correctly ruled out.

---

## What the manager still owes (the report's §5, plus these)

The report's five items stand. Add to them:

6. **Run `qfn-hip-compile`** (`.github/workflows/tests.yml:147`, dispatch-only) or `tools/qfn/build_hip.sh` after H-1 is fixed - it is the only check that would have caught H-1, and it does not run on a push.
7. **Print the raw `ptxVersion` / `binaryVersion` pair once on the 3070** (I-1) so the encoding the whole guard family rests on is settled, not assumed.
8. **A multi-arch box** (`75;86`, or a hand `-DCMAKE_CUDA_ARCHITECTURES=75;86`): engines/qfn now compiles two archs where it compiled one, so the build time and the loaded image per card both change - the T4 half must still take the warp path with the one line, and the 86 half must not.