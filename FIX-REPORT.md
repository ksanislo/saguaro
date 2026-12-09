# FIX-REPORT - qsa-tc-sm86

**Task:** fix the REVIEW-RESULT.md findings (verdict FIX-FIRST) on `saguaro/q1-qsa-tc-sm86`.
**Base:** `973a40937` (the review), on the task's four commits over `d4762a34c` (v1.3.5-rc5).
**Outcome:** all three FIX-FIRST findings fixed (H-1, M-1, M-2); four of the five nits fixed (L-1, L-3, L-4, L-5), L-2 documented as no-change. Seven commits, one per fix, named paths, no trailers. Everything checked CPU-only: the plan's two tests re-run green on the final tree, plus the M-2 module the fix adds; no GPU of any kind was touched, and the GPU / HIP runs are the manager's (listed at the end).

---

## Findings -> what changed

### H-1 (blocking) - the un-HIP-guarded image check: FIXED, `6ac53f381`

- **Changed:** `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu` - the new i8v3 image-guard block (`:2543-2571` after the change) is wrapped in `#if !defined(__HIPCC__)` / `#endif`, the house shape of every other `cudaFuncGetAttributes` site in the tree (`qsa_select.cu:2304-2307`, `sampler.cu`, `verify_kernels.cu`, `moe_fused.cu`, `moe_fused_iq.cu`, `device.cu`), with a comment saying why: the AMD build returned above at the HIP early return (`:2489-2498`), and the force-included maya hip_compat shim declares no `cudaFuncAttributes` / `cudaFuncGetAttributes`, so the wave32 build of `engines/qfn` took a hard error on the two names. The review's alternative (widening the shared shim) was not taken - one call site does not earn it.
- **Why this guard needs no AMD meaning:** the i8v3 path is CUDA-only in effect - HIP returns at `:2497` before the block - exactly as the review says.
- **Checked (CPU):** `nvcc -arch=sm_86` and `-arch=sm_75` compile both shapes (`qsa_prompt_attn.cu`, `qsa_prompt_attn_qwen4.cu`) clean; a `-D__HIPCC__` preprocess of the final file drops every name the block itself uses (`cudaFuncAttributes`, `cudaFuncGetAttributes`, the L-1 `said[]`, the message string - 0 occurrences in the output; the remaining matches are nvcc's own CUDA-header declarations). What stays under HIP is the kernel definition and the `launch_i8v3` `cudaFuncSetAttribute` calls, which the shim does declare (`include/maya/hip_compat/cuda_runtime.h:164-167`) - as before the branch. The other two guards needed no change (already inside their `#else` - confirmed).
- **Left to the manager:** a real HIP compile (`qfn-hip-compile`, dispatch-only, or `tools/qfn/build_hip.sh`) - no ROCm compiler is reachable from this worktree, and the review's item 6 is the only check that would have caught H-1.

### M-1 - `all` / `all-major` reaching engines/qfn verbatim: FIXED, `bff516feb`

- **Changed:** `CMakeLists.txt:2591-2601` - the qfn arch filter now iterates `_qfn_in`, and `all` / `all-major` expand to `CMAKE_CUDA_ARCHITECTURES_ALL` / `_ALL_MAJOR` before the filter sees them, mirroring the saguaro-ik2 (`:1446-1449`) and saguaro-ling (`:1630-1633`) filters; with no list to expand to, the word goes through as those filters hand it on.
- **Behaviour:** `all` on a toolkit whose list starts below 75 (a CUDA 12.x era one: `50;60;61;70;72;75;80;...`) now hands engines/qfn the 75+ subset - the expansion's pre-Turing entries fall to the tier's own `< 75` filter and stay out of the engine, as a mixed `61;86` list keeps them out. engines/qfn's own validation (`engines/qfn/CMakeLists.txt:319-335`, refuses below sm_60) can never see a below-75 entry from this block.
- **Checked:** the real block, sliced and run under `cmake -P`: `all` -> `75;80;86;89;90;100;120`, `all-major` likewise, `all` with no list to expand to -> passes the word through, and `86` / `61;86` / `61` / `75` unchanged. Now pinned by the M-2 test.

### M-2 - the root-cause fix had no committed test: FIXED, `ac9b42f3b`

- **Changed:** `tools/test_qfn_cmake.py` - a new `QfnArchList` class slices the real arch-list block out of `CMakeLists.txt` (`set(_qfn_gen Ninja)` .. the branch `endif()`) and runs it under `cmake -P`, the house idiom of `test_setup_clangcl.py`'s `QfnSubbuildForwarding`. Nine test methods over the review's 14-case matrix plus the M-1 cases: the 3070's `86`, the T4's `75`, `120`, the all-pre-Turing `61` / `61;70`, the mixed `61;86` / `60;86` / `70;75`, `86;89`, a suffixed `86-real`, the empty list falling through to the seeded `75` (no branch), a non-numeric entry, `all` / `all-major` expanding with a fake compiler list, and `all` passing through with none. Each case asserts the final `_qfn_archs` and which branch fired, so a later edit to the block that changes what engines/qfn is built for fails here.
- **One deliberate deviation from the idiom:** the probe script is written under `scratch/` - the worktree's own gitignored scratch - instead of `tempfile.TemporaryDirectory()`, so this run stays inside the worktree; `scratch/` is gitignored, so CI (`unittest discover -s tools`) is unaffected. The block joins with the `$<SEMICOLON>` generator expression, which stays literal under `cmake -P` (no generator to expand it), so the wrapper normalises it back to the list before asserting.
- **Checked:** `python -m unittest tools.test_qfn_cmake` run twice (after the commit, and again on the final tree): 11 tests OK - the 9 new plus the module's 2 existing, whose assertions the M-1 edit had to leave passing.

### L-1 - the one-shot lines were not one-shot under concurrency: FIXED, `7cbb79f5d`

- **Changed:** all three guard sites now carry the file's own one-shot idiom (`qsa_select.cu:2164-2167`'s `static std::atomic<bool> said` + `exchange`), per device: `qsa_select.cu:2237`, `qsa_prompt_attn.cu:2553`, `kernels.cu:2561` add a `said[64]`, and the print is gated on `!said[dev].exchange(true)` (`:2243`, `:2562`, `:2577`). Two threads arriving before either stores can no longer both print, and the `fprintf` cannot interleave.
- **Unchanged, deliberately:** the per-device decision caches (`code[64]` / `v3[64]` / `ok_dev[64]`) - the review's point is the decision is safe (only 0/1/2 are ever stored) and the unsynchronised statics match the neighbours' `attr[64]`; making them atomic is a wider change than the finding asks.
- All three `said[]` sit in CUDA-only compilation (the two in existing `#else` branches, the third inside the new H-1 guard), so HIP never sees them.
- **Checked:** the three TUs compile `-arch=sm_86` clean (full matrix below); the static atomic array zero-initialises (probed: loads as `false` under `g++ -std=c++17 -Wall -Wextra -Werror`); the engine's standard is C++20 (`engines/qfn/CMakeLists.txt:72`), where the atomic default constructor value-initialises anyway.

### L-2 - `sm80_kernel_selected` used by one of the three sites: NOT CHANGED (documented)

The review itself says all three sites are correct *in place* and calls this cosmetic. The `qsa_select.cu` call's card term (`cc_major[dev] >= 8`) is provably always true there (the `< 8` returns at `:2196-2231` come first), so switching that call to `image_sm80_or_newer` would be behaviour-identical but would leave `sm80_kernel_selected` unused in production (test-only); `kernels.cu` needs the two terms separate because its message distinguishes them, and the prompt-attn site is already inside `!turing`. No change improves correctness or readability without churn, so the tree keeps the state the review describes: the combined helper serves the one site where the host picks purely from the device CC, and the header still states the rule once (both helpers are covered by `image_arch_test`).

### L-3 - the stale comment in `saguaro.py`: FIXED, `71a1f82e5`

- **Changed:** the comment over the mixed-arch-list warning (`saguaro.py:2471-2476` after the change) no longer says a mixed list keeps `_qfn_archs` 75 - it now says a mixed list builds the engine for the 75+ archs of that list alone (a hardcoded 75 before 1.3.5, wrong for both cards).
- **Unchanged:** the user-facing warning below (`:2477-2482`) - still accurate ("this mixed list builds for the newer cards only, and the pre-Turing card would get a binary with no kernel image for it"), as `tools/test_setup_qfn.py:2593` asserts.

### L-4 - the stale doc range / count: FIXED, `dcf25166b`

- **Changed:** `docs/design/arch14/gpuless-ci.md:134`'s arch/spec line now matches `engines/qfn/CMakeLists.txt`: block `:1709-1740`, **10** registrations, the ten `add_executable` lines as they are in the file (`image_arch_test:1725` among them - the doc's convention is the `add_executable` line).
- **Note:** the old range (`:1670-1698`) had already drifted from the file before this branch (the block sat at `:1709-1737` at `d4762a34c`), so the fix pins the current truth rather than shifting the stale number by three. The section header's "273 `add_test` registrations" (`:119`) was already stale before this branch too (281 `add_test` lines at `d4762a34c`, 282 now) and is left as it is: its counting method is not reconstructable and the review scoped L-4 to `:134`.

### L-5 - missing trailing newlines: FIXED, `30d4ac3c4`

Trailing newlines added to `engines/qfn/include/strata/core/image_arch.hpp` and `engines/qfn/src/core/image_arch_test.cpp`; git's `\ No newline at end of file` is gone from both.

### Info items - no action

- **I-1** (the `ptxVersion` / `binaryVersion` encoding): no code change - the review's own risk analysis is one-sided and benign, and GPU test 1 discriminates. The manager's list carries "print the raw pair once on the 3070" (item 7 below). If the encoding turns out to be `major * 100 + minor * 10`, then `kSm80Image` must become 800 **and** the five pre-existing `>= 90` / `< 75` guards are inert too - a separate, older finding, as the review says.
- **I-2** (the branch report's line references have drifted): `REPORT-qsa-tc-sm86.md` is the historical record of the fix as committed and is not edited; this report's line references are current and supersede the drifted ones.
- **I-3:** the review's own clean checks - nothing to fix.

---

## Verification (CPU-only - no GPU, no CUDA/HIP test binaries, no engine)

Run, one module at a time - the plan's two tests plus the M-2 module the fix adds:

1. **`image_arch_test`** (the plan's CPU-side unit test), rebuilt from the final tree: `g++ -std=c++17` and `-std=c++20`, `-Wall -Wextra -Werror -O2` -> **`image_arch_test: ok`**, rc 0 both.
2. **The plan's compile check** (`/usr/local/cuda-13.1/bin/nvcc`, compile-only): every touched TU x both archs x both shapes - `qsa_select.cu`, `qsa_prompt_attn.cu`, `qsa_prompt_attn_qwen4.cu`, `prefill/kernels.cu`, `prefill/kernels_qwen4.cu` x `-arch=sm_86`, `-arch=sm_75` -> **10/10 rc 0**. Only diagnostics: `qsa_select.cu`'s two pre-existing topk warnings (`#550-D :2387`, `#63-D :2430` - one line later than the review's `:2386` / `:2429` because L-1 added a line above them), identical on both archs, far from the guards.
3. **`tools/test_qfn_cmake`** (the M-2 module, re-run on the final tree): **11 tests OK**.
4. **HIP-side checks possible without ROCm:** the `-D__HIPCC__` preprocess of `qsa_prompt_attn.cu` (above). The L-1 `said[]` additions are inside CUDA-only code in all three files (two in existing `#else` branches, one inside the new guard), so no HIP-shim question arises from them.
5. **Static checks of the neighbouring test modules the `CMakeLists.txt` edit could touch** (not run - not plan-named): `test_setup_clangcl.py`'s forwarding-block regex and counts still hold (`if(WIN32 OR (_qfn_old AND NOT _qfn_new))` once, at `:2630`, before `if(_qfn_old AND NOT _qfn_new)` at `:2635`; `list(APPEND _qfn_extra -DCMAKE_C_COMPILER=...` once - the second `-DCMAKE_C_COMPILER` hit is the pre-existing HIP branch's `_qfn_hip_extra`). `test_setup_qfn.py:661`'s `assertIn` still matches. `test_qfn_cmake.py`'s own two existing tests passed in run 3.

**Not run, and why:** anything that touches a card (the manager's list below); a HIP compile (no ROCm compiler reachable from this worktree); a full top-level or engines/qfn cmake configure/build (the plan's compile check covers the touched TUs, and a configure would pull the whole toolkit graph); the other `tools/` test modules (only the plan's two plus the M-2 module were run, one at a time).

---

## The manager's GPU list (carried from REPORT §5 plus REVIEW-RESULT 6-8, updated for these fixes)

None of these can run here (no sm_80+ card, no GPU, no ROCm):

1. **Rebuild the Windows engine on the RTX 3070:** the build log shows `Saguaro: saguaro-qfn for sm_86 (this build's arch list)`; a long-prompt chat reaches the first token with no "unspecified launch failure"; and **no** "qsa select: keeping the warp kernel" line appears (the image is now sm_86, so the guard must not fire).
2. **Exercise the guards:** build engines/qfn with `CMAKE_CUDA_ARCHITECTURES=75` on any sm_80+ card and run a long chat - the engine survives on the warp path with the one line (and, for the other two sites, the "keeping the FP16 kernel" / "keeping the non-upmix path" lines - now at most one per site per device, after L-1).
3. **tc/warp parity on sm_80+:** the tc scorer and `SAGUARO_QSA_WARP=1` select the same blocks - the guards change which kernel runs on a mismatched image, never the arithmetic.
4. **No regression on the T4 (sm_75) and P40 (sm_61) hosts:** the arch selection stays byte-identical (`75` / the pre-Turing tier); run their standard smokes.
5. **`image_arch_test` through ctest** in the engines/qfn build (CPU).
6. **(review 6) Run `qfn-hip-compile`** (`.github/workflows/tests.yml`, dispatch-only) **or `tools/qfn/build_hip.sh` after H-1** - the only check that would have caught H-1, and it does not run on a push. The gfx1201 wave32 build must compile `qsa_prompt_attn.cu` with the guard in place.
7. **(review 7) Print the raw `ptxVersion` / `binaryVersion` pair once on the 3070** so the encoding the whole guard family rests on is settled, not assumed (I-1 above).
8. **(review 8) A multi-arch box** (`75;86`, or a hand `-DCMAKE_CUDA_ARCHITECTURES=75;86`): engines/qfn now compiles two archs where it compiled one - the T4 half must still take the warp path with the one line, the 86 half must not.

---

## Commits / files

- `6ac53f381` H-1 - `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`
- `bff516feb` M-1 - `CMakeLists.txt`
- `ac9b42f3b` M-2 - `tools/test_qfn_cmake.py`
- `7cbb79f5d` L-1 - `engines/qfn/src/kernels/cuda/qsa_select.cu`, `engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu`, `engines/qfn/src/prefill/kernels.cu`
- `71a1f82e5` L-3 - `saguaro.py`
- `dcf25166b` L-4 - `docs/design/arch14/gpuless-ci.md`
- `30d4ac3c4` L-5 - `engines/qfn/include/strata/core/image_arch.hpp`, `engines/qfn/src/core/image_arch_test.cpp`
- this FIX-REPORT, force-added past the shared exclude that names it (the house way); the PLAN stays uncommitted. Named-path commits, one per fix, no attribution lines. `serve/qfn_engine.py` untouched (no generator change). The `scratch/` probes of this run stay gitignored.