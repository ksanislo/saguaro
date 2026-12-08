# REPORT-win-check-gnu-ext

The plan (`PLAN-win-check-gnu-ext.md`, left uncommitted): make `tools/win_syntax_check.py` catch what MSVC refuses -
the first real MSVC build (12-07, mortar win11 VM, MSVC 14.44 + CUDA 13.5) failed on GCC/Clang extensions the
clang-based cross-check accepted (`__builtin_ctzll` in qsa_select.cu's host code, `__builtin_popcount` in a test,
VLAs in expert.cpp - the builtins and the VLA fixed on `saguaro/q1-win-builtins`, merged here first). Add to the
cross-check: `-Werror=vla` (+ `-Werror=vla-cxx-extension` where clang has it), the applicable `-Werror=gnu-*`, and a
scan for `__builtin_` outside `__CUDA_ARCH__`/`#ifdef __GNUC__` guards (report file:line); run it over every
engine's source; fix or list what it finds (fixes behind no switch, portable equivalents with identical results);
test the scanner. Base: `saguaro/dev` (merge `saguaro/q1-win-builtins` first).

Branch `saguaro/q1-win-check-gnu-ext`, four commits on the merged base (fast-forward to f9e3469ec, then
ab6c3cc49 -> 934c79dd8 -> 57aa71f17 -> this report). Named-path commits, no attribution lines, no GPU run, no
engine run, no nvidia-smi; nothing outside the worktree read, listed or written (temp files under scratch/,
uncommitted).

## What changed

**Step 0 - the base.** `git merge saguaro/q1-win-builtins` (fast-forward ec20e9978..f9e3469ec: the qsa_select.cu
`qsa_ctz64` helper, native_hadamard_test.cpp's std::bitset count, expert.cpp's std::vector VLAs, the clang-cl and
session_log Windows work). No commit of its own.

**Step 1 (ab6c3cc49) - tools/win_syntax_check.py: the flags and the scan.**

- `-Werror=vla` joins `WIN_BASE`, so every mode (C++ host, .cu host side, HIP host side) carries it. MSVC has no
  VLAs in any dialect, so the flag cannot false-positive from the Windows build's side.
- `GNU_EXTRAS = ("-Werror=vla-cxx-extension", "-Werror=gnu-case-range",
  "-Werror=gnu-zero-variadic-macro-arguments")` - the applicable `-Werror=gnu-*` set: the C++ VLA warning (the
  clangs that lack it drop it) plus the two GNU extensions MSVC refuses that the tree uses nowhere today (case
  ranges; zero-argument variadic-macro calls - checked: none in engines/qfn, src, include, tests). Each is added
  only where the clang knows it: `probe_flags()` compiles each against empty input and drops a group the clang
  refuses or warns "unknown warning option" about, so a clang 18 run keeps working.
- `builtin_scan(text)` - the `__builtin_` scan. Comments are blanked first (qsa_select.cu's own note mentioning
  `__builtin_ctzll` is not a use); the preprocessor conditionals are then evaluated for the MSVC host preprocessor
  (cl.exe, and nvcc's host pass): `MSVC_HOST_UNLESS` (the macros it does not define: `__GNUC__`, `__clang__`,
  `__CUDA_ARCH__`, `__HIPCC__`, `__HIP_DEVICE_COMPILE__`, `__HIP_PLATFORM_AMD__`, `__AMDGCN__`, `__x86_64__`,
  `__i386__`, `__aarch64__`, `__GFX10/11/12__`, `__SYCL_DEVICE_ONLY__`, and any `__gfxNNN__`), `MSVC_HOST_WHEN`
  (the ones it does: `_MSC_VER`, `_WIN32`, `WIN32`, `WINNT`, `_M_X64`, `_M_IX86`, `_M_ARM64`, `_CPPUNWIND`, and
  `__CUDACC__` - nvcc defines it for the host pass too), `! && || ( )` and comparisons of two decided values,
  `#ifndef`/`#else` polarity, `#elif` chains (an earlier taken branch hides the rest), `#if 0`, conditions that
  span lines with trailing backslashes. A use is reported when no enclosing branch is provably one MSVC does not
  take; a project macro's guard (`SAGUARO_USE_HIP`, `MAYA_RDNA_WMMA`, ...) is beyond the scanner and reported with
  its condition for a human. The scan prints (`BUILTIN file:line: code [guard]`) and does not change the exit
  code: the HIP/SYCL-only code behind the undecidable guards would fail every run (the compile check's errors still
  do).
- `command()` takes the probed `extras`; `main()` probes once and scans every selected file.

**Step 2 (934c79dd8) - tools/test_win_syntax_check.py: the tests.** `GnuExtFlags`: `-Werror=vla` on every command
line, the extras in the C++ and HIP modes too, `probe_flags` against three fake clangs (keeps a clean exit, drops
an "unknown warning option" and a failure; the fakes are shell scripts, skipped on a Windows runner).
`BuiltinScan`, the guard model: the `__GNUC__`/`__CUDA_ARCH__`/`__HIPCC__`/`__x86_64__`/`__gfxNNN__` guards hide a
use, the `#ifndef`/`#else`/`__CUDACC__` branches MSVC takes are findings, an earlier taken branch hides the
`#elif`/`#else`, `U && F` is F while `U || F` is reported, a project macro's guard is reported with its condition,
`#if 0` and a false `__CUDA_ARCH__ >= 750` hide it, comments (single and block) are not uses, multi-line
conditions, macro definitions count, line numbers are the file's own.

**Step 3 (57aa71f17) - src/ds4/ds4_model.cu: the one fix.** The scan's only finding a Windows MSVC pass reaches:
the `SAGUARO_DS4_INDEX_CHECK` bookkeeping in `index_check_rows` (the block at ds4_model.cu:1705-1711 before the
edit) used `__builtin_bit_cast` in host code - `maya-ds4` builds on Windows (CMakeLists.txt's `MAYA_ENABLE_CUDA
OR MAYA_ENABLE_HIP`, "Linux and Windows") and cl.exe has no `__builtin_bit_cast` (C3861, the qsa_select.cu
class).
The fix is a `std::memcpy` between the same-size float/uint32_t locals - the identical bits, no switch: the CAS
loop re-reads its copy after each failed exchange exactly as the old condition re-read `cur`. Verified identical
by scratch/bitcast_equiv.cpp (old vs new loop, 500k random values plus the edge set {+-0, 1e-5, subnormal, 3.4e38}
single-threaded and over 8 threads: bit-identical finals, PASS).

## The scan over every engine's source

scratch/run_builtin_scan.py walks engines/qfn, src, include, tests, bench (1403 sources; third_party excluded,
tools/ checked separately - no `__builtin_` there, ref/ is reference copies, not built). Before the fix: 128
findings in 30 files. After: **126 in 29 files** - one fixed (ds4_model.cu's two lines), the rest listed below
with the reason each is not a Windows-MSVC hazard. The tool's own run scans the compile database's selection
(`--all`/`--targets`/files); the list also carries the few files no database holds (noted per group).

**Fixed (1 file, 2 lines).** src/ds4/ds4_model.cu:1707,1711 - see step 3.

**Listed A - HIP-only sources and headers (49).** Compiled only by hipcc (clang), never by cl.exe or nvcc:

- engines/qfn/include/strata/platform/hip_compat/math_constants.h:3,4 (2) - a HIP-compat header; no includer found
  anywhere in the tree and its CUDART_* macros unused (see open questions).
- engines/qfn/src/kernels/cuda/iq_kernels.cu:66-71 (6), native_mmvq.cu:460-465 (6) - under
  `defined(SAGUARO_HIP_GFX906)`: engines/qfn/CMakeLists.txt's gfx906 branch sets `LANGUAGE HIP` on every .cu.
- engines/qfn/src/prefill/moe_f16_common.cuh (8) + moe_f16_kq.cu (14) - the header is included only under
  `defined(__HIPCC__)` (moe_fused_iq.cu:32) or from moe_f16_kq.cu; moe_f16_kq.cu is `LANGUAGE HIP` in both CMake
  branches that list it (the SAGUARO_PREFILL_MMQ HIP library and the gfx906 glob).
- engines/qfn/src/prefill/wmma_gemm.cu (12) - CMakeLists.txt:925-927: "AMD builds only (a CUDA build never sees
  this file)" (`if(SAGUARO_ENABLE_HIP)`).
- include/maya/hip_compat/cuda_runtime.h:175 - the top project's HIP shim (`#define __trap() __builtin_trap()`),
  included in MAYA_USE_HIP builds only.

**Listed A' - top-project CUDA/HIP sources, HIP-guarded device code (42).** Every use sits in a
`__device__`/`__global__` body - nvcc compiles those only through the device path (cicc), which takes
`__builtin_trap` and the amdgcn builtins (the Linux CUDA builds prove it: the `#else`-branch traps below are
compiled there today) - or in a region a CUDA build skips; nvcc's host pass (cl.exe on Windows) never sees device
bodies, consistent with the first MSVC build's failure list (host code only):

- src/ds4/ds4_gguf.cu:1126,1351 (2) - amdgcn WMMA/F8 device regions under `MAYA_USE_HIP`/gfx guards.
- src/ds4/ds4_iq.cu:499 (`__builtin_fmaf` in `__device__ fma_no_contract`, `DS4_IQ_STRICT_FP` =
  `MAYA_USE_HIP && __clang__ && gfx1200/1201/906`, ds4_iq.cu:124-129), :1238; src/hy4/ds4/ds4_iq.cu:469,1157
  (the same file's hy4 copy) (2+2).
- src/ds4/ds4_kernels.cu:1286,1287,1373 (3) - `DS4_INDEX_WMMA` = `MAYA_USE_HIP && gfx11/gfx12`
  (ds4_kernels.cu:1092-1095); amdgcn iu8 WMMA device code.
- src/hy4/hy4_kernels.cu:1415,1441,1442,3012,3013 (5) - `MAYA_RDNA_WMMA` = `__HIPCC__ && MAYA_USE_HIP &&
  (__GFX11__ || __GFX12__)` (include/maya/kernels/rdna_wmma.hpp:11-12); device kernels.
- src/kernels/cuda/exl3.cu (11), src/mm3/mm3_exl3.cu:75,1656,1663 (3), src/mm3/mm3_kernels.cu:2532 (1) -
  `MAYA_USE_HIP` / `EXL3_WMMA` = `MAYA_USE_HIP && __GFX11__` / `EXL3_MFMA` = `MAYA_USE_HIP && __gfx950__`
  (exl3.cu:2194-2205) - all undefined in a CUDA build; amdgcn device code.
- src/kernels/cuda/glm_batch.cu:1665,1785,2032 (3) - `MAYA_ROCWMMA` = 0 on CUDA (glm_batch.cu:13-19), so the
  trap at 1665 is compiled - but it sits in `__global__ mla_attn_wmma_kernel`; 1785/2032 are in `__device__`/
  `__global__` amdgcn bodies (mla2_wmma, mla_attn_mfma_kernel).
- src/kernels/cuda/glm_fast.cu:1149 (`MAYA_USE_HIP`), :2196 (`__has_builtin(__builtin_amdgcn_sudot4) &&
  __gfx1100__...`, inside `__device__ q6_idot` - the scanner does not model `__has_builtin`; on MSVC the guard's
  gfx macros are undefined and on the device paths clang takes `__has_builtin`) (2).
- src/kernels/cuda/glmd_batch.cu:1196,1198,1226,1388 (4) + glmd_dec.cu:253,257 (2) - `GLMD_RDNA_WMMA`/`GLMD_DEC_RDNA`
  = `__HIP_DEVICE_COMPILE__ && gfx11/gfx12` (glmd_batch.cu:1171-1177) - 0 on CUDA; the WMMA return and the
  `#else`/`!WMMA` traps sit in `__device__`/`__global__` bodies (device path only).
- src/ik2/ik2_kernels.cu:209,212 (2) - `#ifdef MAYA_USE_HIP`; ik2 builds only under MAYA_ENABLE_SYCL anyway.

**Listed B - the SYCL layer (29).** `MAYA_ENABLE_SYCL` refuses any compiler but IntelLLVM (CMakeLists.txt:75-77,
"icx on Windows, icpx on Linux") - clang-based, takes every one of these; the MSVC CUDA/HIP builds never compile
the files:

- include/maya/sycl_compat/intrinsics.hpp (7), cublas_v2.h (6), cuda_fp16.h (3); tests/sycl_compat_test.cpp (12);
  src/ik2/ik2_main.cu:536 (`int line = __builtin_LINE()` default argument - maya-ik2 links maya_sycl_runtime).

**Listed C - not built on Windows (6).**

- tests/mm3_lane_test.cpp:18 - CMakeLists.txt's `if(NOT WIN32)` gate (:1372); also not in any Windows database.
- tests/hip/mm3_attn_bench.cu:162-164 - a manual HIP test; no CMakeLists references it (in no database).
- engines/qfn/tools/trellis/tqenc.cpp:227 - standalone tool (no CMakeLists under engines/qfn/tools/trellis; in no
  database); the use is under a local `TQENC_AVX2` guard.
- src/hy4/hy4_tp.cpp:226 - under `HY4_X86`, defined at hy4_tp.cpp:29 only inside `#if defined(__x86_64__)`
  ("GCC / Clang: the F16C sums below; MSVC takes the scalar loop") - the scanner does not track file-local
  #defines, so it reports; MSVC never takes the branch.

## Tests run, and their results

All CPU-only, repo venv (/opt/llm/saguaro/.venv/bin/python), `CUDA_VISIBLE_DEVICES=`, `TMPDIR=scratch/tmp`, one
module at a time, from the repo root:

- `python -m unittest tools.test_win_syntax_check -v` - the plan-named module (the scanner's tests): **23 OK,
  1 skipped** at 934c79dd8 and again at the final HEAD (the skip is the pre-existing Live check,
  SAGUARO_WIN_SYNTAX unset - no clang/xwin splat in this sandbox, as every house task before it found).
- `py_compile` clean on tools/win_syntax_check.py and tools/test_win_syntax_check.py;
  `python tools/win_syntax_check.py --help` loads the module end to end.
- scratch/bitcast_equiv.cpp (g++ -O2 -std=c++17 -pthread): the ds4 fix's old-vs-new CAS loops - **PASS**,
  bit-identical (single-thread 500k random + edges; 8 threads to the same max).
- scratch/run_builtin_scan.py: 1403 sources scanned; 128 findings before the fix, 126 after (the list above).
- Not run here, blocked by the sandbox (no clang 18+, no xwin splat, no nvcc - the house's own reports found the
  same): the live clang cross-check and the Live test. The manager's commands are below. The ds4 fix is verified
  by the equivalence harness and the scan, not by an nvcc/MSVC compile - the real Windows build is its check.

No GPU was used: no CUDA/HIP test binary, no engine, no nvidia-smi; the only binaries run were g++ on a scratch
harness and the Python tooling.

## The manager's list (Windows / clang / GPU)

1. The live cross-check (the tool's own run, with the new gates):
   - configure with the databases exported (the docstring's shapes; llama.cpp fetched at the pin - it is not in
     the worktree): `cmake -S engines/qfn -B <cfg> -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
     -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_GGML_DIR=$PWD/third_party/llama.cpp` and
     the top project's `-DMAYA_ENABLE_CUDA=ON` equivalent; `xwin --accept-license --arch x86_64
     --sdk-version 10.0.22621 splat --output <dir>`.
   - `python tools/win_syntax_check.py --compdb <cfg> --xwin <dir> --clang <clang 18+> --cu --all` for both
     databases. With `--show`, every line should carry `-Werror=vla` plus whichever of the GNU_EXTRAS the clang
     knows. Expect: the BUILTIN lines to be exactly the 126 listed above (minus the database-less files in
     groups B/C, which the tool's database selection does not reach), no new ones, and exit 0.
2. The next real Windows MSVC build (mortar win11 VM): past qsa_select.cu / expert.cpp / native_hadamard_test.cpp
   (fixed on q1-win-builtins) and ds4_model.cu (fixed here); any further C3861/C2131 would be a site the scan's
   model missed - the listed groups say where the candidates are.
3. GPU: nothing new is needed for this diff (Python tooling + one host-side line in ds4_model.cu). Optional
   on-card confirmation of the changed path: a saguaro-ds4 run with `SAGUARO_DS4_INDEX_CHECK=1` on any CUDA card
   (the index-check log line prints every 256 calls; the bits it reports are the fixed code's).
4. windows.yml's tools step runs tools/test_*.py on a Windows runner: the new BuiltinScan tests run there; the
   probe test skips (shell-script fakes, `skipIf sys.platform == "win32"`).

## Open questions

1. `-Werror=vla` and the Windows HIP build: hipcc (clang) takes VLAs, so the new flag would fail the cross-check
   on any VLA surviving in HIP-only sources. None is known today (expert.cpp's was the one, fixed on
   q1-win-builtins); the manager's live run will say. If one appears: fix the VLA (the house's precedent) or
   exempt the file.
2. The scanner's known blind spots, all conservative (they report, never hide): file-local `#defines`
   (hy4_tp.cpp's HY4_X86 - 1 listed finding), `__has_builtin` (glm_fast.cu:2196 - listed, device code anyway),
   and a comment inside a string literal (none in the tree). Teaching it the first two would drop 2 findings;
   left as-is because the report is the triage.
3. engines/qfn/include/strata/platform/hip_compat/math_constants.h has no includer anywhere in the tree and its
   CUDART_INF_F/CUDART_NAN_F are unused - a dead HIP-compat header? Removal is a later cleanup's call, out of
   this plan's scope.
4. The scan is advisory by design (the exit code stays the clang check's): the undecidable project-macro guards
   would fail every run as a gate. If a hard gate is wanted, the 126 listed findings need fixing or silencing
   first - the groups above make that a per-group follow-up.
5. The first MSVC build failed inside the qfn engine library, so the top project's files (group A') were never
   compiled by MSVC; the device-code argument (cicc/hipcc only) is what covers their `#else`-branch
   `__builtin_trap()`s. The next real Windows build confirms.

## Housekeeping

The report is committed per the task's instruction, force-added past the shared info/exclude that names
REPORT-win-check-gnu-ext.md (the house way - 69d8631f5, 06c6fa916, 7074db5f6); the plan's own line ("never commit
REPORT/PLAN files") and dev's drop-at-merge precedents (6138a04be, cdbbb08c7) are noted for the manager.
PLAN-win-check-gnu-ext.md stays uncommitted; scratch/ stays uncommitted (.gitignore:22). Three named-path commits
before this one, no attribution lines, no `git add -A`, no git stash, no sub-agents; serve/qfn_engine.py and
engines/qfn's server untouched (the generated-file rule engaged nowhere).