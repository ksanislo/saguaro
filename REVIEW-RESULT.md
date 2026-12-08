# REVIEW-RESULT - win-check-gnu-ext

**Verdict: MERGE-WITH-NITS**

Scope: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (12 commits: the 8-commit `saguaro/q1-win-builtins`
base merged first per the plan, this task's three named-path commits, and the report commit), against
PLAN-win-check-gnu-ext.md and REPORT-win-check-gnu-ext.md. No correctness bug affects the diff's own results;
one real latent defect in the new scanner (finding 1), one verification item (finding 2), one nit (finding 3).
Everything below was re-run or re-checked here, CPU-only, no GPU, nothing outside the worktree.

## Findings by severity

### 1. (low - latent, zero effect on this tree) `_strip_comments` mishandles a same-line-closed `/* ... */` and
### blanks the rest of the file - tools/win_syntax_check.py:258-292, the branch at :280-287

When a line has `/*` with no earlier `//`, the code appends the text before `/*`, blanks from `/*` to end of line
and sets `block = True` - without looking for a `*/` later on the same line. A same-line-closed comment
(`unsigned int /*flags*/) {`, or any `/* note */ code`) therefore loses the rest of its own line, and - if the file
holds no later `*/` - the block state sticks and **every following line is blanked**: all `__builtin_` uses and all
preprocessor directives after that point are invisible to `builtin_scan` (false negatives, silent). Isolation:
`builtin_scan("int a; /* note */ int b;\n__builtin_ctz(1);\n")` returns `[]` (the shipped stripper blanks both
lines); a correct stripper reports line 2.

Concrete case in the tree: engines/qfn/include/strata/platform/hip_compat/strata_hip.h:184
(`unsigned int /*flags*/) {`) - the file holds no other `*/`, so lines 185..EOF are blanked, hiding the 17
`__builtin_` lines at :218-306. **No effect on this diff's results, verified two ways**: (a) all 17 sit under
`#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)` (:195-309) - dead for the MSVC host anyway, so a
correct stripper also reports zero findings from the file; (b) a tree-wide re-scan of all 1403 sources with a
correct reference stripper changes `builtin_scan`'s output in **0 files** - the 126-finding list is complete for the
current tree either way (my independent audit, below, also found 0 missed uses). The tests miss it because
`test_comments_are_not_uses` (tools/test_win_syntax_check.py:150-158) covers `//` and a multi-line `/* ... */`
with the use inside, but not a same-line close followed by a use.

Recommendation: fix `_strip_comments` (look for `*/` after the `/*` on the same line before blanking/arming the
block state - ~6 lines, one function) with the isolation case as a regression test, **before the scan is relied on
for future work**; the merge itself is not blocked by it (advisory scan, current-tree output verified correct).

### 2. (low - verification) the C++ VLA gate is not confirmed to fire - tools/win_syntax_check.py:62-72, :75-83

The task's motivating failure was C++ VLAs (expert.cpp's `float xq[H]`). The gates are `-Werror=vla` (WIN_BASE)
plus `-Werror=vla-cxx-extension` (GNU_EXTRAS, kept only where the clang knows the group). `probe_flags` verifies a
clang *knows* the warning group (empty-input compile, drops "unknown warning option"/failure), not that the warning
*fires* on a C++ VLA under `--target=x86_64-pc-windows-msvc -fms-compatibility`. No clang exists in this sandbox
(the report's own live run is blocked too), so this could not be checked here. If neither group fires in C++ mode,
the cross-check silently misses the VLA class - bounded risk: the next real MSVC build fails loudly on any
surviving VLA. Manager's two-minute check: put a runtime-sized array (`float a[n]`, n a parameter) in a scratch
.cpp and run the tool's command line over it (or the tool on the file) - expect exit 1; consider pinning the case
in the Live test once SAGUARO_WIN_SYNTAX is set. (Also probe-able: the probe runs `-x c`, tools/win_syntax_check.py:80
- a C++-only group should survive a C-mode probe on clangs that know it; the VLA check above settles it empirically.)

### 3. (nit) the scan never inspects directive lines for `__builtin_` - tools/win_syntax_check.py:305-310

`builtin_scan` checks `__builtin_` only on non-directive lines, so a `__builtin_` inside an `#if`/`#elif` condition
is invisible. Exactly two such occurrences in the tree (found by the audit below): src/kernels/cuda/glm_fast.cu:2194
(inside `__has_builtin(__builtin_amdgcn_sudot4) && ...`; the real call site at :2196 *is* reported) and
include/maya/hip_compat/intrinsics.hpp:26 (the whole file body sits under `#if defined(__HIPCC__)` at :6 - dead for
the MSVC host, zero findings expected). Both benign: a compiler supporting `__has_builtin` evaluates the query
(false off-amdgcn), and cl.exe would fail loudly - not silently - on such a condition if it ever evaluated one.
The report's open question 2 lists `__has_builtin` as a blind spot but frames the blind spots as "report, never
hide"; directive-line occurrences are hidden. Worth one sentence in the docstring (:21-27) or the open questions.

## Verified (re-run here, CPU-only)

- **The plan-named test module**: `python -m unittest tools.test_win_syntax_check -v` at HEAD (repo venv,
  `CUDA_VISIBLE_DEVICES=`, `TMPDIR=scratch/tmp`): **23 OK, 1 skipped** (Live - SAGUARO_WIN_SYNTAX unset) - matches
  the report. `py_compile` clean on both tool files; `tools/win_syntax_check.py --help` loads the module end to end.
- **Full-tree scan re-run** (scratch/run_builtin_scan.py): 1403 sources, **126 findings in 29 files**, output
  byte-identical to the coder's scratch/builtin_scan_final.txt. Per-file counts match the report's triage groups
  exactly: A 49 (math_constants.h 2, iq_kernels.cu 6, native_mmvq.cu 6, moe_f16_common.cuh 8, moe_f16_kq.cu 14,
  wmma_gemm.cu 12, hip_compat/cuda_runtime.h 1), A' 42, B 29, C 6. The pre-fix run (scratch/builtin_scan_out.txt):
  128 in 30 files including src/ds4/ds4_model.cu:1707,1711 - the two lines the fix removed; the report's
  "1705-1711 before the edit" block matches the old file's lines.
- **Independent false-negative audit** (scratch/review_hidden_check.py, written for this review): 409 raw
  `__builtin_` lines across engines/qfn, src, include, tests, bench (grep and Python agree) = 126 reported +
  22 blanked-as-comment + 257 under provably-dead branches + 2 directive lines (finding 3) = **0 missed uses**.
  The 22 blanked lines are the 4 genuine `//` notes (qsa_select.cu:22, moe_fused_iq.cu:1282, wmma_gemm.cu:9-10,
  ds4_model.cu:1706) plus the 17 strata_hip.h lines of finding 1. The dead-branch model was spot-checked and is
  sound: `__HIPCC__`/`__CUDA_ARCH__`/`__HIP_DEVICE_COMPILE__`/`__HIP_PLATFORM_AMD__`/`__x86_64__`/`__GFX1x__`/
  `__gfxNNN__` guards, `__CUDA_ARCH__ >= 750` comparisons, `&&`/`||` precedence (U&&F=F, F||U=U), `#else` polarity,
  an earlier taken branch hiding `#elif`/`#else`, backslash-continued conditions - all conditions hiding a use are
  ones cl.exe and nvcc's host pass certainly do not take.
- **The ds4 fix** (src/ds4/ds4_model.cu:1706-1720): re-ran scratch/bitcast_equiv.cpp (g++ -O2 -std=c++17 -pthread;
  old `__builtin_bit_cast` CAS loop vs the new `std::memcpy` loop verbatim, 500k random values plus the edge set
  {0, -0, 1e-5, subnormal, 3.4e38}, single-thread and 8 threads): **PASS**, bit-identical finals. `<cstring>` is
  included (:84); memcpy is strict-aliasing safe; the loop re-reads `curf` from the updated `cur` after each failed
  exchange exactly as the old condition re-read `cur`, and the log line reloads the atomic fresh (:1715-1719) as
  before. **Feature OFF unchanged**: both call sites are gated by `if (index_check)` (:24973, :24985;
  `index_check` = SAGUARO_DS4_INDEX_CHECK, :1680), so with the env unset `index_check_rows` never runs.
- **Generated files**: the diff touches neither serve/qfn_engine.py nor engines/qfn/serve/server.py (the
  source+generator rule engaged nowhere, as the report says).
- **Locks / threads / stdout**: no new locks; the scan runs single-threaded after the ThreadPoolExecutor joins
  (tools/win_syntax_check.py:420-439); BUILTIN lines print in sorted-file, per-file line order - deterministic, no
  interleaving with the FAIL lines; the exit code is unchanged (:441, the scan is advisory by design).
- **Paths / secrets**: the diff carries no path outside the repo and no secret (the only absolute path in the range
  is the sanctioned venv interpreter in REPORT-win-check-gnu-ext.md).
- **Commit hygiene**: the three task commits + the report commit are each a single named path (ab6c3cc49
  tools/win_syntax_check.py; 934c79dd8 tools/test_win_syntax_check.py; 57aa71f17 src/ds4/ds4_model.cu; 67bbd7c38
  REPORT-...), no Co-Authored-By/Claude-Session/Assisted-by trailers, PLAN-win-check-gnu-ext.md uncommitted,
  scratch/ uncommitted.
- **The merged base** (q1-win-builtins, inside the diff range - reviewed as part of it): the session_log.cpp stubs
  (:59-71) match the header declarations (engines/qfn/include/strata/core/session_log.hpp:73-82) and exist only in
  the `#ifdef _WIN32` branch (Linux untouched); expert.cpp's std::vector fix (:589,597) keeps results identical
  (xq/ff fully written before use; the only difference is ~12.8 KB of zero-init on the scalar fallback path -
  negligible); native_hadamard_test.cpp:287's `std::bitset<32>` count equals `__builtin_popcount` for r, c < B=128
  (:40); qsa_select.cu's `qsa_ctz64` (:23) is equivalent at its call site (:2130 - called only when nc is a power
  of two >= 1, so v is never 0); the CMake changes are Windows/clang-cl only (NOMINMAX :19-21 under `if(WIN32)`;
  the clang-cl branches :1841, :2737 gated on MSVC AND Clang) - Linux behaviour untouched; the glob loop
  redundantly re-adds flags already set explicitly on expert.cpp/q2_avx2.cpp (harmless duplicates).
- **windows.yml**:101 runs `unittest discover -s tools -p "test_*.py"` on a Windows runner - the new tests run
  there, and the probe test skips on win32 (tools/test_win_syntax_check.py:102), as the report says.

## The manager's list

GPU (left to the manager per the task rule; none is needed for this diff - Python tooling plus one host-side line):
optional on-card confirmation of the changed path - a saguaro-ds4 run with `SAGUARO_DS4_INDEX_CHECK=1` on any CUDA
card (the index-check log line prints every 256 calls; the bits it reports are the fixed code's). No other GPU test
exists for this diff.

Non-GPU, in order:
1. Finding 1: fix `_strip_comments` + the regression test (before the scan is relied on for future work).
2. Finding 2: the VLA-fires check above; then the report's live cross-check run (clang 18+ and an xwin splat, both
   databases) - expect the BUILTIN lines to be exactly the 126 listed (minus the database-less files of groups
   B/C), no new ones, exit 0.
3. The next real Windows MSVC build (mortar win11 VM) - the report's item 2 stands.

## Notes (no action)

- moe_mmq_tab.cuh:61-70 skips the signature static_asserts under `!defined(_MSC_VER)`; clang-cl also defines
  `_MSC_VER`, so it skips too although clang-cl could keep them (clang drops `__restrict__` from function types).
  Harmless - the SHA-256 fingerprint still guards drift.
- The report's housekeeping says the report was "force-added past the shared info/exclude that names
  REPORT-win-check-gnu-ext.md"; `git check-ignore` at review time lists REVIEW-RESULT.md and
  PLAN-win-check-gnu-ext.md but *not* that report - whether a force-add was needed at commit time is not verifiable
  from here; immaterial either way.
- The plan's "never commit REPORT/PLAN files" line vs the committed REPORT (67bbd7c38): the report flags the
  tension itself and cites the house precedents (69d8631f5, 06c6fa916, 7074db5f6 commit reports; 6138a04be,
  cdbbb08c7 drop them at merge) - the manager's call at merge, as the report says.
- The scan's remaining documented blind spots (file-local `#define`s - hy4_tp.cpp:226's HY4_X86, 1 listed finding;
  a comment inside a string literal - none in the tree) err toward reporting; the audit above confirms they hide
  nothing in the current tree.