# Review of RC2 (1.2.6) - tools/check_pre75.py, the CI read that the Pascal-tier engines guard their sm_70+ intrinsics

MERGE-WITH-NITS

Scope reviewed: `git diff 429bbf1f3c470b0f2aff4598d8520fa6e22d0da3..HEAD` = four code/doc commits
(72efa6757 + e88334142 tools/check_pre75.py, 38aad5c92 tools/test_check_pre75.py, ab26e12c0 tests.yml +
RELEASE-CHECKS.md, 26eb23e0c REPORT). Nothing outside those five files is touched: `serve/`, `engines/` and
`src/` are unchanged, so the runtime's feature-off paths are byte-for-byte identical to the base by
construction - and `git diff 429bbf1f3..HEAD -- serve/qfn_engine.py engines/qfn/serve/server.py` is empty,
so the generated-file rule (change the source, re-run tools/saguaro/extract_qfn_engine.py) is not engaged
and was not bypassed. No secrets; no path outside the repo: the checker reads only `CMakeLists.txt`,
`src/...` and `engines/qfn/...` under the repo root (tools/check_pre75.py:176-197).

## Verified correct

- The check passes on this tree and says exactly what the report says: `python tools/check_pre75.py` printed
  `check_pre75: 86 CUDA source(s) ... every sm_70+ intrinsic sits in a guard the sm_61 pass does not
  compile`, exit 0; the scan set is 10 files in the ik2 world + 76 in the qfn world. The ik2 mailbox fix
  1a4b5a427 **is** an ancestor of the base (checked with `git merge-base --is-ancestor`), as the report
  claims, and its guard src/ik2/ik2_kernels.cu:8102 is the form the load-bearing test strips.
- `python -m unittest tools.test_check_pre75`: Ran 5 tests - OK (CPU only, run with TMPDIR pointed at
  ./scratch). The fixtures really exercise the change: both worlds' own semantics are pinned (a
  `SAGUARO_PRE75_BUILD` body is an offender in the qfn world, its `#ifndef` counterpart an offender in the
  ik2 world, test_check_pre75.py:37-39 vs :61-62), the multi-line asm body, the included `.cuh`, the
  HIP-only and host-only drops, and the exact-offender-set assertion (test_check_pre75.py:107-114) also
  pins that a file no target names stays unscanned.
- The read agrees with the real sources, checked independently of the tests: the macro-mediated guard at
  engines/qfn/src/prefill/kernels.cu:719-723 (`#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800` →
  `#define STRATA_GDN_CP_ASYNC 0`, read via the file's own `#define` tracking) correctly drops the five
  `cp.async` asm sites (:726, :733, :740, :745, :989) for the sm_61 pass; flipping that define to 1 in
  memory made the checker name exactly those five lines. wmma_gemm.cu's RDNA3 wmma builtins stay clear
  because their `__gfx1100__` guards are unknown macros (counted undefined), and iq_kernels.cu's real
  `wmma::` body is behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700`
  (engines/qfn/src/kernels/cuda/iq_kernels.cu:5932) - dropped, correctly.
- The target list matches the real Pascal build, not a convenience: the qfn_engine ExternalProject builds
  exactly `strata strata_kq strata_kq_tab` (CMakeLists.txt:1982 for Ninja, :1995 for Makefiles), and
  `saguaro-ik2` pulls `ik2_kernels` through its link line (CMakeLists.txt:1100, :1113) plus its Pascal
  sources (:1104) - the checker resolves all three paths, including `${_ik2_lane_sources}` from its `set`
  (:1109, :1111). `strata-dsv41`/`strata_q36ref` and the other executables are correctly *not* scanned;
  `strata_kq_tab`'s generated `mmq-tab-*.cu` (CMakeLists in engines/qfn:2212) come from outside the tree,
  which the report states openly.
- CI and docs land where the plan asked: the step sits beside the hip_compat read in the python job
  (.github/workflows/tests.yml:41-42), the checker is stdlib-only so the venv step's packages are not a
  dependency, and the tools discover step (:85) runs the test module too. The RELEASE-CHECKS.md row adds
  the P40 sm_61 build line beside the other can't-CI-do-it entries.
- Locks / threads / stdout interleaving: none in the diff - the checker is a single-process, single-output
  script that prints one line per offender and exits; the CI runs it as its own step. No non-reentrant
  lock is acquired anywhere in the new code, and no engine, CUDA/HIP binary or GPU was run here either.

## Findings

- [Medium, latent] A multi-line `#if`/`#elif` (condition continued with `\`) is evaluated line-wise:
  `compiled_lines` matches only the directive's first line (tools/check_pre75.py:269), `eval_if` then hits
  the unparseable tail and its "counted as compiled" fallback returns True
  (tools/check_pre75.py:256-257) - so the branch **steals** the chain and every later `#elif`/`#else` body,
  intrinsics and all, goes hidden. That direction is fail-open, while the docstring's promise (line 256)
  only describes the safe direction. Four scanned files write their conditions this way today
  (engines/qfn/src/kernels/cuda/iq_kernels.cu:4437, qsa_prompt_attn.cu:1895, qsa_select.cu:484,
  prefill/moe_f16_common.cuh:38); none hides an offender - re-running the check with continuations
  pre-joined gives the identical verdict - so this is not a today-bug, but a future guarded-`#else`
  carrying an unguarded intrinsic would pass CI silently. Suggested fix: join `\`-continued directive
  lines (counting them, so line numbers stay) before evaluating.
- [Low] One file, one world, silently: `cuda_files` returns `{file: world}` and writes the qfn pass into
  the same dict after the ik2 pass (tools/check_pre75.py:185, :197), so a `.cu`/`.cuh` reachable from both
  engines' include closures would be checked **only** under `SAGUARO_PRE75_BUILD`, the ik2 read dropped
  without a word. Unreachable today (the two bases lists, :182-183 and :193-195, are subtree-disjoint -
  verified: 10 + 76 = 86, no overlap), but one `#include "../../src/..."` from engines/qfn would trip it.
  A collision assert, or a set of worlds per file, would keep the promise cheap.
- [Low] The gap the check cannot close, beyond what the report's "Left to the manager" says: the scanned
  MMQ sources compile against llama.cpp/ggml headers that are not in this checkout and are reachable from
  no include base - `#include "common.cuh"` / `"mmq.cuh"` at engines/qfn/src/prefill/moe_mmq.cu:6-7,
  mmq_kq_lib.cu:8-9, ggml_cuda_host.cu:4 (their real dirs are `SAGUARO_GGML_DIR`, engines/qfn/CMakeLists.txt:2056-2060).
  Whatever those headers hold - llama.cpp has wmma and cp.async in its MMQ path - the sm_61 build of
  strata_kq/strata_kq_tab will meet but this read never sees. The P40 build stays the only proof for that
  corner; the report already names it, and the row in RELEASE-CHECKS.md is what makes the residual risk
  acceptable.
- [Low] `ASM` matches `asm`/`__asm__` only (tools/check_pre75.py:227), not nvcc's `__asm` alias, and
  `raw_asm_text` reads at most 13 lines from the `asm (` line looking for `);` (:233) - a PTX keyword
  arriving after a longer asm body would slip past. No use of either today (grepped: zero `__asm`, and the
  tree's asm sites close well inside the window).
- [Nit] `main()` walks the whole tree a second time to print its clean-run count (tools/check_pre75.py:333,
  after the walk inside `check()` at :328-322) - harmless, but `check()` could return the file count once.
- [Nit] `EXCEPTIONS` keys on (file, name) (tools/check_pre75.py:43), so silencing one offender mutes every
  same-named call in that file; the test says so honestly ("the whole file stays",
  tools/test_check_pre75.py:121). Fine at an empty list; worth a line in the `EXCEPTIONS` comment if it
  ever fills.
- [Nit] The report's `maya_changed.py` bracket-in-string hole (REPORT section "Notes and choices") is
  confirmed real and confirmed out of this plan's scope - agreed it deserves its own card.

## What I ran (CPU only, one module at a time, no GPU, no CUDA/HIP binary, no engine)

| Command | Result |
|---|---|
| `python tools/check_pre75.py` | the 86-source clean line, exit 0 |
| `python -m unittest tools.test_check_pre75` | Ran 5 tests - OK |

Plus the read-only probes above (in-memory guard flips, world-overlap fixture, continuation-join rerun) -
no tree file was edited; scratch holds the temp state only.

## Left to the manager (needs the cards, as the report lists)

Build `saguaro-ik2` and the qfn_engine project's `strata`/`strata_kq`/`strata_kq_tab` for sm_61 on the P40
box, and run the sm_61 GPU test binaries `ik2_kernels_test`, `strata_fmt_gpu_test`, `ik2_off_test`,
`ik2_pascal_bench`. None of that was run here.
