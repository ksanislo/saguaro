# REVIEW-RESULT — arch14-kernel-libs

**Verdict: MERGE-WITH-NITS**

## Scope

`git diff ec20e9978..HEAD` is two new Markdown files and nothing else: `docs/design/arch14/arch14-kernel-libs.md`
(+121, commit `01f2238ca`) and `REPORT-arch14-kernel-libs.md` (+45, commit `ef228e1d1`). No code changed, so
feature-OFF byte-identity, locks/threads/stdout interleaving and the generated-file rule
(`serve/qfn_engine.py`) are all N/A — the file is not in the diff and nothing under `serve/`, `engines/`, `tools/`,
`src/` or the CMake files moved. The plan (`PLAN-arch14-kernel-libs.md`) is INVENTORY ONLY — "No code changes, no
builds, no GPU runs" — and names no test modules, so none were run (the coder ran none; neither did this review).
I verified the inventory's load-bearing claims against the tree by reading, ~60 of them; the large majority
reproduce exactly. Findings below are all nit level; none blocks.

## Findings

### N1 — the vision helpers' "builds with `native`" is the example comment, not the build (doc:55, doc:120-121)

The doc's section-2 row (arch14-kernel-libs.md:55) gives the vision helper's target as `native`, and open question 4
(arch14-kernel-libs.md:120-121) builds on it: "The vision helpers build with `native`
(tools/vision/CMakeLists.txt:5) — a build-time machine dependency 1.4 explicitly wants gone". The cited lines
(`tools/vision/CMakeLists.txt:5`, `engines/qfn/tools/vision/CMakeLists.txt:5`) are comment lines showing an example
manual configure command; neither vision project sets `CMAKE_CUDA_ARCHITECTURES` anywhere, and the shipped setup
passes the cards' compute capabilities explicitly — `saguaro.py:5061-5063` (maya-vision:
`-DCMAKE_CUDA_ARCHITECTURES=` joined from `archs`) and `saguaro.py:10136-10138` (strata-vision, same shape). A
manual build without the flag would fall back to nvcc's own default — sm_75 on CUDA 13 per this repo's own root
comment (`CMakeLists.txt:228-231`) — not `native`. So the "builds with native / build-time machine dependency"
framing overstates the shipped path: the only `native` usage is the commented example. The action item ("small
helper; leave for later", "must be on the list") is harmless either way — the vision build does take build-time arch
flags, just explicit card data like every other target — but the rework should not chase a `native` dependency that
the setup path does not have.

### N2 — the sm_61 defaults table is no longer "empty" (doc:105)

arch14-kernel-libs.md:105 describes `SAGUARO_SM61_DEFAULTS` as "empty until a P40 sweep". The table has one member
since issue #4: `engines/qfn/src/core/nv_defaults.cpp:74-78` sets `SAGUARO_PATTN_SM60=1` (measured on 2x P40,
+4.4..+5.8% reads, bit-for-bit tokens). The "empty until a P40 sweep measures it" wording matches the stale
`CHANGELOG.md:936-937` entry, which the doc cites. The substance holds — further members are gated on the P40 sweep
(`nv_defaults.cpp:72-73`: "a switch joins only when it is faster on a P40 AND its greedy tokens equal the default's")
— but the inventory should say "one member, more gated on the sweep", not "empty".

### N3 — strata_kernels is 59 files, not "~55" (doc:52)

arch14-kernel-libs.md:52 says `strata_kernels` takes "the whole `src/kernels/cuda/*.cu` set of engines/qfn (~55
files)". The target lists 59 `.cu` files (`engines/qfn/CMakeLists.txt:563-613`; the last line is :613, one past the
doc's cited :563-612 range). The directory holds 61; the two not in the target are `hc_q8_load_bench.cu` (an
EXCLUDE_FROM_ALL bench, `engines/qfn/CMakeLists.txt:622-623`) and `qsa_scores_gfx1100_test.cu`. "The whole set" is
59 of the directory's 61 — worth stating precisely since the 1.4 lib manifest would want the exact list.

### N4 — strata_mmq_w4a4 is "12x → 12xa", not "sm_120a only" (doc:67)

arch14-kernel-libs.md:67's arch rule for `strata_mmq_w4a4` is "sm_120a only". The code rewrites every 12x arch:
`engines/qfn/CMakeLists.txt:2138-2139` transforms `^(12[0-9])$` → `\1a` (and the `-real`/`-virtual` form), and the
comment at :2134 says "12x -> 12xa" — so an sm_121 list gets 121a too. The doc's own "what" cell quotes the rewrite
correctly; only the rule column over-narrows.

### N5 — a cluster of line references off by a few lines (claims all true; cites imprecise)

The doc header (arch14-kernel-libs.md:4) says "Every claim below is a `file:line` in this worktree"; these misses
are the exceptions (each verified against the tree):

1. arch14-kernel-libs.md:89 cites `CMakeLists.txt:279` for the `-real`/`-virtual` suffix parse; the parse comment is
   at `CMakeLists.txt:293` ("# 120-real / 120-virtual are still 120"); :279 is inside the native-expansion loop.
   (The `engines/qfn/CMakeLists.txt:296` half of the same cite is exact.)
2. arch14-kernel-libs.md:16 attributes "(display-card problem, #56)" to `CMakeLists.txt:249-290`; the #56 comment is
   at `CMakeLists.txt:243`, six lines above the cited range (the drop-Pascal-beside-Volta behaviour it describes is
   in range, :266-290).
3. arch14-kernel-libs.md:20 cites `engines/qfn/CMakeLists.txt:277-283, 312-317` including "(MSVC) shared cudart";
   the MSVC shared-runtime code is at `engines/qfn/CMakeLists.txt:284-289` (#585), outside both cited ranges (the
   claim is true there).
4. arch14-kernel-libs.md:21 cites `CMakeLists.txt:2614-2616` for the empty `SAGUARO_MMQ_TAB_TYPES` +
   `SAGUARO_MMQ_TAB_KQ_TYPES` list; those are at `CMakeLists.txt:2617` (the doc's own :63 cites :2617 correctly).
5. arch14-kernel-libs.md:24 and :92 cite `saguaro.py:2109-2111` for `nvcc_range()`; the function is at
   `saguaro.py:2106-2110` and the Blackwell `(12, 8)` line is at :2108, one line before the cited range (the
   CUDA-13 line is at :2109, in range).
6. arch14-kernel-libs.md:107 cites `CMakeLists.txt:2559-2575` for the all-old engines/qfn split; the all-old branch
   (outer generator :2589, `SAGUARO_QFN_ISA_FLOOR` :2595-2597, outer compilers :2598-2599) is at
   `CMakeLists.txt:2587-2600`, past the cited range (the claim is true there; the range covers the T4-side defaults).
7. arch14-kernel-libs.md:112 cites `CMakeLists.txt:1213` for the `MAYA_DS4_IQ_ONLY` define; the defines are at
   `CMakeLists.txt:1210` (maya-mm3) and :1233 (maya-hy4); :1213 is maya-mm3's hipblaslt link line. (`1660-1666` for
   `MAYA_LING_SWIGLU` is correct — :1663-1666.)
8. arch14-kernel-libs.md:25 attributes "tools/check_pre75-gated sources" to `tools/build.py:68-98`;
   `tools/build.py` never mentions check_pre75 (the gate is a separate source reader — `tools/check_pre75.py`,
   referenced as a comment at `CMakeLists.txt:1007` and `saguaro.py:617`). The `--arch` claim itself is correct
   (`tools/build.py:67-69`).

## Verified (the load-bearing claims, all reproduce)

- Global: 0 `.hip` files in the tree; 276 `.cu`/`.cuh` outside `third_party/` and `ref/` (doc:7-9). HIP relabels
  `.cu` via `file(GLOB_RECURSE ...)` + `LANGUAGE HIP` at `cmake/hip_backend.cmake:137-143` (doc:8, report:20).
- Arch selection: root `native` default before `enable_language` with the CUDAARCHS escape
  (`CMakeLists.txt:234-235`, comment :228-233); native expansion drops <sm_60 and Pascal-beside-Volta+
  (:249-290); sm<60 FATAL_ERROR (:292-305); Pascal `-Xptxas -dlcm=ca` (#212) appended to all CUDA flags
  (:313-321, append at :320); engines/qfn default 120 (`engines/qfn/CMakeLists.txt:269-270`); `_strata_pre75` →
  `SAGUARO_PRE75_BUILD=1` (:277-283, :312-317) and the MSVC shared-cudart fix (:284-289); ExternalProject
  `_qfn_archs 75` default with the all-old pre-75 list (:2560, :2587-2588) and the always-on
  `-DSAGUARO_MMQ_TAB=ON` + types (:2616-2617); HIP path with "No kq libraries on HIP" (:2625-2654, comment :2626);
  `arch_setting()` by name, never native (`saguaro.py:3088-3092`); `nvcc_range()` (:2106-2110) and
  `cuda_arch_refusal()` (:2157-2169); `tools/build.py --arch` CC-or-gfx (:67-69).
- Floors: `saguaro.py:133` (60), :610/:674 (61/61), :713-714/:768 (70/80/70); `tools/hy4_fit.py:17` (70),
  `tools/ik2_fit.py:39` (60), `tools/ling_fit.py:81` (61), `tools/qfn_fit.py:36` (61); `QF.SM75` ISA-floor decision
  (`saguaro.py:3095-3110`, `HY4F.MIN_CC` used at `saguaro.py:2388`).
- Per-engine sources/filters: maya_core (:691-697), maya_kernels (:706-720+), maya_engine (:860), maya_prefill
  (:981), maya exe (:992); maya-ds4 with the guard comment and `tools/check_pre75.py` gate (:1000-1015, PDL PTX
  sm_90 at :1003-1004, `src/ds4/ds4_pdl.cuh:21,26` griddepcontrol); `_mm3_archs` sm_70+ filter (:1177-1191, applied
  :1410-1416) and the mm3 exe with `src/ds4/ds4_iq.cu`/`ds4_lt.cu` GGUF sources (:1196, :1201-1210); maya-hy4
  (:1221-1232, no target-side arch property, `HY4F.MIN_CC`); ik2 `_ik2_archs` sm_60+ with 90→90a and all/all-major
  (:1441-1463, applied :1575-1578), `ik2_kernels` + `ik2_pascal.cu`/`SAGUARO_IK2_PASCAL=1` k::arch_class 60
  (:1474-1480); ling sm_61+ filter (:1611-1634, applied :1708-1709), exe source list incl. `glmd_dec.cu`/
  `glmd_batch.cu`/`ds4_iq.cu`/`ds4_lt.cu` (:1643-1649), attn_tc/attn_flash major≥7 device gates (comment :1588-1589).
- Libraries: `strata_kernels` 59 files (:563-613); `strata_prefill` (:918); `strata` exe → OUTPUT_NAME saguaro-qfn
  with the EAGER note (:961-962, note at `engines/qfn/CMakeLists.txt:105-109`); `strata_kq` SHARED with static CUDA
  runtime + its own ggml_cuda_host copy (:2209-2237, add_library :2217, properties :2227), ~3.8 MB VRAM rationale
  (:91, :2110-2111), gfx906 keeps the types in strata_mmq (:2114-2118), CUDA-only (whole block inside
  `if(SAGUARO_ENABLE_CUDA)` :2086); `strata_kq_tab` (:2238-2267, add_library :2244, generated `mmq-tab-<type>.cu`
  :2252-2256), "+15 MB / 36-38 MiB sm_86 / 175 s" (:104-112), `SAGUARO_MMQ_KQ=1 SAGUARO_MMQ_DIRECT=1` opt-in
  (:113-116), "same tiles, same launch, same bits" (`engines/qfn/src/prefill/mmq_kq_tab_lib.cu:5`); ABI header
  (`engines/qfn/include/strata/prefill/mmq_kq_abi.hpp:1-45`, version 2, lib names, typedefs, tab fns); loader
  (`engines/qfn/src/prefill/mmq_kq_loader.cpp:1-120`: dlopen :66, symbol resolution :81-84, SAGUARO_MMQ_DIRECT
  :70-96); `strata_mmq`/root `maya_mmq` (:2102-2106; `CMakeLists.txt:2372`, :2423; `SAGUARO_QFN_GGML_DIR` :2534;
  TQ overlay instances tq2_t/tqk6/tqk7/iq1_m/iq1_s :2124-2130; overlay file
  `engines/qfn/cmake/strata_ggml_tq_overlay.cmake` exists); `strata_mmq_w4a4` 12x→12xa with run-time W4A8 fallback
  (:2133-2141); root `ik2_kernels` (:1474-1480); `strata_fmt` host-only with optional zstd (:1424-1436).
- HIP: default gfx1100 (`cmake/hip_backend.cmake:4-6`); arch classes validated/community/unvalidated/wave64
  (:14-22); `MAYA_HIP_WAVE64` + `-ffp-contract=on` for gfx942/gfx950 with the GEMV-parity note
  (:52-70); `MAYA_HIP_ARCHS` compiled in + the run-time device check (:73-75, `src/core/device.cu:28-40`);
  `MAYA_HAS_WMMA=1` only for the seven WMMA archs, ROCm 7 dropping rocWMMA (:79-90); `maya_hip_runtime` with
  force-included hip_compat `cuda_runtime.h` (:120-134); engines/qfn gfx906 compat block
  (`engines/qfn/CMakeLists.txt:248-267`) and wave32 block (:86-129, first-use note :92);
  `tools/check_hip_compat.py:115-272` (PTX regex :117, header mapping, final verdict).
- PTX/JIT: no `-gencode …,code=compute_*` / fatbin-embedding anywhere in the repo's build files (the only
  `generate-code=arch=compute` hit in the tree is a test fixture, `tools/test_win_syntax_check.py:32`); the
  `-real`/`-virtual` suffixes are parsed and never requested (doc:89 substance — cite miss N5.1); ds4's PDL PTX is
  the one PTX the kernels carry, guard-compiled (`CMakeLists.txt:1004`, `src/ds4/ds4_pdl.cuh`).
- Defaults: `SAGUARO_MMQ_KQUANTS` ON (:95), `SAGUARO_Q6K_EXPERTS` ON (:96-102, +19 KB sm_60 note :97),
  `SAGUARO_MMQ_TQ_OVERLAY` ON (:94), `SAGUARO_MMQ_TAB` OFF (:112) but root passes ON with empty types +
  q4_k;q5_k;q5_1;q6_k;q8_0 (`CMakeLists.txt:2616-2617`), `SAGUARO_ORCA_Q4KS_MMQ` OFF (:103);
  `SAGUARO_PRE75_BUILD` derived from the arch list with the dp4a.hpp replacements
  (`engines/qfn/CMakeLists.txt:277-317`, `engines/qfn/include/strata/kernels/dp4a.hpp` exists); run-time per-arch
  tables sm_86/sm_75/sm_60/sm_61 (`engines/qfn/src/core/nv_defaults.cpp:19-101`; "ON by default since K1" at :37;
  N2 for the sm_61 "empty" wording); qfn arch split + `SAGUARO_ISA_FLOOR` (`CMakeLists.txt:2559-2600`,
  `saguaro.py:3095-3110`).
- Open questions 1-3 reproduce (duplicated kernel sources with the per-engine defines — `CMakeLists.txt:1215-1219`,
  :1663-1666; strata_kq's static-runtime isolation — `engines/qfn/CMakeLists.txt:2209-2210`, :2227; no-PTX safety
  net — `src/core/device.cu`, ds4 `tc_ok`). Open question 4 is N1.

## Plan compliance

- File written at the required path `docs/design/arch14/arch14-kernel-libs.md` as a table of file:line / what /
  engines / suggested 1.4 handling (sections 1-6), plus four open questions (section 7). Committed at a named path
  (`01f2238ca`, single file), no attribution lines, author/committer Ken Sanislo only.
- "No code changes, no builds, no GPU runs": held — the diff is the doc + the report only; `scratch/` was left
  empty (gitignored, `.gitignore:22`); nothing was built or run on a GPU.
- The report (`ef228e1d1`, named path) matches the doc and the tree: commit id, the no-`.hip`/relabel claim, the
  duplicated-arch-selection claim (`CMakeLists.txt:2560`), the libstrata_kq sizes, the PTX/JIT absence, the
  default-on options, and "Tests run: None — the plan names no test modules" are all accurate. Its open-questions
  summary matches section 7.

## Commit hygiene

Two commits over the base, each touching exactly one named path (`docs/design/arch14/arch14-kernel-libs.md`,
`REPORT-arch14-kernel-libs.md`), no `git add -A` residue, no Co-Authored-By / session / assisted-by lines, tree
clean. Both files are past the shared `info/exclude` (which names `REVIEW-RESULT.md` at line 42 and
`REPORT-arch14-kernel-libs.md` at line 665 — queried via `git check-ignore`, not read); the report commit's
force-add follows the house pattern. No paths outside the repo and no secrets in either file (grepped for
`/data`, `/tmp`, `/opt`, `/home`, token/secret/key/password: no hits).

## Tests run

None — the plan names no test modules (inventory-only, builds and GPU runs forbidden), so the brief's "run the
test modules the plan names" has an empty set. Everything above was verified by reading the tree and git.

## GPU tests left to the manager

None required: no code was built or changed, so no GPU regression is possible from this diff. For reference, the
report already lists the area's GPU-dependent checks it did not run (configure-time arch messages,
`tools/check_pre75.py`, `tools/check_hip_compat.py`) — none is needed to land an inventory.

## Process notes

Read-only review: no code edited, nothing committed but this file. Commands run: git reads (log/diff/status/
check-ignore), `sed`/`grep`/`find`/`ls`/`wc` over in-worktree paths only, three temp lists under `scratch/`
(gitignored). No GPU, no engine, no nvidia-smi, no build, no test module, no sub-agents; no path outside the
worktree read, listed or written; relative paths only, no `cd`, no `git stash`.