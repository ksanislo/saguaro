# FIX report for the V1 vendor-ggml review (REVIEW-RESULT.md, verdict FIX-FIRST, base de89cf7d3)

FIXED 2026-12-03, four commits on top of the reviewed HEAD: F1 (610baa872), F2 (4c2493f17), the
vendor_ggml nit (f07d47853) and the tq-overlay glob nit (fba7e5e68). No GPU touched: no CUDA/HIP test
binary, no engine, no nvidia-smi - CPU tests and nvcc configure/compile probes only (sm_75, CUDA 13.1),
one module at a time, output under scratch/. No network. serve/qfn_engine.py and engines/qfn/serve/server.py
untouched - both stayed out of this diff, so no extract_qfn_engine.py obligation.

## F1 (major) - fixed, 610baa872: refresh_engine's metal branch learns "vendored"

The finding: the default Mac QFN build stamps `"llama": "vendored"` (compile_engine_metal_qfn), and the
metal branch of refresh_engine read that stamp with `Path(meta.get("llama") or ...)` - `Path("vendored")`
has no ggml/CMakeLists.txt, so every engine-source update died on "llama.cpp's source (vendored) ... is
gone", forever, since --setup --rebuild re-stamps "vendored". And the metal stamp is shared: whichever of
qfn-metal / maya-metal compiled last wrote the one "llama" field the other's refresh then read.

The change (saguaro.py, refresh_engine, `if cfg.get("backend") == "metal":`):

- `target == QFN_TARGET` now goes through `llama_in_stamp(meta)` - the reader the hip/intel/cuda branches
  already used: `"vendored"`, a missing value, or a --llama-dir checkout that has since gone all read as
  None, and `compile_engine_metal_qfn` builds from the vendored third_party/ggml (the same pin; its
  `if llama` at the -DSAGUARO_GGML_DIR line tolerates None). A live checkout in the stamp is still used.
- maya-metal keeps its strict checkout requirement (ggml-metal is not vendored), but a stamp value of
  `"vendored"` - which only a qfn build on the box can write - now falls back to the fetch location
  `third_party/llama.cpp` instead of `Path("vendored")`, so a qfn-metal build no longer breaks a GLM
  metal refresh on a box that has the checkout where --setup put it; a box without one still fails early
  with the existing hint.

Proof here: py_compile green; the qfn path is the same helper the three non-metal branches use, and
compile_engine_metal_qfn's None handling is the default-build path every fresh Mac install takes anyway.
The real exercise is Mac-only - the manager's row 4 ("A Mac") now includes exactly F1's path: set up QFN
on the vendored ggml, simulate an engine-source update, the refresh must rebuild instead of failing on
the stamp.

## F2 (medium) - fixed, 4c2493f17: the empty ggml defines are passed too

The finding: all four configure sites (compile_engine ~:2776, compile_engine_hip ~:3064,
compile_engine_intel ~:1792, compile_engine_metal_qfn ~:3137) appended -DMAYA_GGML_DIR /
-DSAGUARO_QFN_GGML_DIR / -DSAGUARO_GGML_DIR only `if llama`, so a pre-1.2.9 build dir's CMakeCache kept
the checkout the old installer always resolved; `set(MAYA_GGML_DIR "" CACHE PATH)` does not overwrite an
existing entry. The first post-upgrade rebuild built from the stale checkout while the stamp said
"vendored" (a lying stamp), and deleting third_party/llama.cpp - the tidy-up this change invites - made
the next refresh die inside add_subdirectory with a raw CMake error.

The change: every site now writes the define unconditionally, empty when there is no checkout
(`-DMAYA_GGML_DIR=`, `-DSAGUARO_QFN_GGML_DIR=`, `-DSAGUARO_GGML_DIR=`) - exactly what qfn's ExternalProject
already did (`-DSAGUARO_GGML_DIR=${SAGUARO_QFN_GGML_DIR}`, always passed, immune).

Proof (CPU-only, scratch/f2): configured a fresh dir WITH `-DMAYA_GGML_DIR=<checkout>` - the cache holds
it (the stale pre-upgrade state); re-configured the same dir with the empty define the fixed code now
passes - rc=0, `MAYA_GGML_DIR:PATH=` empty, the vendored `else()` branch taken; `--target ggml-base
ggml-cpu` built rc=0 off that cleared cache. The post-upgrade-delete-then-refresh scenario on a real
install stays on the manager's list (row 3's (+) item).

## F3 (low, process) - not a code fix; the merge checklist

The branch keeps `REPORT-v1-vendor-ggml.md` tracked past the shared REPORT-*.md exclude (the house
"drop them at the merge" way, and this report joins it via the same exclude, added with -f). So
test_repo_tidy fails at this HEAD by design: merge-time checklist - drop REPORT-v1-vendor-ggml.md,
REVIEW-RESULT.md and FIX-REPORT.md (and this scratch/) at the merge; the merge branch is then expected at
failures=1, the one C2 env case (below), as the review says. The p40_sweep signal flake did not re-fire
in this run either.

## Nits

- vendor_ggml.relist (FIXED, f07d47853): the first-paragraph split now has a guard that says what is
  wrong ("VERSION.txt's first paragraph ... put it back and run this again"), and the pin/date rewrite is
  computed right after commit_info - before the first file is copied - so a VERSION.txt that lost its
  paragraph can no longer IndexError the tool mid-run with the folder half re-vendored. Copy logic and
  --check untouched; tools.test_vendor_ggml still Ran 10, OK.
- strata_ggml_tq_overlay.cmake (FIXED, fba7e5e68): the three configure-time globs (ggml-cuda *.cuh/*.h,
  include/*.h, mmq-config-*.cuh) got CONFIGURE_DEPENDS - the overlay's header set now re-triggers the
  configure when the vendored tree's set changes, which is the ggml-cuda.h double-header trap the report
  found, fixed without waiting for a pin bump to trip it. Proven by a configure-only probe of engines/qfn
  (scratch/f3: nvcc sm_75, SAGUARO_ENABLE_CUDA=ON, rc=0, "trellis MMQ ... overlay on the pinned ggml-cuda"
  on the vendored copy, ggml.h/ggml-cuda.h/mmq.cuh present in the overlay, the Re-checking-globbed-
  directories rule present in rules.ninja). Nothing was compiled or run on a GPU.
- gen_tq_lut.py's BEGIN-marker path (NOT CHANGED, deliberately): the tool and the marker text it wrote
  into quant.metal must move together - fixing only the tool line would turn --check red, and regenerating
  quant.metal just to re-comment a file nothing here can compile contradicts the review's own disposition
  ("kept to avoid regenerating quant.metal - a one-line follow-up when quant.metal next changes"). Left as
  the review left it.
- FYI scratch/ secret (FIXED, not committable): the session's CLAUDE_CODE_MESSAGING_TOKEN appeared in the
  env dumps inside scratch/suite-tools.log (pre-existing), scratch/review-suite-tools.log (the reviewer's)
  and my own scratch/fix-suite-tools.log - all three redacted in place (<redacted-session-token>); the
  committed diff is clean of secrets, and the manager should still treat the session's token as seen.

## Runs (CPU only, one module at a time, logs in scratch/)

- tools.test_vendor_ggml - Ran 10, OK (also re-run as part of the suite)
- tools/vendor_ggml.py --check - 391 files, pin 3cf03257f2, rc=0
- tools/check_pre75.py - 167 CUDA sources, unchanged
- tools/check_hip_compat.py - rc=0
- tools/saguaro/rename_upstream.py --check - CHECK OK
- engines/qfn/metal/tools/gen_tq_lut.py --check - rc=0
- discover -s tools (the release check's one command) - Ran 1859, failures=2, skipped=92: exactly the two
  known ones - test_server_environment_for_metal (C2's case: this fenced session's ambient
  CUDA_VISIBLE_DEVICES='' in the child env) and test_no_task_files_tracked (F3 above). No new failure
  from these fixes; the p40 signal flake did not re-fire.
- discover -s serve -p "test_*.py" -t . - Ran 1400, OK (skipped=16) - green standalone this run, no flakes
- scratch/f2 stale-cache prove-F2 configure+build (above), scratch/f3 qfn configure probe (above)

## GPU tests - left to the manager (unchanged from the review/report list)

1. The release CUDA build matrix (all release archs, both engines) and the live docs/RELEASE-CHECKS.md
   card rows: MMQ on the swiglu-patched vendored mmq.cuh, the SAGUARO_MMQ_TAB fingerprint against the
   vendored copy at configure, the trellis tq overlay at run time, the kq DSOs, the drafter's q8_0 MMQ.
2. The HIP world: maya-hip + the qfn HIP branch (tq overlay HIP path, gfx906 keeping kq in strata_mmq).
3. Fresh-install walk (./saguaro.sh, clean box): no llama.cpp question at step 3, the gguf-py fetch answer
   or --llama-dir, the stamp reading "llama": "vendored", and the F2 scenario: after the upgrade rebuild,
   delete third_party/llama.cpp and trigger a refresh - it must rebuild from the vendored ggml (now
   needs no special cache state, since the fixed installer writes the empty define).
4. A Mac: F1's exact path (QFN on the vendored ggml, then simulate an engine-source update - the refresh
   must rebuild, not fail on the "vendored" stamp; and the shared-stamp flip: a maya-metal refresh on a
   "vendored" stamp must find the fetch-location checkout or fail early with the hint), the GLM metal
   engine via a checkout (still required, hard error without one), the qfn-metal build, setup_mac.py's
   one-time digest rebuild.
5. The Intel/SYCL configure with the now-conditional flags.
