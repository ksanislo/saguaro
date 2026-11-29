# Code review - U84a upstream intake v1.1.79..v1.1.84 (diff ab28e4d4a..0ee952a73, round 2)

**FIX-FIRST**

Round 1's fixes (F1-F12) all check out against the live tree, and the merge itself is sound: shape, kept-ours,
the build gate is real this time, the OFF paths hold, the locks and the stdout protocol are clean, no secrets.
What keeps this off MERGE: the tools-test deferral (F3) is **incomplete** - three merged/modified tools tests
plus one upstream test class reference the ling naming layer and bench functions that do not exist in this tree,
all of them **run and fail** in CI's `unittest discover -s tools` step (the fix round verified that step "by
loading, not running", FIX-REPORT.md:60-61), and the new CHANGELOG / SETUP lines advertise user behaviour this
tree does not ship. Fix 1-2 (deferral or bring-forward, one decision), correct 3-5, then re-review.

## Blockers

1. **Merged tools tests reference U84b's ling wiring and fail at run time** (CI red on arrival, the exact class
   round 1 blocked on). The step is `.github/workflows/tests.yml:64-65` (`-m unittest discover -s tools`), and
   `tools/maya_quants.py`, `serve/models.py`, `saguaro.py` are zero-diff vs dev with no ling family anywhere
   (`maya_quants.py:24` SHOWN, `:117` QUANTS, `:244` resolve, `:277` family_of; `saguaro.py` has no `LING_EXE`):
   - `tools/test_maya_quants.py:48-51` adds IDS `ling-3.2-air-maya-{s,m,l}`; the loops at `:167`, `:178`, `:190`
     then call `Q.resolve(...)` (returns `None`), `Q.setup_id("ling",...)` and `Q.shown("ling",...)` (KeyError) -
     `Aliases.test_setup_ids`, `test_full_names_model_first`, `test_shown_never_a_bare_tier` FAIL.
   - `tools/test_maya_refresh_targets.py:59` `patch.object(maya, "LING_EXE", ...)` - attribute does not exist:
     AttributeError, test ERRORs.
   - `tools/test_ling_fit.py:96-112` (`from serve import models` at `:15`) expects `serve/models.py` to special-case
     the `ling` family (`shown_settings` kv/parallel, the "one request at a time" refusal from `apply`);
     `family_of` gives that cfg "glm" (`maya_quants.py:277`), so the assertions FAIL.
   The two `import maya` tests were deferred (F3) but these hunks ride in whole files that were otherwise taken
   from upstream. Same treatment: set the ling hunks aside until U84b brings `maya_quants` QUANTS/SHOWN,
   `serve.models`' Models-page entry and `saguaro.LING_EXE`, and record it in the report next to the deferred pair.

2. **Half-ported test class: `LayoutFingerprint` tests functions that were not taken.**
   `tools/test_bench.py:693-780` (merged in full) calls `MB.layout_facts` / `MB.layout_diff` - neither exists in
   `tools/maya_bench.py` (zero-diff here; both are in upstream, `de96dcbf6:tools/maya_bench.py` - 2 defs). Three
   more AttributeError failures in the same tools step. Take the two pure log-parsing helpers from upstream into
   our `maya_bench.py`, or drop the class with the ling hunks. As merged, "CI green on arrival"
   (0476c01cf's message, FIX-REPORT.md:44) is not true of this step, and REPORT-u84a-merge.md:162-165
   ("loads clean again") should say the step runs and where it stands.

## Should fix before merge (docs that say this tree does something it does not)

3. **CHANGELOG v1.1.79-84 section** (`CHANGELOG.md:128-147`, added by the merge, not corrected since):
   - `:130-131` "the heads-rows kernel on by default on **Volta** and AMD gfx1100 (`SAGUARO_IQ_MV_RW`)" - the only
     `mv_heads_rows_kernel` our engines compile is the hy4 fork's, which still defaults gfx1100-only
     (`src/hy4/ds4/ds4_iq.cu:2238-2246`); no Volta default ships here, as the report itself states
     (REPORT-u84a-merge.md:125-127). Drop the Volta half or reword to match.
   - `:140-142` "**Server**: the loop guard trips past 12 tool calls (#1220), a POST without `messages` is a 400
     on every API (#1290) and each conversation gets its own prompt-progress line (#1271)" - `serve/` is zero-diff
     in this merge: #1220 already was ours (`serve/loop_guard.py:299`), #1290 is deliberately NOT taken (preload
     semantics, REPORT:61-64, manager still to confirm), #1271 is U84b. The entry promises behaviour users will
     not get; rewrite to "already ours / stays out / U84b".
4. **`docs/SETUP.md:143`** tells users `--env MAYA_GLM_CPU_LANE=...`; the knob here is `SAGUARO_GLM_CPU_LANE`
   (`docs/SETTINGS.md:70`; dev's src had 549 `SAGUARO_*` env reads and **zero** `MAYA_*`).
5. **Saguaro knobs referenced by their upstream names in the built sources** (resolution seams; `MAYA_USE_HIP`,
   `MAYA_IQV_SPLIT`, `MAYA_LING_SWIGLU` are build-time names and fine; the new `MAYA_GLMD_*` /
   `MAYA_DS4_LANE_PARITY_SCALAR` reads live only in the no-build files REPORT:111-120 already lists - mention them
   there too):
   - `src/core/glm_fast_path.cu:3951` reads `getenv("MAYA_GLM_CPU_LANE_CHECK")` - a new runtime knob under the
     wrong prefix; nothing in this repo reads or documents a `MAYA_*` name.
   - `src/core/glm_fast_path.cu:693` the NUMA note names `MAYA_GLM_ROW_HALVES=1`; the switch is
     `SAGUARO_GLM_ROW_HALVES` (`:611`) - the advice cites a variable no user can set. Same stale name in
     `include/maya/core/glm_numa_diag.hpp:4`.
   - `include/maya/kernels/cpu/native_expert.hpp` (merged comment) says `MAYA_GLM_CPU_MT=0`; the code reads
     `SAGUARO_GLM_CPU_MT` (`src/kernels/cpu/native_expert.cpp:108,161`; `docs/SETTINGS.md:177`).
   - `src/hy4/hy4_model.cu:10923` and `src/hy4/hy4_model.hpp:160` say "hy4_main.cpp's `MAYA_HY4_SLOT_*`";
     `hy4_main.cpp:795-797,959` reads `HY4_SLOT_DIR/MIN/GB/DAYS`.
   - nit: `src/core/glm_model.cu`'s new `dump_logits` comment cites `harness/glm/oracle.sh` - no `harness/` in
     this repo (upstream's tree).

## Nits (not blocking)

- `scratch/card-test-lost-read.sh` was restored content-identical (blob `2521253d1` = parent) but mode flipped
  100644 to 100755 - the one M in `git diff ab28e4d4..HEAD` for it. Record the mode change or match the parent.
- The KL card list (REPORT:122-142) could add #1254's auto-prefill retry (`include/maya/core/prefill_chunks.hpp`
  `prefill_pool_fit`, `src/core/glm_prefill.cu`/`glm_fast_path.cu`): it changes which chunk/prestage runs when the
  pool is short. Batched prefill is meant to be chunk-stable, but the card is where that gets checked, and the
  flip already on the card (`SAGUARO_PREFILL_FAST_DEQUANT` opt-in, `src/prefill/moe_mmq.cu:300-304`) is a
  **default change vs dev** - worth stating in one more sentence so nobody reads it as unchanged.
- The new host tests are wired into CTest (`CMakeLists.txt:227,271,275,623,728`) but CI has no ctest step (as
  before the merge) - they run on the maintainers' boxes; fine, just don't count them as CI gates.

## Verified (no action)

- **Round 1's fixes hold:** `Held` restored at `src/hy4/hy4_main.cpp:738-742`, byte-position as upstream
  (`de96dcbf6:739`); the `ds4_os.hpp` #1076 block (`:87-135`) is upstream's text with only the `saguaro ds4:`
  prefixes changed - `DirectRefused.mu` is a leaf lock (no acquire while held), EFAULT is per-call via the
  `said_dst` exchange, `close_fd` forgets the fd (`:269`); the AVX1 hunk is fully out of `ds4_iq_cpu.cpp`
  (no `iq_rows_avx1`/`g_c16`/`g_sg8`/second `IQ_AVX1` left anywhere, tree-wide); `hy4_vision.cu:745`'s `xr`
  widened to `const void*` is type-correct for both buffer kinds.
- **The sm_75 gate is real this time:** `scratch/u84a-sm75-cuda` (CUDA ON, arch 75, SAGUARO_QFN OFF) links
  `saguaro-glm/ds4/hy4/mm3` 08:50-09:16, after the fix commit `061a25e43` (08:31); `GATE-RC=0`, zero `error:` in
  `scratch/u84a_build.log`; every later commit is .md-only, so the gate covers HEAD's sources. CI's CPU steps
  re-checked compile-clean here with CI's exact flags: `glm_memory_test`, `ds4_cpu_prepare_rows_test` (+ the
  `DS4_CPU_PREPARE_STUB_TEST` build of `ds4_iq_cpu.cpp`), `ling_unit_test`, plus `ds4_tp_kind_test`,
  `hy4_pstream_test`, `hy4_snap_test`. HIP remains CI-only (no ROCm here) - stated honestly.
- **Kept ours:** zero diff vs dev for `serve/` (all, so `serve/qfn_engine.py` untouched and the generator rule is
  moot - `engines/` too, `run_qfn_serve_tests.py` OK), `setup.py`, `saguaro.py`, `VERSION`, `src/ik2`, `tools/ik2`,
  `tests/ik2_*`, `docs/INKLING2*`, the AVX1 rows (`iq_avx1.cpp`, `iq_avx1_kern.inc`, ours in
  `ds4_iq_avx1_rows_test.cpp`). Inkling set-aside now carries commit+files (REPORT:70-104).
- **OFF paths byte-identical where they must be:** `HY4_PSTREAM` env-gated (`hy4_model.cu:1857`), `HY4_PP` unset
  keeps `pp_live` false so `pp_lane_mu` is never acquired (`:7533,:7867`), slot keep gated by `HY4_SLOT_DIR`
  (`hy4_main.cpp:959`), FP16 vision auto-scoped to gfx906/gfx10 HIP (`hy4_vision.cu:448-458`) with Saguaro's
  `HY4_VISION_F16` CUDA opt-in separate (`:440-446`), `Args::pexp` defaults 0 (`ds4_iq.cuh:74`) with no
  `ds4_gguf.cu` wiring, `ds4_lane_parity.cpp`/`glmd_*` built by no target. The answer-affecting defaults taken
  (PAIR `ds4_iq.cu:1722-1724`, `split_gu` `:1859`, FAST_DEQUANT flip, `DP` line) are all on the KL list.
- **Locks/threads/stdout:** `pp_forward`/`pp_worker` handshakes never hold `pp.mu` across a call that takes it,
  notify outside the lock, `pp_stop` joins after releasing (`hy4_model.cu:9443-9740`); lane reductions
  (`hy4_lane.cpp`, `parallel_for` at `nq >= 4`) write disjoint token rows in entry order - same bits. The `DP`
  line is one `printf` on the request thread immediately before `DONE` (`ds4_main.cpp:2110-2118`; multi path
  `:2444-2448`), all PP/pstream chatter is stderr; our unchanged reader tolerates it (`serve/server.py:1768`).
- **Tests exercise the change:** ds4_tp_kind (#1276), hy4_pstream/hy4_snap, prefill_pieces (#1254) and the AVX1
  rows test are all wired into CTest; `ling_unit_test` runs in CI; the AVX1 Xeon answer in REPORT:44-50 matches
  the code (`ds4_iq_cpu.cpp:788` `own_rows` routes AVX1 to `avx1::rows` before `iq_rows_n`, `:950` gates on
  `avx1::supported` + `own_check`'s bit-identity).
- **Hygiene:** `Co-authored-by` occurs only in upstream's own `ebec67fd6`; none of our seven commits carries
  Co-Authored-By / Claude-Session / Assisted-by. No secrets, no outside-repo paths in the tracked diff (the
  `/mnt/...`, `/tmp/...` hits are docstrings/test fixtures; `tools/ling/download.json` sha256 pins are the usual
  kind). Deleted `requant_gguf.py`/`recipe_maya_s_test.json` have no remaining references; no plain
  `import maya` left in `tools/`. `py_compile` over all tracked .py: clean.
- **The plan's four modules, re-run one at a time on this HEAD:** `serve.test_server` OK 183;
  `serve.test_priority` OK 80; `serve.test_tools` FAILED errors=1 - `JsonMode.test_schema_reaches_the_model` on
  `tools/ds4/chat_template.jinja`, the same pre-existing failure (fixture and test are zero-diff vs dev, so the
  parent fails identically); `tools/run_qfn_serve_tests.py` OK 13. Exactly the report's numbers.
