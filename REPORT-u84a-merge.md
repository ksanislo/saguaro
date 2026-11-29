# U84a - upstream Project Maya v1.1.79..v1.1.84 intake

Branch `saguaro/q1-u84a-merge`. Merge commit `82193cf5a` (two parents): dev `ab28e4d4a` + upstream tag
**v1.1.84** (`de96dcbf6`). All 90 conflicted paths resolved; the test results are below.
(Fix round after REVIEW-RESULT.md: the `Held` restore in `src/hy4/hy4_main.cpp`, the CUDA build fixes in
`src/ds4/ds4_iq.cu` / `ds4_iq_cpu.cpp` / `src/hy4/hy4_vision.cu`, the `ds4_os.hpp` #1076 port and the CI/
tools-test deferrals are in the commits after the merge; see FIX-REPORT.md.)

## What came in (upstream side)

- **Matrix-vector kernels (#1292 - #1315)**: the `mv_rows_kernel` family - 2 rows a warp with 2-4
  columns, the held-row variants (Q6_K 5-6 columns, Q8_0 8 columns), the aligned-word Q6_K reads,
  the double-buffered `set_tc_kernel` k-steps, and `mv_heads_rows_kernel` now default on Volta and
  gfx1100.  Engine sources/tests under `src/ds4/`, `src/kernels/`, `tests/` resolved to the
  upstream side.
- **Hy4-Flash**: pipelined prompt prefill (`HY4_PSTREAM`, `HY4_STREAM_PIPE`, `hy4_pstream.hpp`),
  restore points (`--snap-every`, `hy4_snap.hpp`), the KV conversation cache across switches and
  restarts, and the FP16 picture path on gfx906/gfx10.
- **DeepSeek**: split-prompt fixes, `--tp` pairing of near-equal GPUs (#1276), `ds4_lane_parity`,
  the engram reader and the DSpark/lookup draft-metric split - `maya-ds4` now prints a `DP ...` line
  before every DONE (`src/ds4/ds4_main.cpp:2110,2444`, #590).  Our reader ignores unknown lines on
  the single path and drops them in multi (`serve/server.py:1768` `_TAGGED`), so nothing breaks, but
  the split is silently discarded until its parser is ported with #1271 (U84b).
- **Ling-3.2-air**: the `maya-ling` engine as files - `src/ling/*`, `tests/ling_unit_test.cpp`,
  `tools/ling/*` (the model's own chat template and the pinned download table), `tools/ling_fit.py`,
  `tools/test_ling_fit.py`, `data/expert-profile-ling32.bin`, `ref/ling.py` and `docs/LING.md`.  The
  serve-side pictures file (`serve/ling_vision.py`, `serve/test_ling_vision.py`) and its shared-
  conversation golden (`serve/ling_shared_golden_v1180.json`) did **not** come in -
  `serve/` kept our layout whole - and `tools/test_setup_ling.py` / `tools/test_win_cpu_guard.py` are
  deferred to U84b with the setup wiring they test (they plain-`import maya`, which Saguaro has no
  `maya.py` for, and check `saguaro.LING` / `cpu_guard_note`, which U84b brings).  The Saguaro
  setup/Models-page wiring is U84b too.  `src/ling/ling_sys.hpp` needs upstream's #1076
  `direct_forget`, which M1 had dropped from our `src/ds4/ds4_os.hpp`; that block is taken back here
  (with the Saguaro log prefixes), so `ling_unit_test` compiles and passes again.
- Upstream's removal of the quant-making tools (`tools/maya_quant/*` etc.): the unmodified
  deletions were taken; the files Saguaro had adapted (renames, `kl_eval.py`, `zs_engine.py`) were
  kept.

## Kept ours deliberately

- **AVX-without-AVX2 CPU rows** (#1204): Saguaro's own selectable implementation stays -
  `src/kernels/cpu/iq_avx1.cpp` and `include/maya/kernels/cpu/iq_avx1_kern.inc` (upstream's
  `iq_rows_avx1` in `src/ds4/ds4_iq_cpu.cpp` was not taken; a slipped-in call hunk that broke the
  build was removed in the fix round); `tests/ds4_iq_avx1_rows_test.cpp` (added on both sides)
  resolved to ours.  **What an AVX1 Xeon (AVX + OS-saved YMM, no AVX2/FMA) runs by default:** the
  `own()` gate takes `isa().avx1` and answers with our AVX1 rows (`avx1::rows`, `ds4_iq_cpu.cpp`)
  for every type `avx1::supported` covers - IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_S and Q2_K -
  each once checked against ggml-cpu's dot (`own_check`, so the bits are ggml's and no answer
  changes); anything else, and everything with `DS4_IQ_OWN=0`, goes through ggml-cpu's dot.
  The `DS4_IQ_OWN` setting picks ours (unset: measured, `=0`: never, `=1`: ours without measuring).
- **Inkling** (for U84c): `src/ik2/*`, `tools/ik2*`, `tests/ik2_*`, `serve/test_inkling2_*`,
  `docs/INKLING2*.md` - all at our version.
- **Saguaro serve/web/setup layout** (for U84b): `serve/server.py`, `serve/models.py`,
  `serve/model_pull.py`, `serve/frontend.py`, `serve/telemetry.py`, `serve/web/*`, `saguaro.py`,
  `setup.py` stay ours.  The upstream serve-side changes to port: per-request prompt progress
  (`own_progress`, #1271 - ours answers it differently, per request through `_tls.own_pp`,
  `serve/server.py:2237`), the engine's new `DP` draft-metric line (see DeepSeek above - the parser
  goes in beside #1271), the Ling Models-page entry, and the hy4 setup flags for
  `HY4_PSTREAM`/`--snap-every`.  Two upstream server changes are taken as **already done or
  deliberately out**, not ported: the loop guard window >12 tool calls (#1220) is already ours
  (`serve/loop_guard.py:299` `TOOL_WINDOW = 12`), and the blank-`messages` 400 (#1290,
  `37a1fe7c4`) contradicts our preload/unload semantics (`serve/server.py:8042-8054` answer a
  `messages`-less POST against the loaded model) - the manager should confirm #1290 is genuinely to
  stay out before we call the trio closed.
- Saguaro naming layer, `VERSION`, `CHANGELOG`, `README.md` and the bench results: ours, with
  upstream's new entries folded in where additive.  One resolution artifact was fixed during the
  build check: a `if((MAYA_ENABLE_CUDA AND (_mm3_archs OR NOT _mm3_filter)) ...)` engine gate in
  `CMakeLists.txt` that the splice had dropped.

## Upstream Inkling changes set aside (commit, files, one line each, for U84c)

- `ebec67fd6` `src/ik2/ik2_kernels.cu,.cuh ik2_main.cu ik2_rdna.inc`: `IK2_BATCH_PREFILL`, a prompt
  chunk's routed experts batched (#1144)
- `f9a3bfc7f` `src/ik2/ik2_draft.cu,.hpp ik2_main.cu`: session cache in host RAM - interleaved
  conversations taken up without re-reading (#1130)
- `f8bc085f6` `b1aabb885` `86b6017f6` `src/ik2/ik2_kernels.cu,.cuh ik2_main.cu`: two-GPU
  host-memory ring handoff for layer visits / verify windows (#1257, #1265)
- `863e9b567` `src/ik2/ik2_main.cu ik2_tier.hpp` `tests/ik2_kernels_test.cu`: lane-parity VRAM tier
  holds whole layers, looped layers first (`IK2_TIER_ORDER`)
- `c5f5a3548` `44efe099f` `src/ik2/ik2_kernels.cu,.cuh ik2_main.cu ik2_rdna.inc`
  `tests/ik2_kernels_test.cu`: FP8 token attention on RDNA 3/4 without emulated m16n8k16 (#1282,
  #1283)
- `0932b91ca` `src/ik2/ik2_main.cu`: `IK2_PAR_DECODE_PCT` decode interleaving during `--parallel`
  reads (#1192)
- `177bf0eb4` `src/ik2/ik2_kernels.cu ik2_main.cu` `tools/ik2_check.py`
  `tests/ik2_kernels_test.cu`: RTX 20 - Turing flash-attention prompts (up to 7x), GPU-1 expert
  fill, NVLink peer copies (#1233)
- `32d982291` `src/ik2/ik2_kernels.cu ik2_main.cu ik2_rdna.inc` `CMakeLists.txt` `tools/`:
  `maya-ik2` on AMD under Windows (Radeon AI PRO R9700) (#1135)
- `9cbac8038` `bf5ebb2ab` `tools/ik2/checkpoint_gguf*.py derisked_gguf*.py`: the checkpoint
  converter made generic (`--name`, `--vocab-from`), plus a derisked-finetune input (#1115)
- `355425da7` `19e374012` `f952a1836` `src/ik2/ik2_main.cu`, `0d24195d0` `13cc07914` `2b3e26f2d`
  `9b86f1f95` `tests/ik2_kernels_test.cu` `tools/ik2/download.json` `tools/test_setup_ablate.py`
  `docs/`: Inkling-2-Mini refusal ablation (`--ablate`, direction file, setup/Models-page/docs)
- `7941a8879` `src/ik2/ik2_main.cu` `serve/server.py` `serve/test_inkling2_think_budget.py`:
  Inkling 2 thinking budget in the decode (`GEN think_*` keys) - kept ours, reconcile in U84c
- `4421340ec` `57afec8b4` `maya.py` (`tools/test_setup_keeps_config.py`): the `--setup`
  thinking-budget field, and a setup again keeping the thinking budget and manual Flash tuning
- `b3a5ebce4` `maya.py` `serve/model_pull.py` `serve/test_model_api.py` `tools/ik2/download.json`:
  maya-L NVFP4 GGUF setup entry (`inkling-2-mini-maya-l`)
- `35265fc6c` `41a7e4212` `serve/frontend.py serve/server.py` `serve/test_inkling2_frontend.py`:
  serve - Inkling tool-call streaming; the "minimal" effort reaching its template as 0.1
- `86bee4be0` `src/ik2/ik2_main.cu`, `258b0ccb1` `tests/ik2_kernels_test.cu`: `--parallel` no
  longer stops where a CUDA graph doesn't fit (#1196); `project_res` kernel test

Set aside with the U84b/U84c wiring they test (not Inkling, same list for completeness):
`tools/test_setup_ling.py` (`0962546bb`, re-taken in U84b) and `tools/test_win_cpu_guard.py`
(`f8639370a`); upstream's two CI steps compiling `tests/glm_dsa/*` are dropped here for good - the
glm-dsa tree is M1's path-drop and its tests came in with it.
The ling hunks that rode in whole files otherwise taken from upstream go to U84b the same way (they
reference the `maya_quants` QUANTS/SHOWN ling family, `serve.models`' Models-page entry and
`saguaro.LING_EXE`, none of which is here): the three `ling-3.2-air-maya-*` IDS and their loops in
`tools/test_maya_quants.py` (file restored to dev), the `maya-ling` refresh block in
`tools/test_maya_refresh_targets.py` (file restored to dev), and the `serve.models` parity test in
`tools/test_ling_fit.py` (that test and its import removed; the planner tests stay - `ling_fit.py`
is here).  `482ea7d2b` (#992) goes the same way: it changed `maya.py` + `setup.py` +
`tools/test_setup_vswhere.py` together, and its `BAD_MSVC_CUDA` / `msvc_toolsets` / `vcvars_args`
helpers (CUDA 13.3 vs MSVC 14.52) live only in upstream's `setup.py` - ours is kept at dev and
defines none of them, so the merged `ToolsetChoice` class ERRORs all four tests under CI's
`unittest discover -s tools`.  The append is dropped (file restored to dev, the parent's
`VswhereDiscovery` unchanged); U84b takes the helpers and the `find_vcvars` call site as one
decision, or not - same kept-ours-file question as the `4421340ec` / `57afec8b4` deferrals above.

## Half-ported upstream files no build names (a trap if U84b/U84c wire them)

- `src/kernels/cuda/glmd_batch.cu` / `glmd_dec.cu` (+ the three taken `include/maya/kernels/glmd_*.hpp`):
  they include `glmd_arch.cuh`, `glmd_had.cuh`, `glmd_rope.cuh`, `glmd_f16_guard.hpp`,
  `glmd_route.hpp` and `maya/core/glm_env.hpp`, none of which is in HEAD (upstream ships 17
  `glmd_*` files; Saguaro's glm-dsa drop took only these).  Nothing compiles them; if U84c ever
  serves GLM-DSA again the siblings must come with them.  Their knobs (`MAYA_GLMD_MLA_DEC`,
  `MAYA_GLMD_PF_RDNA`) came in under upstream's names; the intake rename has moved them to
  `SAGUARO_GLMD_*` (getenv reads and comments alike) - nothing is documented or wired yet.
- `src/ds4/ds4_lane_parity.cpp`: includes `ds4_par_exp.h`, which this tree now has (`src/ds4/ds4_par_exp.h`,
  taken from upstream in the fix round); no target names the file today (DS4_LANE_PARITY is unwired).
  Its `MAYA_DS4_LANE_PARITY_SCALAR` read and its `ds4:` log prefix arrived in upstream's form; the
  rename has made them `SAGUARO_DS4_LANE_PARITY_SCALAR` and `saguaro ds4:` as everywhere here.
- `src/hy4/ds4/ds4_par_exp.h` is the hy4 fork's byte-identical copy of the same header.

## Changes that can alter answers (KL check on the card - the manager runs it)

- `mv_heads_rows_kernel`: upstream's default turned it on for Volta **and** gfx1100.  Our tree ships
  it only in the hy4 fork's copy (`src/hy4/ds4/ds4_iq.cu`), still with Saguaro's gfx1100-only
  default (`SAGUARO_IQ_MV_RW`); upstream's Volta default came in nowhere.  Decide with the open
  question below (keep our default? re-assert in the U84b tuning layer?).
- `gate_up_kernel`'s PAIR form for IQ2_XXS / IQ3_XXS token windows is **default-on**
  (`src/ds4/ds4_iq.cu:1722-1724`); `SAGUARO_IQ_GU_PAIR=0` keeps the one-row-a-warp form (#1314).
- `SAGUARO_PREFILL_FAST_DEQUANT` flipped from default-on (this repo had it on) to **opt-in**
  (`src/prefill/moe_mmq.cu:300-303`, upstream #1225: a V100 run gave other tokens with the fast
  IQ2 dequant).  GLM prompts dequantize IQ2 through ggml's path again unless the variable is set.
  This is a **default change vs dev**: an upgraded box runs IQ2 prompt dequant differently with
  nobody touching a switch - a KL card diffing this intake against dev reads a dequant-path
  change here, not a regression.
- `--prefill auto`'s retry against the measured pool (#1254): `prefill_pool_fit`
  (`include/maya/core/prefill_chunks.hpp:52`, called at `src/core/glm_prefill.cu:1263`) trims the
  prestage ring first and only then lets auto take a smaller chunk when the pool is short - which
  chunk/prestage actually runs can differ from dev.  Batched prefill is meant to be chunk-stable;
  this card is where that gets checked (host-tested by the prefill_pieces test, CTest only).
- `split_gu` now allows the two-pass gate/up for **swiglu** layers, not only `kActOai` ones
  (`src/ds4/ds4_iq.cu:1859`; before: `a.act == kActOai && a.tu != 0 && a.tu != a.tg`).
- The engine's always-on `DP` line before every DONE (#590): protocol, not arithmetic - our parser
  ignores it - but a strict reader or a log-diff card gate will see it.

Checked and good to stay (opt-in, off by default): `HY4_PSTREAM` (`src/hy4/hy4_model.cu:1857`),
`HY4_STREAM_PIPE` (`:7558`), `HY4_PP` (`:9292`), slot keep (`HY4_SLOT_DIR` unset = off,
`src/hy4/hy4_main.cpp:959`), the FP16 vision path on the CUDA side unchanged
(`src/hy4/hy4_vision.cu:338`, HIP-only default), and the `--tp` pairing tolerance
(`src/ds4/ds4_tp_kind.hpp:18`, host-tested by `tests/ds4_tp_kind_test.cpp`, CMakeLists.txt:227).

## Tests

- `python -m py_compile` over all tracked Python sources: clean.
- Full CUDA build (the review round's rerun): `cmake -S . -B scratch/u84a-sm75-cuda
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_QFN=OFF` (nvcc 13.1) - all four
  engine targets compiled and linked for sm_75 (rc=0, zero errors): `saguaro-glm`, `saguaro-ds4`,
  `saguaro-hy4` and `saguaro-mm3`.  This gate is what found the three broken files the merge
  resolution had left (`hy4_main.cpp`'s lost `Held`, `ds4_iq.cu`'s half-ported pexp/
  `DS4_IQ_SWITCH_EXP`/`expert_supported`, `ds4_iq_cpu.cpp`'s stray `iq_rows_avx1` call,
  `hy4_vision.cu`'s `xr` against upstream's FP16 buffers) - fixed in the commits after the merge.
  The earlier claim of a passing `scratch/sm75` build was false: that directory had
  `MAYA_ENABLE_CUDA=OFF` and never built an engine.
- The Ling CPU unit test the merged CI step compiles (`tests/ling_unit_test.cpp`) builds with
  `-Wall -Wextra -Werror` and passes all 12 checks after the `ds4_os.hpp` #1076 port.
- The new host tests (`ds4_tp_kind`, `hy4_pstream`, `hy4_snap`, the prefill pieces and the AVX1
  rows) are wired into CTest (`CMakeLists.txt:228,272,276,623,731`), but `tests.yml` has no ctest
  step (same as before the merge; its HIP parity ctest runs on an AMD card elsewhere): these run
  on the maintainers' boxes - they are not CI gates and must not be counted as such here.
- The HIP syntax check (gfx1201/gfx1100) could not run here: no ROCm in this sandbox - CI gate.
- `serve.test_server`: OK (183 tests).  `serve.test_priority`: OK (80 under `-m unittest`; the
  module's own `__main__` runs 75 of them).  `serve.test_tools`: one `JsonMode`
  ds41-encoding error (`test_schema_reaches_the_model` on `tools/ds4/chat_template.jinja`) that is
   pre-existing - reproduced identically on the pre-merge parent.  `tools/run_qfn_serve_tests.py`:
   OK (13; the QFN engine is untouched by this intake).
- `python -m unittest discover -s tools` is the step CI runs (`.github/workflows/tests.yml`), and
  it **runs** the tests - loading them clean proved nothing: the round-2 review ran the step and
  found failures in it, the merged ling hunks (set aside with the deferred pair above) and
  upstream's `GLM_LOG` / `LayoutFingerprint` / `SetupWording` block in `tools/test_bench.py`,
  which test `maya_bench.layout_facts` / `layout_diff` / `keep_log` and `saguaro.VISION_BUILD_TIME`
  - helpers and wording upstream added to files this merge kept at ours.  Round 3 caught one more
  of the same class: `482ea7d2b`'s `ToolsetChoice` in `tools/test_setup_vswhere.py`, testing
  `setup.msvc_toolsets` / `setup.vcvars_args` our kept-ours `setup.py` lacks.  All of it is set
  aside to U84b now (the four restored files back to dev); what the step covers beyond the four modules
  above is verified by CI running it, not by a load in this sandbox.

## Open questions

- `mv_heads_rows_kernel`: upstream defaults it on for Volta and gfx1100; the only copy our engines
  build (the hy4 fork's `src/hy4/ds4/ds4_iq.cu`) kept Saguaro's gfx1100-only default, so nothing
  changed on Volta here.  Decide anyway whether the U84b tuning layer should follow upstream's
  Volta default or re-assert ours.
- The upstream `serve/test_read_rate_true.py` expectations differ from the Saguaro progress model
  until #1271 lands (U84b).
- Whether Maya-L's `--tp 2` pairing (#1276) needs the Inkling-side memory report reconciled with
  our elastic-ctx tier code (U84c).
