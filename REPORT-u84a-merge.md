# U84a - upstream Project Maya v1.1.79..v1.1.84 intake

Branch `saguaro/q1-u84a-merge`. Merge commit (two parents): dev `218e7c869` + upstream tag
**v1.1.84** (`de96dcbf6`). All 90 conflicted paths resolved; the test results are below.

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
  the engram reader and the DSpark/lookup draft-metric split.
- **Ling-3.2-air**: the `maya-ling` engine as files - `src/ling/*`, `tools/ling_fit.py`,
  `tools/test_saguaro_ling.py`, `serve/ling_vision.py`, the shared-conversation golden and
  `docs/LING.md`.  The Saguaro setup/Models-page wiring is U84b.
- Upstream's removal of the quant-making tools (`tools/maya_quant/*` etc.): the unmodified
  deletions were taken; the files Saguaro had adapted (renames, `kl_eval.py`, `zs_engine.py`) were
  kept.

## Kept ours deliberately

- **AVX-without-AVX2 CPU rows** (`src/ds4/ds4_iq_avx1.*`, `DS4_IQ_OWN`): Saguaro's selectable
  implementation; `tests/ds4_iq_avx1_rows_test.cpp` (added on both sides) resolved to ours.
- **Inkling** (for U84c): `src/ik2/*`, `tools/ik2*`, `tests/ik2_*`, `serve/test_inkling2_*`,
  `docs/INKLING2*.md` - all at our version.
- **Saguaro serve/web/setup layout** (for U84b): `serve/server.py`, `serve/models.py`,
  `serve/model_pull.py`, `serve/frontend.py`, `serve/telemetry.py`, `serve/web/*`, `saguaro.py`,
  `setup.py` stay ours.  The upstream serve-side changes to port: the loop guard's
  `TOOL_WINDOW=12` collapse (#1220), the no-messages 400 on every API (#1290), per-request prompt
  progress (`own_progress`, #1271), the Ling Models-page entry, and the hy4 setup flags for
  `HY4_PSTREAM`/`--snap-every`.
- Saguaro naming layer, `VERSION`, `CHANGELOG`, `README.md` and the bench results: ours, with
  upstream's new entries folded in where additive.  One resolution artifact was fixed during the
  build check: a `if((MAYA_ENABLE_CUDA AND (_mm3_archs OR NOT _mm3_filter)) ...)` engine gate in
  `CMakeLists.txt` that the splice had dropped.

## Upstream Inkling changes set aside (one line each, for U84c)

- `IK2_BATCH_PREFILL`: a prompt chunk's routed experts batched (#1144)
- session cache in host RAM: interleaved conversations taken up without re-reading (#1130)
- two-GPU host-memory ring handoff for layer visits / verify windows (#1257, #1265)
- lane-parity VRAM tier holds whole layers, looped layers first (`IK2_TIER_ORDER`)
- FP8 token attention on RDNA 3/4 without emulated m16n8k16 (#1282, #1283)
- `IK2_PAR_DECODE_PCT` decode interleaving during `--parallel` reads (#1192)
- RTX 20: Turing flash-attention prompts (up to 7x), GPU-1 expert fill, NVLink peer copies (#1233)
- `maya-ik2` on AMD under Windows (Radeon AI PRO R9700) (#1135)
- `tools/ik2` checkpoint converter made generic (`--name`, `--vocab-from`) (#1115)
- Inkling-2-Mini refusal ablation (`--ablate`, direction file, setup/Models-page/docs)
- Inkling 2 thinking budget in the decode (`GEN think_*` keys) - kept ours, reconcile in U84c
- `maya.py --setup` thinking-budget field + setup keeps manual Flash tuning on re-run
- maya-L NVFP4 GGUF setup entry (`inkling-2-mini-maya-l`)
- serve: Inkling tool-call streaming; the "minimal" effort reaching its template as 0.1
- `--parallel` no longer stops where a CUDA graph doesn't fit (#1196); `project_res` kernel test

## Tests

- `python -m py_compile` over all merged Python sources: clean.
- Full CUDA build: `cmake -S . -B scratch/sm75 -DCMAKE_CUDA_ARCHITECTURES=75` (nvcc 12.8,
  `SAGUARO_QFN=OFF`) - build succeeded end to end (rc=0): `maya`, `maya-ds4`, `maya-hy4`,
  `maya-mm3` and the CUDA test binaries all compiled and linked for sm_75.
- The HIP syntax check (gfx1201/gfx1100) could not run here: no ROCm in this sandbox - CI gate.
- `serve.test_server`: OK (191 tests).  `serve.test_priority`: OK.  `serve.test_tools`: one
  `JsonMode` ds41-encoding error that is pre-existing - reproduced identically on the pre-merge
  parent.  `tools/run_qfn_serve_tests.py`: OK (the QFN engine is untouched by this intake).

## Open questions

- `mv_heads_rows_kernel` now defaults on for Volta/gfx1100 upstream; Saguaro's tuner should
  re-assert its own default in the U84b tuning layer (decide: keep upstream's default?).
- The upstream `serve/test_read_rate_true.py` expectations differ from the Saguaro progress model
  until #1271 lands (U84b).
- Whether Maya-L's `--tp 2` pairing (#1276) needs the Inkling-side memory report reconciled with
  our elastic-ctx tier code (U84c).
