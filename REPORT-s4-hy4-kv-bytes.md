# REPORT - S4: saguaro-hy4's INFO line gains kv_bytes_token (parity audit a1: Hy4 lacks it)

## What changed

serve sizes every conversation's cache from the engine's INFO `kv_bytes_token=` (the "Right now"
rows' `cache_vram_bytes` / `cache_ram_bytes`, `/metrics`' conversation table, the Context panel's
memory capacity, `/api/context`'s cost line - serve/server.py:3966, 5083-5100, 5193-5200, 5243-5251).
DS4 (src/ds4/ds4_model.cu:24294) and MiniMax (src/mm3/mm3_main.cpp:344) print it; saguaro-hy4's
INFO line did not, so Hy4 conversations showed no cache size.

- `src/hy4/hy4_elastic.hpp` - new pure helper `hy4::el::kv_bytes_token(row_bytes, layers, copies,
  drafter)`: `row_bytes x (layers x copies + drafter ? 1 : 0)`, copies 0 read as one. No CUDA, no
  geometry - it takes the row bytes the engine already computed.
- `src/hy4/hy4_model.cu` - `Impl::kv_bytes_token()` (beside `kv_rb` / `ix_rows_bytes`): the
  layout's own row `kv_rb()` (the 8-bit or F16 row `--kv` picked - q8 vs f16 honoured, nothing
  recomputed), times the trunk's indexed layers (`g.swa[il] == 0`: a sliding ring holds a window,
  not a row a position - the same growing-row count `nix` the kv_streaming INFO line and the spill
  regions use), times every tensor-parallel member's copy (`tp > 1 ? tp : 1`; hy4_tp.hpp: each
  member keeps a copy of the caches), plus the MTP block's rows once when the drafter is loaded
  (`M.mtp` - it stands on the head's GPU alone; the DFly2 drafter reads the trunk's caches and adds
  no rows). `Model::kv_bytes_token()` forwards it.
- `src/hy4/hy4_model.hpp` - the `Model::kv_bytes_token()` declaration.
- `src/hy4/hy4_main.cpp` - the serve header's INFO line (was :950) ends
  `... vram_slots=%d expert_slots=%d kv_bytes_token=%lld\n` with `(long long) m.kv_bytes_token()`.
  serve then sizes a Hy4 conversation's cache as `context x kv_bytes_token` (all of it VRAM: see
  the kv_resident note under Open questions).

## Files

- `src/hy4/hy4_elastic.hpp` - the helper.
- `src/hy4/hy4_model.cu`, `src/hy4/hy4_model.hpp` - Impl / Model `kv_bytes_token()`.
- `src/hy4/hy4_main.cpp` - the INFO line.
- `tests/hy4_elastic_test.cpp` - the helper's arithmetic on Maya-S's rows (512 + 64 values: 672
  bytes 8-bit, 1152 F16 - the sizes the file's granule checks already pin): 42 growing layers one
  copy (28224 / 48384), `--tp 4` beside the MTP block (113568 / 194688), every member's copy a
  whole multiple, the drafter adding exactly one row whatever `--tp` does, nothing growing sizes
  nothing, copies 0 the layer split's one.
- `serve/test_new_engines_ui.py` - new `Hy4KvBytesToken` (no Node): a stand-in engine prints
  hy4_main.cpp's start lines (the INFO with `kv_bytes_token=28224`, the READY with its words)
  through serve/server.py's real start loop (`StrataEngine`), asserting `engine.info` carries the
  key with `engine_kind=hy4` and `Service.context_limits()` passes it to `/api/context`; the
  page's format pin (`test_the_engines_lines_are_the_ones_read_here`) now reads the INFO's tail as
  the engine prints it (`"vram_slots=%d expert_slots=%d kv_bytes_token=%lld\n"`).
- `scratch/build-s4-hy4-kv/` - the build dir (untracked, gitignored scratch).

## Build and tests

- Configure: `cmake -S . -B scratch/build-s4-hy4-kv
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON` (the last two: the project gates CUDA behind
  `MAYA_ENABLE_CUDA`, and `MAYA_BUILD_TESTS` defaults OFF in this tree, which would leave the
  `hy4_elastic_test` target out).
- `cmake --build scratch/build-s4-hy4-kv --target maya-hy4` (the only engine target built, per the
  plan): built clean for sm_75; the only warnings are pre-existing (`ffe` unused at
  hy4_model.cu:7403, mm3_os.hpp's volatile compound assignment).
- `scratch/build-s4-hy4-kv/hy4_elastic_test`: `hy4_elastic_test: ok` (rc 0).
- `serve.test_new_engines_ui` (via `/opt/llm/saguaro/.venv/bin/python -m unittest`): 39 tests OK,
  including the new `Hy4KvBytesToken.test_the_info_line_fills_the_field` and the Node-gated format
  pin. Only the modules the plan names were run; no servers started, no GPU touched (the Hy4 card
  runs stay HELD).

## Commits

- engine: helper + Impl / Model + INFO line.
- tests/hy4_elastic_test.cpp: the helper's checks.
- serve/test_new_engines_ui.py: the INFO-line test + the format pin.
- this report.

## Open questions

- Sliding-window layers are not counted: their rings hold `n_swa + slack` positions whatever the
  conversation grows to, so a row a position there is not a per-token cost. That matches the other
  engines with sliding layers (GLM counts `dsa_layers()` only, src/core/glm_model.cu:1178; DS4
  counts the compressed-KV sources, not the FP8 window) and hy4's own `nix` for the streaming pin
  ceiling and the spill regions. If the audit's "summed over the layers" meant every layer
  including the rings, the count would be `g.n_layer` instead of the indexed ones - one line in
  `Impl::kv_bytes_token`.
- The loaded MTP block's rows are counted once (its cache grows a row a position too, swa=0 /
  indexed like the trunk's). The measured Maya-S config runs with no drafter (`mtp=0`), so the
  4x T4 figure is unaffected; a `--mtp` start reports the extra 672 / 1152.
- The pack's swa pattern is not in the repo, so the real Maya-S value (42 trunk layers, some
  sliding) is not pinned here: the serve test's 28224 is a stand-in for "the engine's own count",
  and the unit test's 42 is a layer-count stand-in at Maya-S's real row sizes. A card run's INFO
  line (HELD) will show the true figure; nothing else reads it back.
- Under `--tp`, the KV-streaming host rows are one shared copy per layer while the VRAM rows are a
  copy a member; the count follows the plan's "over the TP members ... the whole model's per-token
  cost" (every member's VRAM copy), like DS4 counting "every device that holds a copy".
- serve splits a streamed cache VRAM / RAM by `info["kv_resident"]`, but hy4's `kv_resident=` sits
  on its kv_streaming line, which hy4_main.cpp prints as a `NOTE` (line 948 prints every
  `info_lines()` entry that way) - the server parses only `INFO` lines, so for Hy4 the whole cache
  reads as VRAM even with streaming on. Out of this plan's scope (it names kv_bytes_token only);
  moving `kv_resident=` onto the main INFO line, as mm3 does (src/mm3/mm3_main.cpp:343), would be
  the follow-up.
