# REPORT-nc-n0-10 - NemoChonk N0.10: the MTP head library

Job N0.10 of `./PLAN-nc-n0-10.md`: build the MTP head (Mistral 5 Nano
`NemoChonk-Nano-95B-A7B-Preview`) as a C++ library with CPU parity tests, CUDA
and HIP sources that compile, no GPU, no engine change. Status: **done**, all
tests green, both device toolchains clean. CPU-only; nothing committed touches
`serve/` or `engines/` (feature stays OFF).

## What was built

`models/nemochonk/mtp/` - the MTP ("next-token") head, one block's worth:

- **The MTP layer** (`mtp_step`): the `e` and `h` norms, `eh_proj` on
  `concat(emb, h)`, the DSA layer (its q/k/v projections, the indexer's
  scores/picks over `kernels/dsa.hpp`, and attention over the picked rows), the
  MoE layer via `moe/moe.hpp`, the shared head norm and the head. Mirrors
  `tools/nemochonk/ref.py`'s `Model.mtp()` transcription, which mirrors llama.cpp
  #35052.
- **The layer's own K/V + indexer state** (`State`): grow, append, rollback by
  row count (the GDP "rollback by update count" pattern), so a rejected draft
  truncates the cache without a copy.
- **The depth-3 draft chain**: `mtp_step` over a carried `State`; a chain run one
  row at a time reproduces the batch row for row, bit for bit.
- **The draft head over a likely-vocabulary subset**: `validate_draft_vocab`
  (the QFN `MtpDrafter`'s `--mtp-draft-vocab` precedent) and
  `draft_head_logits`, which gathers the subset rows and reuses `dense_mm`.
- **Device source** (`mtp.cu`, one file for CUDA and HIP): `mtp_attn_kernel`
  (one thread per (row, head)) and `mtp_rms_norm_kernel` (one warp per row) plus
  their launchers.

## Files

Added:
- `models/nemochonk/mtp/mtp.hpp` - API + inline core (`Shapes`, `Weights`,
  `State`, `Result`, `mtp_attn_head`, `mtp_rms_norm`, `mtp_step`,
  `validate_draft_vocab`, `draft_head_logits`, device launcher decls).
- `models/nemochonk/mtp/mtp.cpp` - host backend (reuses `moe::dense_mm`,
  `moe::moe_forward`, `dsa::index_scores_f32`, `dsa::index_picks`,
  `dsa::layer_norm`).
- `models/nemochonk/mtp/mtp.cu` - CUDA/HIP single source (kernels + launchers).
- `models/nemochonk/tests/mtp_fixture.hpp` - shared helpers (`AllWeights`,
  `bundle_all`, `tiny_moe_params`, `tiny_shapes`).
- `models/nemochonk/tests/mtp_parity_test.cpp` - whole-block parity.
- `models/nemochonk/tests/mtp_chain_test.cpp` - state/chain/draft-head.

Changed:
- `models/nemochonk/CMakeLists.txt` - new `nemochonk_mtp` STATIC target (links
  `nemochonk_kernels nemochonk_moe maya_warnings`; adds `mtp/mtp.cu` + HIP
  `LANGUAGE` + the gpu-runtime target only under a backend) and the two new test
  registrations (`FIXTURES_REQUIRED nemochonk_fixtures LABELS nemochonk`).
- `tools/hip_syntax_check.py` - restored the `models/` sweep that the n0-5 merge
  had put in and the n0-7 `--theirs` merge had dropped, so the default sweep
  actually reaches the family's `.cu` sources (including `mtp.cu`).

## Tests run and results (all CPU, `CUDA_VISIBLE_DEVICES=`, ctest one at a time)

New, both 0 failed:
- `nemochonk_mtp_parity_test` - **1374 checks, 0 failed**. Runs the whole block 7
  from the goldens' `emb` / `result_norm` inputs and checks every MTP seam in both
  layouts (f32 bar `1e-5`, mx bar `1e-2`): `mtp_x`, `dsa_q/k/v`, `idx_q/k/w`,
  indexer `score` (vs `ref` tight and vs `llama` by the layout bar), the indexer
  picks (`pick_flips`: **0 flips, 0 unexplained**), `margin`, `kqv` (ref + llama),
  `mixer_out`, MoE `probs/sel/weights/latent/routed/shared/ffn_out`, `h_nextn`
  (ref + llama), `result_norm` (ref + llama), `logits` (ref + llama). ASAN/UBSAN
  clean. Deterministic (re-run identical).
- `nemochonk_mtp_chain_test` - **30515 checks, 0 failed**. State grow/rollback;
  the one-row-at-a-time chain over a carried state reproduces the batch row for
  row over 39 rows; the draft head over 8 ids scores to the full head's own logits.

Family regression (merged deps, all rc=0, 0 failed): `nemochonk_fixtures`,
`nemochonk_ref_test` (122), `nemochonk_gdp_test` (28) + `nemochonk_gdp_fixture_test`
(212), `nemochonk_dsa_test` (1289) + `nemochonk_dsa_device_test` (31),
`nemochonk_moe_parity_test` (11514) + `nemochonk_moe_fake_test` (73).

## Compile checks (required, no GPU used)

- CUDA: `nvcc 13.1 -std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra`
  on `mtp.cu` -> rc 0, zero output (no warnings).
- HIP: `tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --arch gfx1201`
  -> `96 of 96 HIP compiles clean`; explicit `mtp.cu` -> `1 of 1 clean`.

## Rules checked

- **D-043**: built from MIT sources only (`tools/nemochonk/ref.py` - the repo's
  own N0.1 MIT transcription of llama.cpp - the QFN precedent, and the plan). No
  Project Maya path (`src/nemochonk`, `tests/nemochonk`, `tools/nemochonk`,
  `src/qwen4moe`) was read, cloned, copied or ported.
- **CFG-2**: no `SAGUARO_*` / env knobs in the new code.
- **No Saguaro-made quants**: weights are read as published GGUF types via
  `dense_mm`; nothing is requantized.
- **N0**: library + CPU parity tests only; no GPU, no card time, no runtime dep,
  no engine change. Feature stays OFF (`serve/` and `engines/` untouched;
  `serve/qfn_engine.py` not modified).
- One CMake target (`nemochonk_mtp`); tests in ctest; comments kept to the family's
  documented-header style.
- Commit hygiene: named-path `git add` (never `-A`), no attribution trailers,
  temp only under `scratch/`.

## Open questions / work owed to the manager (GPU + card)

1. **Real-weight NC BAR** (the plan's `ref/PLAN-nemochonk.md` NC bar): the nano
   goldens (`nano-b0-6-t{512,3072}-v2*.ncg`) live under
   `/opt/llm/models/NemoChonk-.../goldens/`, outside this worktree and unreadable
   under the path rule. MTP seams are proven at the **tiny (in-git)** level only.
   Manager should run the NC BAR against the real-weight goldens (rel <= ~1.5e-2
   per seam; pick seams by the near-tie rule, unexplained flips must be 0).
2. **Device kernel execution**: `mtp.cu` compiles clean under nvcc sm_75 and
   hipcc gfx1201 but has not run on a card. Manager should execute
   `mtp_attn_launch` / `mtp_rms_norm_launch` on a GPU and compare against the host
   path.
3. **Optional device-body-on-CPU test** (the n0-5 `dsa_device_test` pattern): not
   added. It would require splitting `mtp.cu` into kernels-only + `mtp_launch.cu`
   and restructuring the warp-reduction norm kernel into a blockDim-1-friendly
   block reduction. Flagging for a decision rather than assuming.
4. **int8 K/V + indexer-key state for 1M context** (plan Q5): `State` holds f32
   rows for the correctness path (matching the goldens). The int8 store is the
   card's memory layout, available via N0.5's `quant_kv`/`quant_key`; wiring it
   for the 1M-context host tier is N1.4. Flagging the scoping for confirmation.
5. **Drafting policy**: the library provides the chain mechanism and draft-head
   subset validation/scoring; which tokens form the likely-vocabulary subset and
   the depth-3 stopping policy are runtime `spec/` (N1.1), not the library.

## Commits (branch `saguaro/q1-nc-n0-10`)

- `6594869a4` merge `saguaro/q1-nc-n0-3` (N0.3 GDP) - CMakeLists union.
- `3fa86480e` merge `saguaro/q1-nc-n0-5` (N0.5 DSA) - CMakeLists union (gdp+dsa
  share `nemochonk_kernels`).
- `3e6362c65` merge `saguaro/q1-nc-n0-7` (N0.7 MoE) - CMakeLists union +
  `nemochonk_moe` target.
- `ecb6ce787` N0.10 MTP library + tests + CMake target + hip_syntax sweep restore.