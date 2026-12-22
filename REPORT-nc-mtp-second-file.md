# REPORT-nc-mtp-second-file - NemoChonk: read the release's separate MTP GGUF

Plan: PLAN-nc-mtp-second-file.md. Base: saguaro/q1-nc-n1-1-model (ee9447029). Four commits + this report;
all work in this worktree; CPU + CUDA builds, no card touched (no GPU binary run, no engine, no nvidia-smi).

## What changed

The Model bound the MTP head only from the main pack, so with the published two-file layout
(`mtp-NemoChonk-*.gguf` beside the trunk pack) it bound with the drafter off. Now the MTP tensors are read
from the second file when the pack has none:

1. **The seat** (`include/saguaro/model/model.hpp`): `ModelConfig` carries `mtp_pack` - the family's separate
   MTP GGUF, the key nc-n1-7-setup writes (empty: the pack alone). The pack that carries the MTP block keeps
   it and ignores `mtp_pack`.
2. **The reader** (`models/nemochonk/loader/gguf_loader.hpp`): `loader::load_mtp(path, trunk)` reads an
   MTP-only GGUF with the loader's own GGUF reader (maya_artifact), both name schemes as N0.2 - blk
   (`blk.<any single index>.<kind>`, one index across the file, normalised to the index the block takes after
   the trunk) or the release's (`mtp_linear.weight`, `mtp_norm_e/_h.weight`, `mtp_norm.weight`,
   `mtp_layers.0.*`). Expected kinds + shapes come from `with_mtp_block(trunk)` (the trunk geometry with the
   DSA+MoE MTP block appended); `ffn_pre_exp_norm.weight` stays optional as the Model reads it. The file's own
   metadata is not read. Refused by name: a split file, mixed schemes, two tensors of a kind, a missing /
   unknown / misshapen / non-MTP tensor, an empty file.
3. **The Model** (`models/nemochonk/model/nc_model.cpp`, `.hpp`): `bind()` loads `cfg_.mtp_pack` when the pack
   has no MTP, appends the MTP block to the geometry (so the block walk, the state layout and the MTP slot see
   it like the one file's), and every tensor resolves from the main pack first, the second file second (each
   reference carries its owning file; the MoE rows point into the file, kept alive by the new `mtp_loaded_`
   member). Everything behind the drafter is unchanged: entries, drafts, verify windows.
4. **The declaration** (`models/nemochonk/model/nc_spec.hpp`): `describe()` reads the second file too when
   the pack has no MTP, so the two-file model declares like the one file's (the MTP must group, expert group,
   state parts incl. `mtp_h` and the MTP block's `kv.<K>`).
5. **The entry** (`models/nemochonk/model/run_main.cpp`): `nemochonk_model_run --mtp <gguf>`.
6. **The fixtures** (`tools/nemochonk/tiny.py`, `tools/nemochonk/goldens.py`,
   `tests/fixtures/nemochonk/manifest.json`): `tiny.write_trunk` / `tiny.write_mtp` (shared `_add_tensor`) -
   the main pack without the MTP block keeps the full model's bytes for every trunk tensor (166 checked
   byte-identical; the MTP block is the last spec, so every earlier draw is unchanged), and the MTP block's 27
   tensors alone under either name map with no metadata. `goldens.py check` writes and sha256-verifies the
   three files (`tiny-mx.trunk.gguf`, `tiny-mx.mtp.blk.gguf`, `tiny-mx.mtp.orig.gguf`) against the manifest's
   new `split_sha256`; `make` records them. The committed manifest pins the three sha256s.
7. **The test** (`models/nemochonk/tests/model_mtp_split_test.cpp`, `models/nemochonk/CMakeLists.txt`):
   `nemochonk_model_mtp_split_test` - the plan's test: the tiny two-file fixture gives the same greedy stream
   and drafts as the one-file pack.

## Files

- include/saguaro/model/model.hpp
- models/nemochonk/loader/gguf_loader.hpp
- models/nemochonk/model/nc_model.cpp, nc_model.hpp, nc_spec.hpp, run_main.cpp
- models/nemochonk/tests/model_mtp_split_test.cpp (new), models/nemochonk/CMakeLists.txt
- tools/nemochonk/tiny.py, tools/nemochonk/goldens.py
- tests/fixtures/nemochonk/manifest.json

Commits: dfc5fa3ae (step 1: seat + reader), 519e85148 (step 2: bind / describe / --mtp), 147c8382e (step 3:
fixtures), 69a12d184 (step 4: test), + this report.

## Tests run (CPU only; no GPU binary, no engine, no nvidia-smi)

- Header syntax check (step 1): `g++ -std=c++20 -fsyntax-only -Wall -Wextra` on the touched headers, rc 0.
- **Full CPU build** (`scratch/build-cpu`, Release, tests on): 365/365 steps, rc 0, 0 warnings.
- **Full CUDA build** (`scratch/build-cuda`, `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75`): 791 steps, rc 0, 0 errors; `nc_ops_gpu.cu` compiled by nvcc 13.1 (sm_75).
  The only warnings are pre-existing, in files this plan does not touch (src/core/weights.cpp,
  src/kernels/cuda/glm_ffn.cu / glm_fast.cu).
- **HIP syntax check** (the brief's exact command): rc 0 - `src/ 102 of 102, engines/qfn 82 of 82 HIP compiles
  clean for gfx1201` (log: scratch/hip-check.log).
- `ctest nemochonk_fixtures`: Passed (regenerates the tiny GGUFs, sha256-checked incl. the three split files).
- `ctest nemochonk_model_mtp_split_test`: **Passed - 146 checks, 0 failed.** One-file vs two-file (blk and orig
  MTP files): the same every-position logits, MTP entries, 8-token greedy stream and depth-3 draft chain
  (tokens, q, logits), bit for bit; the pack-carries-the-MTP arm ignores `mtp_pack`; the drafter-off arm binds
  the trunk alone with the same stream; `describe_config` declares the two-file model like the one file's
  (info, drafts, must, experts, state parts incl. `mtp_h`); the refusals - a missing MTP file (named), the
  full pack and the trunk as the MTP file.
- `ctest nemochonk_model_test`: Passed (the bind path changed; 977 checks as on the base).
- `ctest nemochonk_loader_test`: Passed (the loader header changed).
- `nemochonk_model_run` smoke (CPU binary, the fixtures): `--pack tiny-mx.trunk.gguf --mtp
  tiny-mx.mtp.{blk,orig}.gguf --tokens <golden> --decode 6 --draft 3` decodes the same greedy stream as the
  one-file run (`171 83 75 139 34 174`; drafts accepted 0 / 18, as on the base - the tiny model's drafts do
  not match greedy, the streams do).
- `python3 tools/nemochonk/goldens.py check --out scratch/fixcheck`: rc 0 (log: scratch/fixcheck.log).

Per the brief, only the plan's test modules were run (the two-file test, plus the model / loader tests of the
files it touches); the rest of the nemochonk suite is untouched by this plan's code.

## GPU work owed to the manager (never run here - the cards serve other work)

- `nemochonk_model_test` and `nemochonk_model_mtp_split_test` under a real CUDA / HIP backend (the CPU build
  ran them; the GPU build compiled `nc_ops_gpu.cu` but ran nothing on card).
- `nemochonk_model_run --pack <trunk> --mtp <mtp>` on card (the N1.1 owed G1 / G2 / 32K smokes, two-file
  layout), and the drafted-vs-undrafted acceptance on a real card.
- `ctest -L nemochonk` on card if the manager wants the whole family suite green there.

## Open questions

1. **The release's real `mtp-*.gguf` shape is assumed, not seen.** The reader takes the MTP block's tensors
   alone (either name map, no metadata) and refuses anything else by name - a file carrying the shared head
   (`output.weight`) or trunk tensors would be refused. If the published file differs (e.g. carries the head,
   or llama.cpp's split conventions), `load_mtp` needs the relaxation; the fixture pins the assumed shape.
2. **The blk scheme's block index is accepted as any single index** (normalised to the index after the trunk),
   so `blk.0.*` and `blk.7.*` both read; a file mixing indices is refused.
3. **nc-n1-7-setup does not exist in this tree yet.** The key is defined as `ModelConfig::mtp_pack` (the ARCH 3
   seat); the setup job must write that key, and the engine / serve wiring (N1.7 / N1.8) must pass it through -
   both outside this plan.
4. **Drafter off + `mtp_pack` set:** the second file is validated but its weights are not bound, and the
   geometry still declares the MTP block (no MTP state parts). Harmless; noted for the setup job's verdicts.