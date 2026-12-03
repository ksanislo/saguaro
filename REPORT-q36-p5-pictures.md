# REPORT - Q36-P5 (Qwen3.6-35B-A3B), pictures on by default

Base: `saguaro/q1-q36-p5-pictures` (from the P01 text lane, `saguaro/q1-q36-p01-text` @ `ba4ba0aad`).
Plan: `PLAN-q36-p5-pictures.md`; design: `ref/ROADMAP-qwen36-35b.md` P5, `ref/QWEN36.md` "Pictures".
Run unattended, CPU only, no GPU touched, nothing downloaded. Everything stayed inside this
worktree; command output and build objects under `scratch/`. P2 (saves) and P3 (pause) stay on
their branches: this lane touched the picture path only, and the pause/save verbs keep P01's
refusals.

## Bottom line

P5 landed on the Saguaro side, in four commits. The engine needed nothing: the in-tree q36
driver already carries the whole picture path (verified below, cited). The lane restored the
P5 card gate's missing half from history, fixed the one place where the server applied a
Flash-Next-only reader knob to a q36 config, pinned unsloth's `mmproj-F16.gguf` (repo,
revision, size, SHA-256) with the fetch + reader-rule code the q36 install flow will call, and
wrote down the roadmap's allowed exception instead of porting the encoder lending (`VLEND` /
`VRECLAIM`): the q36 GPU reader is resident and starts before the engine sizes its caches.
Every CPU check the touched code has runs green; the sm_75 compiles are clean here, sm_61 and
HIP are the manager's (toolchain facts below).

## Engine verification (read, cited; no engine change)

The plan's "the engine placing the encoder rows at `<|image_pad|>` with 2-D positions" is
already what `engines/qfn/src/qwen35/q36_engine.cu` (0.1.49 + the rename layer) does, and the
reader is model-agnostic:

- `--vision` (`:3779`); `GENI` / `BGENI` without it answered "this engine was started without
  --vision" (`:3487-3488`); the rows land per request via `set_images` (`:3529`, `:3931`).
- `kImagePad = 248056` (`:3062`); `build_images` (`:3083-3136`) reads the `SVE1` encoder
  records - a record whose width differs from the model's `n_embd` is refused (`:3094-3097`,
  called with `E.m->g.n_embd` / `m.g.n_embd`: 2048 for q36) - and lays each picture's rows
  over its run of `<|image_pad|>` cells, erroring on a run that is shorter than the rows.
- Positions: `mtab` `[cell][3]` t/h/w, interleaved M-RoPE "pair p takes stream p % 3",
  llama.cpp's IMROPE sections 11 / 11 / 10 (`:253-256`, used at `:281`); a picture's cells get
  `(t, h, w) = (p, p+row, p+col)` and following text continues at `p + max(nx, ny)` (`:3132-3136`).
- The reader: `vision-qfn` (mtmd at the engine's pin) prints `READY <n_embd>` read from the
  tower's `projection_dim` (`engines/qfn/tools/vision/strata_vision.cpp:242-250`) - the width
  comes from the file, so the 2048-wide q36 tower needs no reader build of its own.
- Room without lending: the server starts a non-elastic reader BEFORE the engine
  (`Service.load`, `engines/qfn/serve/server.py:5272-5279` "a GPU encoder takes its VRAM before
  the engine sizes its cache"), which is the q36 story; the q36 engine has no `VLEND` /
  `--vram-elastic` (those live in the Flash-Next driver).

## What changed (commits, newest first)

1. `8e542f34f` **docs** - `docs/DIVERGENCE.md` QFN entry 18: q36 pictures are the written
   exception to the encoder lending (resident non-elastic reader, start order instead of
   `VLEND`; the one reader rule; the tower pin). `CHANGELOG.md`: the 1.2.9 note for intake
   step 2.
2. `948c55704` **setup** - the mmproj fetch with its SHA-256 and the 24 GB reader rule:
   `tools/qfn/download.json` gains `"qwen36_vision"` (unsloth `Qwen3.6-35B-A3B-MTP-GGUF` @
   `5bc3e238d9…`, `mmproj-F16.gguf` 899,283,584 B, sha256 `71f3cbc1…` - values restored from
   the pruned vendored setup `f5ec61040~1:engines/qfn/setup.py`, provenance in the section
   note; the Flash-Next sections untouched). `saguaro.py`: `q36_vision_model`
   (offer_download form, hub name `mmproj-F16.gguf`, local name
   `mmproj-Qwen3.6-35B-A3B-F16.gguf`), `q36_vision_mode` (= `vision_reader.wanted`, the same
   module serve reads: on by default, CPU reader < 24 GB, card's reader from 24 GB, explicit
   ask kept), `q36_vision_section` (resident entry, **no `elastic` key** by the written
   exception, `max_tokens` = the kind's default named out loud) and `q36_vision_step`
   (download + size + sha256 check + QFN's reader program reused through its build stamp).
   New `tools/test_setup_q36.py`.
3. `8c4bc6c0a` **serve family rule** - the `#1322` fallback (`vision` section, no `--vision`
   in args) still adds `--vision` for every family, but `--vram-reserve-mib 700` is now
   Flash-Next-only: the q36 engine ignores that flag (serve-mode skip) and gets its room from
   the reader-first start order. `test_q36_config.py` pins it (new test), `serve/server.py`
   comment records the why, and `serve/qfn_engine.py` was re-extracted with
   `tools/saguaro/extract_qfn_engine.py` (its `engine_args` is the only change; a second
   re-extraction reproduces the file).
4. `c93698a9f` **tools** - the P5 card gate's missing half restored byte-identical from
   history (`f5ec61040~1:engines/qfn/tools/qwen35`, cmp-verified): `q36_mtmd_dump.cpp`
   (llama.cpp's mtmd side), `q36_venc.py` (drives `vision-qfn`'s ENC protocol - what
   `q36_vision_cmp.py` calls by default), `make_big_picture.py`, and the `pictures/` fixtures
   (`shapes.png`, `code4217.png`, `big1024.png`). `tools/qwen35/README.md` now names the
   gate's real dependencies (the mtmd dump and `q36_venc`, not `q36_llama_dump` - the P01
   review's nit 6) and drops the "Pictures are P5 (deferred)" line.

## Files touched

- new: `tools/qwen35/q36_mtmd_dump.cpp`, `q36_venc.py`, `make_big_picture.py`,
  `pictures/{shapes,code4217,big1024}.png`, `tools/test_setup_q36.py`
- edited: `tools/qwen35/README.md`, `engines/qfn/serve/server.py`,
  `engines/qfn/serve/test_q36_config.py`, `serve/qfn_engine.py` (generated, re-extracted -
  never hand-edited), `tools/qfn/download.json`, `saguaro.py`, `CHANGELOG.md`,
  `docs/DIVERGENCE.md`
- no engine source changed; no file outside this worktree read or written.

## Tests run (CPU only, one at a time) and results

| # | What | Command | Result |
| - | ---- | ------- | ------ |
| 1 | q36 serve config (family) | `tools/run_qfn_serve_tests.py test_q36_config` | OK (5: the 4 P1 contract rows + the new no-vram-reserve row) |
| 2 | Flash-Next fallback kept | `tools/run_qfn_serve_tests.py serve.test_server.PeerDevice` | OK (4) - the whole `test_server` module exceeds the 120 s box limit (it spawns engine stand-ins), so the class covering the edited path was run |
| 3 | q36 pictures in setup | `python -m unittest tools.test_setup_q36` | OK (9) - pin, download form, the 23.5 GB boundary, asks kept, entry shapes, entry = the server's own `Vision.token_limit` defaults |
| 4 | Flash-Next setup (shared manifest) | `python -m unittest tools.test_setup_qfn` | OK (159, 1 skip - pre-existing pattern) |
| 5 | engine CPU test (q36 sampler) | `g++ -std=c++17 engines/qfn/src/qwen35/sampling_test.cpp && run` | `269 checks passed` (same as the P01 lane) |
| 6 | byte-identity | `git show f5ec61040~1:… \| cmp -` per restored file | 6/6 identical |
| 7 | generated-file identity | `tools/saguaro/extract_qfn_engine.py` re-run | clean tree (reproduces `serve/qfn_engine.py`) |
| 8 | py_compile | `saguaro.py`, `engines/qfn/serve/server.py`, both test modules, `serve/qfn_engine.py`, `q36_venc.py`, `make_big_picture.py`, `q36_vision_cmp.py` | clean |

Engine **builds** here (compile-only, nothing run - this box's `nvcc` is CUDA 13.1, no ROCm):

- `nvcc -std=c++17 -c -arch=sm_75 q36_engine.cu` - clean (one pre-existing unused-function warning)
- `nvcc … -arch=sm_75 -DSAGUARO_Q36_CPU_POOL=1` (the hybrid path) - clean
- `nvcc … -arch=sm_61` - `nvcc fatal: Unsupported gpu architecture 'sm_61'`: CUDA 13 dropped
  Pascal, same finding as the P01 lane - a CUDA 12.x toolkit box remains the manager's.
- HIP - no `hipcc` / ROCm on this box: not attempted (roadmap builds HIP; manager run).

## Deferred / open, with the concrete reason

1. **The q36 install flow itself** (FAMILIES entry, catalog rows, docs rows) - unchanged from
   the P01 lane: gated on the Strata 0.2.24 intake and the card+download validation run. The
   picture steps (`q36_vision_step`) are ready for that wiring and CPU-tested now; nothing
   calls them yet.
2. **AMD CPU-reader build** - `compile_vision_qfn` compiles one reader per build folder
   (CUDA program or `-hip` program); a runtime-free `vision-qfn` for an AMD CPU-mode entry is
   not produced today, so the step falls back to the card's program run without `--gpu` (that
   PC's ROCm loaded for the engine already). Land the CPU-only reader compile with the catalog.
3. **The installer's `--vision yes|no|gpu|cpu` flag** - upstream's own-path flow had it; the
   saguaro CLI carries `--no-vision` only. `q36_vision_step` reads `getattr(a, "vision", None)`
   so the flag can join the catalog work without touching these functions.
4. **Picture rows through the pause/save machinery** (the roadmap's P5 sentence) - P2/P3 own
   those verbs on their branches; until they land, a q36 `SAVE`/`PAUSE` answers P01's clean
   refusal and pictures keep working solo and in `--batch` (the engine's `GENI` / `BGENI`
   path), which is what this lane verified by reading, not on a card.

## GPU / card tests for the manager (this lane ran none)

- **`tools/qwen35/q36_vision_cmp.py` vs llama.cpp** (the roadmap's P5 card test): now complete -
  build `q36_mtmd_dump.cpp` against a llama.cpp checkout with `libmtmd`, download the pinned
  GGUF + tower (the manifest values), fixtures in `tools/qwen35/pictures/`. Expect the
  "Pictures checked against llama.cpp" table in `docs/QWEN36.md` (KL within the llama.cpp
  floor, same first token, same text; a no-picture request identical to pictures-off).
- **`health.sh --vision`** on a q36 config: reader starts before the engine; on a >= 24 GB
  card confirm the GPU reader's ~1.2 GB is gone before the engine sizes its caches (no start
  OOM, prompt + one picture answer); on < 24 GB confirm the CPU reader (seconds a picture,
  zero VRAM) and `max_tokens` 300.
- sm_61 compile on a CUDA 12.x box; HIP build (no `hipcc` here); the first `GENI` round-trip
  through the shipped server once the catalog lands (`tools/qwen35` still holds
  `q36_vision_proto.py` / `q36_vision_serve.py` in history if a harness is wanted).
- A text no-regression check with the picture options on (`q36_solo_gate`-style, listed in
  `ref/QWEN36.md`'s Testing table) belongs to the same card run as P0's `q36_lgcmp`.

## Open questions

1. The tower pin (`5bc3e238d9…`, sha256 `71f3cbc1…`) is restored from the pruned vendored
   setup - it is the value Strata shipped for unsloth's MTP GGUF repo. Confirm at the first
   download that the pinned revision still serves those bytes (the setup fails loudly if not).
2. Does the `mtmd` at engines/qfn's llama.cpp pin accept the q36 tower's architecture key?
   It is the `qwen3vl_merger` family at width 2048 and the reader takes the width from the
   file's `projection_dim`, so this should pass - `q36_vision_cmp` proves it on the first card
   run; if the pin predates the tower, the pin (or the vendored mtmd) moves with it.
3. The 24 GB rule on a **hybrid** q36 install (UD-Q4_K_XL on a 24 GB card with experts in a
   RAM tier): the resident GPU reader now competes with the session caches instead of the
   expert room; QWEN36.md's numbers measure the reader alongside the full placement - worth a
   line in P7's card matrix before promising `--vision gpu` there.
4. Should the web Models page expose the q36 reader choice (`gpu`/`cpu`) the way it does for
   Flash-Next's elastic encoder? The config keys are the same shape minus `elastic`; the
   page work likely rides with the catalog.
