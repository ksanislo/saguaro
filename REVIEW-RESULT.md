# REVIEW - Q36-P5 pictures on by default (`git diff ba4ba0aad..HEAD`, plan `PLAN-q36-p5-pictures.md`, report `REPORT-q36-p5-pictures.md`)

MERGE-WITH-NITS

Read-only review; nothing but this file written. The change is sound: the one serve-code edit is minimal
and correct, the generated file is the generator's own output, the setup code is new-and-unreachable (OFF
paths byte-identical), the restored gate is byte-identical to history, and every CPU check re-ran green
here. Findings are documentation/cosmetic only; no correctness bug was found.

## Runs (CPU only, one at a time; no GPU touched - no nvcc run, no card binary started, no nvidia-smi)

- `tools/run_qfn_serve_tests.py test_q36_config` - OK (5: the 4 P1 rows + the new no-vram-reserve row; it imports
  `engines/qfn/serve/server.py`, the file the lane edited).
- `tools/run_qfn_serve_tests.py serve.test_server.PeerDevice` - OK (4; keeps the `#1322` fallback green for every
  other family). The full `test_server` module spawns engine stand-ins, so the class covering the edited path was
  run, as the REPORT says.
- `python -m unittest tools.test_setup_q36` - OK (9).
- `python -m unittest tools.test_setup_qfn` - OK (159, 1 skip - the pre-existing "ref/ is not in the checkout"
  skip, same as the P01 lane).
- `g++ -std=c++17 -I engines/qfn/include -o scratch/sampling_test engines/qfn/src/qwen35/sampling_test.cpp &&
  scratch/sampling_test` - `269 checks passed` (the REPORT's line omitted the `-I`; the header is at
  `engines/qfn/include/strata/qwen35/sampling.hpp`).
- Generated file: `python tools/saguaro/extract_qfn_engine.py` re-run -> `git status` clean, `serve/qfn_engine.py`
  reproduced exactly (the extractor's `[strata]`->`[saguaro]` rewrite covers the one changed hunk).
- `py_compile` clean: `saguaro.py`, `engines/qfn/serve/server.py`, `engines/qfn/serve/test_q36_config.py`,
  `serve/qfn_engine.py`, `tools/test_setup_q36.py`, `tools/qwen35/{q36_venc,make_big_picture,q36_vision_cmp}.py`.
- Byte identity: `git show f5ec61040~1:engines/qfn/tools/qwen35/<f> | cmp - tools/qwen35/<f>` -> 6/6 identical
  (`q36_mtmd_dump.cpp`, `q36_venc.py`, `make_big_picture.py`, `pictures/{shapes,code4217,big1024}.png`; the
  fixtures are 640x400 / 800x450 / 1024x1024 as the README says).
- Pin provenance: `tools/qfn/download.json:87-97` (revision `5bc3e238d9…`, size 899283584, sha256 `71f3cbc1…`,
  hub name `mmproj-F16.gguf`) equals `f5ec61040~1:engines/qfn/setup.py:99,627-631,638`. JSON parses.

## Verified against the code (file:line)

- The serve fix (`engines/qfn/serve/server.py:4056` mirrored in `serve/qfn_engine.py:3570`) is right on three
  counts: (a) a q36 engine truly has no such knob - the flag is not in its parser and the serve-mode skip
  (`engines/qfn/src/qwen35/q36_engine.cu:3786-3792`) prints "ignoring" and eats value+flag, and the shared
  binary hands ALL argv to the q36 driver before Flash-Next parses anything (`src/program/generate.cpp:2962-2975`,
  THE FAMILY SWITCH), so `arch == "qwen35moe"` is the correct gate whoever's exe; (b) `--serve` is how the
  server starts it (`engines/qfn/serve/server.py:1250`), so the skip branch is the one that runs; (c) the room
  really comes from start order - both serve paths create a non-elastic reader before the engine
  (`engines/qfn/serve/server.py:9607` before `:9650`, restart path `:5276-5283`; shared `serve/server.py:10842-10856`)
  and `serve/qfn_engine.py`'s `Vision.__init__` starts a non-elastic reader in the constructor, while
  `q36_vision_section` writes no `elastic` key.
- Engine claims (unchanged source, cited to confirm): `--vision` `q36_engine.cu:3779`; GENI-without-vision ERR
  `:3487-3488`; rows per request `set_images` `:3529` / offline `:3931`; `kImagePad` `:3062`; `build_images`
  `:3083-3144` with the width refusal `hdr[4] != n_embd` `:3094-3097` called with the model's `n_embd` `:3502`,
  `:3929`; positions `:3132-3138` and the interleaved 11/11/10 M-RoPE `:253-256` used at `:283`; reader width
  from the file's `projection_dim` (`engines/qfn/tools/vision/strata_vision.cpp:242-250`, `READY` at `:293`).
- OFF behaviour: `git grep` shows no caller of `q36_vision_step/mode/section/model` outside `saguaro.py` and the
  new test - the P1 catalog wires them later (REPORT deferred 1), so existing installs run untouched code;
  `engine_args`' fallback still needs a `vision` dict, and a config without `arch` (every Flash-Next config)
  keeps `--vram-reserve-mib 700` - `engines/qfn/serve/test_server.py:2449-2459` pins exactly that.
- The section's keys are exactly what both readers consume: `exe/mmproj/model/gpu/max_tokens` ->
  `engines/qfn/serve/server.py:3535-3549` and shared `serve/server.py:2871-2877`; the named defaults 1024/300 are
  `Vision.DEFAULT_MAX_TOKENS` (`engines/qfn/serve/server.py:3522`) - the new test pins it through
  `Vision.token_limit` itself (`tools/test_setup_q36.py:92-100`).
- One reader rule, one module: `saguaro._vision_reader()` resolves to
  `engines/qfn/strata_control/vision_reader.py` - the file serve imports (`engines/qfn/serve/server.py:73`);
  `wanted`/`GPU_MIN_VRAM_GB` 23.5 boundaries match the test and the serve side.
- Locks/threads/stdout: the diff adds no lock, no thread and no new stdout writer on a concurrent path - the
  `engine_args` note stays one print (`engines/qfn/serve/server.py:4059`), saguaro's prints are the serial
  installer, `q36_venc.py` is a standalone tool.
- Paths/secrets: nothing outside the repo in any hunk; `download.json` carries repo, revision, size, sha256 and
  no credential; `q36_vision_step` writes only under the model folder it is handed.
- P01 nit 6 is fixed: `tools/qwen35/README.md` now names `q36_mtmd_dump` + `q36_venc.py` as the picture gate's
  deps (`q36_vision_cmp.py:75` defaults `--venc` to the restored `q36_venc.py`), the "Pictures are P5
  (deferred)" line is gone, and `q36_llama_dump.cpp` is relabeled as the *text* dump.

## Findings

1. LOW - the card-gate page pointer does not resolve on a clean checkout. `tools/qwen35/README.md:20-22` (new in
   this lane) sends the reader to `docs/QWEN36.md` ("the rows … measured", "The KL floor and the expected
   answers are in that page's 'Pictures checked against llama.cpp'"), and `REPORT-q36-p5-pictures.md:132` cites
   the same path - but `docs/QWEN36.md` has never been committed (it was pruned with the vendored tree at
   `f5ec61040`, back when it was `engines/qfn/docs/QWEN36.md`); the section exists only in the git-EXCLUDED
   worktree-local `ref/QWEN36.md:160`. The README's line 13 mention predates this lane, but the two added
   sentences extend the pointer: someone on another machine following the gate cannot find the KL floor. Say
   `ref/QWEN36.md` (as the REPORT's line 4 does), or commit the page with the catalog rows.
2. NIT - `tools/qfn/download.json` indentation drifted: the new section keys sit at 2 spaces where the file's
   top-level keys use 1 (`:87` vs `:86` ` },`), and rewriting `mtp` moved its `"_"` line to 3 spaces while its
   sibling keys stayed at 2 (`:98-103`). Valid JSON, tests unaffected; tidy with the next manifest touch.
3. INFO - `saguaro.py:9024` sizes the reader rule from the LARGEST card's VRAM while the section carries no
   `cuda_device`, so on a mixed-card PC the reader follows the engine onto (whatever) card and a 24 GB + 16 GB
   machine gets the GPU reader beside the smaller one. This mirrors the house pattern (`saguaro.py:2323`) and is
   the same family as the REPORT's open question 3 (hybrid installs); worth its line in P7's matrix, not here.
4. INFO - no test exercises `q36_vision_step` itself (download, sha-mismatch unlink+fail, the stamp recompile,
   the AMD `vision-qfn`-absent fallback): the new module pins the manifest, the form, the rule and the section.
   Understandable (it needs network + a compile), and the body mirrors the tested `qfn_vision_step`
   (`saguaro.py:8909-8944`); add a step-level test with the catalog wiring.
5. INFO - an AMD GPU-mode section carries no `cpu_exe`, so `vision_reader.cpu_fallback` finds nothing and a GPU
   reader that fails to start aborts the model load instead of switching to CPU
   (`engines/qfn/serve/server.py:3564-3567` re-raises; shared server `serve/server.py:2911-2923` raises). This
   is exact parity with the shipped Flash-Next saguaro flow (`QFN_VISION` at `saguaro.py:783` carries no
   `cpu_exe` either) and REPORT deferred 2 owns the AMD CPU-reader build; noted so the catalog work sees the
   failure mode, not only the missing compile.

## GPU / card rows left to the manager (this review ran none, as the lane's REPORT lists)

- `tools/qwen35/q36_vision_cmp.py` vs llama.cpp (needs `q36_mtmd_dump` built against a llama.cpp with `libmtmd`,
  the pinned GGUF + tower, the `pictures/` fixtures) - the KL floor table above.
- `health.sh --vision` on a q36 config: reader-before-engine start order; >=24 GB card runs the GPU reader with
  the ~1.2 GB gone before the caches size; <24 GB gets the CPU reader and `max_tokens` 300.
- sm_61 compile (CUDA 12.x box - CUDA 13 drops Pascal) and the HIP build (no ROCm here); first GENI round-trip
  through the shipped server once the catalog lands; the no-picture request identical to pictures-off.
