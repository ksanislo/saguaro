# REPORT-gl0-2-loader.md — GL0.2: the Muse Glimmer GGUF loader (job GL0.2, role coder)

Branch `saguaro/q1-gl0-2-loader`, two code commits + this report. CPU-only throughout: no GPU run, no card
time, no engine run, no nvidia-smi; the nvcc and HIP checks are compile-only. Relative paths in every code
hunk; named-path commits; no attribution lines; nothing pushed.

## What was built

- `models/glimmer/loader/gguf_loader.hpp` — the loader. Hparams from the real header's key set (the
  `muse-glimmer` architecture, the swa local/global layer pattern, the sliding window, rope on the local
  layers only, logit_scale, softcap, the eps pair, head dims). The tensor maps for the trunk and the dflash
  drafter in llama.cpp's layout. The mmproj located by name beside the model and size-checked (magic,
  version, bytes) — never loaded; GL1.5 streams it. Types per D-054: a ggml type maps when the tree's table
  both names it and has its block geometry; anything else is one error line per offending tensor naming
  tensor + type, collected and thrown together, never an abort. `describe()` is PLAN-glimmer section 7's
  ModelSpec; `to_json()` renders it.
- `models/glimmer/loader/describe_main.cpp` — the `glimmer_describe` executable (the nemochonk_describe
  pattern): `glimmer_describe <model.gguf> [--drafter P] [--mmproj P] [--describe]`, the last printing the
  ModelSpec JSON.
- `models/glimmer/tests/loader_test.cpp` — ctest `glimmer_loader_test`: the tiny 4-layer trunk + its
  5-block dflash drafter + the 2-block slice against the fixtures; the real-geometry table test reproducing
  PLAN-glimmer section 3's numbers byte for byte; the mmproj size check; the type lines; the refusals.
- `tools/glimmer/test_loader.py` — ctest `glimmer_loader_py`: a hand-rolled header-only synthetic GGUF
  writer driving the real `glimmer_describe` CLI end to end — every published type maps, the cannot-run
  types name tensor + type on one line each, the drafter/mmproj/tap refusals.
- `models/glimmer/CMakeLists.txt` — the `glimmer_describe` target + the two test registrations (the loader
  test `FIXTURES_REQUIRED` on `glimmer_fixtures`).

Commits: `b69c3a010` (loader + CLI + CMake), `f15c93096` (the two test files + the two fixes below).

## Tests run, with results

| Check | Result |
| --- | --- |
| `ctest -R "^glimmer_fixtures$"` | Passed |
| `ctest -R "^glimmer_loader_test$"` | Passed — **113 checks, 0 failures** |
| `ctest -R "^glimmer_loader_py$"` | Passed — **12 tests, OK** |
| HIP syntax check (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`) | **91 of 91 HIP compiles clean for gfx1201** |
| CUDA sm_75 full-tree build (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, `scratch/build-cuda-sm75`) | **722/722 targets, 0 failures**; the three glimmer tests re-run green under this configuration too |

The table test pins PLAN-glimmer section 3 exactly: per-layer 272,311,296 B; on-card 14,916,655,104 B
(13.89 GiB); file_total 15,673,149,440 B; drafter_total 1,870,369,792 B (1.74 GiB); kv_global per token
INT4 4,160 (default) / INT8 6,760 / FP16 13,312; kv_local 39,936 B/token with the local ring fixed at
82,427,904 B (window+16 = 2,064 positions); drafter_kv 20,480 B/token, ring 41,943,040 B; taps 66,560 B per
pending position; answer_reserve 32,768; det E1; reasoning xhigh; turbo `{}`.

Two bugs the tests caught, both fixed in `f15c93096`:

1. `describe()`'s `per_layer` was the sum over all layers; it is now per-layer (`layer_sum / n_layer`).
2. IQ1_M (ggml id 29) has a block geometry in the tree's table but no name there, so the loader died with an
   opaque `unknown quant type '?'`. A type now maps only when the table both names it and has its geometry;
   IQ1_M (and any unknown id) is one named error line — `type ? (ggml id 29) is not a type we run`. IQ1_M is
   below the UD range (IQ2_XXS .. Q6_K_XL) the plan names for this family.

Build notes: the CPU build (`scratch/build-gl02`) uses `-DMAYA_NATIVE_EXPERTS=OFF` (no ggml fetch). The CUDA
build needs ggml, so it uses `-DMAYA_NATIVE_EXPERTS=ON -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`
— the checkout on this machine at exactly the commit `third_party/ggml/VERSION.txt` pins
(3cf03257f219afbe7334045ff7c6a06ac68c627d), so no network FetchContent. With `MAYA_NATIVE_EXPERTS=OFF` the
CUDA lane cannot configure (the engine's CUDA sources include `ggml.h`), which is why the two builds use
different expert settings.

The real 5-layer slice lives under `/opt/llm/models/...` (gl0-1's F1, a manager action outside this
worktree); the plan's "slice GGUF" test line is covered here by the 2-block fixture slice that
`tools/glimmer/goldens.py check` writes into the build's fixture dir. gl0-1's BLOCKED.md item 2 (the
toolchain checks) is discharged by this job: both the HIP syntax check and the CUDA sm_75 build above were
run and pass.

## What the card checks must prove later (the manager's)

1. **The real pack through this loader**: `glimmer_describe --describe` on the real 3-file pack
   (model + drafter + mmproj) must print exactly the section-3 table above — the table test proves the
   geometry from the real header's key set, the real file proves the bytes on disk.
2. **On-card kernel parity**: the Q4_K matvec/attention kernels against the CPU reference on the tensors the
   loader maps (the loader's map is the contract; G2's KL check still needs the Q4_K dequantizer in
   `tools/glimmer/gguf.py`, noted in gl0-1's BLOCKED).
3. **mmproj streaming**: GL1.5 streams the mmproj; the loader only size-checks it. The card run must show
   the streamed read matching the size-checked byte count and the vision tower's `encode_cpu` path agreeing
   with the reference.
4. **KV cache at runtime**: allocation matching `describe()`'s numbers under real generation — kv_global
   4,160 / 6,760 / 13,312 B per token by quant, the local ring 82,427,904 B, the drafter ring 41,943,040 B +
   taps 66,560 B, the swa pattern (rope on the local layers only) and the 32,768 answer reserve.
5. **The 13.89 GiB on-card footprint** measured on the real card (allocator high-water vs `on_card`).
6. **The real slice** (F1) loaded through this loader once the manager fetches it.

## Open questions

None blocking. One for the record: if a future pack ever ships IQ1_M rows, the tree's table needs a name
entry for id 29 before this loader will take them (by design — D-054 names what it cannot run).