# REPORT-gl0-2-loader.md — GL0.2: the Muse Glimmer GGUF loader (job GL0.2, role coder)

Branch `saguaro/q1-gl0-2-loader`, three code commits + this report. CPU-only throughout: no GPU run, no card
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

Commits: `b69c3a010` (loader + CLI + CMake), `f15c93096` (the two test files + the two fixes below),
`251d8df97` (the drafter vocab derivation, found against the manager's real-header record — below),
`4f3d2f74b` (review nit N1, the CMakeLists EOF newline).

## The post-review run (12-19, after REVIEW-RESULT.md's MERGE-WITH-NITS)

The manager placed a fresh record of the real pack's headers, `ref/real-headers-1219.txt`, as a binding
input. Cross-checking the loader against it key by key found one real divergence, now fixed:

- **The published dflash drafter's header carries no `dflash.vocab_size` key** (the trunk's does), and the
  loader required it — the real 3-file pack would have been refused at load, before card obligation 1 could
  ever run. The tree's own dflash loader (`src/metal/glm_metal_dflash.cpp:114-128`) has never read the key;
  the drafter's vocab lives in its selector tensors (`selector_predecessor.weight BF16 [256, 202048]`).
  Fix (`251d8df97`): the key stays strict when present (the tiny fixture carries it); when absent
  `load_drafter` derives the vocab from `selector_predecessor.weight`'s non-rank dimension
  (`derive_dflash_vocab`), one named error line when neither the key nor the tensor is there, and
  `map_tensors`' shape check then verifies the derived value against every selector tensor (predecessor and
  successor both). Every other key in both real headers maps or is optional exactly as the loader treats it
  (the trunk's `rope.freq_base_swa`, the drafter's `attention.causal`, `target_layers`, conv/selector keys,
  and all 731 + 81 tensor names/shapes were checked against the record — the tensor maps agree).
- Review nit **N1** fixed (`4f3d2f74b`): the trailing newline at `models/glimmer/CMakeLists.txt`'s EOF.
- Review nit **N2** fixed here: obligation 6 below no longer says "once the manager fetches it" — the
  manager's slice exists (MANAGER-NOTE.md, 232accb06).

Tests added for the fix: `loader_test.cpp` +3 checks (the derivation over the tiny fixture's selector
[64, 256] → 256; a vocab-less meta parses to 0 and is derived at load; a non-integer vocab key stays a
refusal), `test_loader.py` +2 (a synthetic drafter without the key drives the real CLI to the identical
section-3 numbers, `drafter_total` 1,870,369,792; the neither-key-nor-selector drafter refuses with
`dflash.vocab_size` named).

## Tests run, with results

This run re-ran every plan-named check first-hand, CPU-only, one at a time (the build dirs under
`scratch/` were current with HEAD before each run):

| Check | Result |
| --- | --- |
| `ctest -R "^glimmer_fixtures$"` (CPU build) | Passed |
| `ctest -R "^glimmer_loader_test$"` + the binary directly | Passed — **116 checks, 0 failures** (113 + the 3 new) |
| `ctest -R "^glimmer_loader_py$"` + the test file directly | Passed — **14 tests, OK** (12 + the 2 new) |
| HIP syntax check (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`) | **91 of 91 HIP compiles clean for gfx1201**, rc 0 (`scratch/rerun-hip-check.log`) |
| CUDA sm_75 incremental build (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, `scratch/build-cuda-sm75`) | rc 0, converged on the second run; the glimmer units rebuilt with this run's change; the three tests above pass under this configuration too |

The earlier run's figures, still true: the CUDA sm_75 full-tree build was 722/722 with no `error:`/`FAILED`
line (`scratch/cuda-sm75-build.log`, coder's log, re-verified by the review).

The table test pins PLAN-glimmer section 3 exactly: per-layer 272,311,296 B; on-card 14,916,655,104 B
(13.89 GiB); file_total 15,673,149,440 B; drafter_total 1,870,369,792 B (1.74 GiB); kv_global per token
INT4 4,160 (default) / INT8 6,760 / FP16 13,312; kv_local 39,936 B/token with the local ring fixed at
82,427,904 B (window+16 = 2,064 positions); drafter_kv 20,480 B/token, ring 41,943,040 B; taps 66,560 B per
pending position; answer_reserve 32,768; det E1; reasoning xhigh; turbo `{}`.

Two bugs the original tests caught, both fixed in `f15c93096`:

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

The real 5-layer slice was made and verified by the manager (MANAGER-NOTE.md, 232accb06, N2 checked) under
`/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/`; the plan's "slice GGUF" test line is covered here
by the 2-block fixture slice that `tools/glimmer/goldens.py check` writes into the build's fixture dir, and
loading the real slice through this loader is card obligation 6 below. gl0-1's BLOCKED.md item 2 (the
toolchain checks) is discharged by this job: both the HIP syntax check and the CUDA sm_75 build above were
run and pass.

## What the card checks must prove later (the manager's)

1. **The real pack through this loader**: `glimmer_describe --describe` on the real 3-file pack
   (model + drafter + mmproj) must print exactly the section-3 table above — the table test proves the
   geometry from the real header's key set, the real file proves the bytes on disk. The drafter's vocab now
   derives from its selector tensors (this run's fix); the real file exercises that path.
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
6. **The real slice** (manager-made, 232accb06: 73 tensors, sha256-equal to the original, layers 0-4,
   block_count 5, pattern [T,T,T,F,T]) loaded through this loader — the file is outside any agent's
   worktree, so the run is the manager's.

## Open questions

None blocking. One for the record: if a future pack ever ships IQ1_M rows, the tree's table needs a name
entry for id 29 before this loader will take them (by design — D-054 names what it cannot run).