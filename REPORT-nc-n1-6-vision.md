# REPORT-nc-n1-6-vision - NemoChonk N1.6: the Pixtral vision tower

Job: `PLAN-nc-n1-6-vision.md` (ref/PLAN-nemochonk.md row N1.6). Role: coder. Base: `saguaro/q1-int-nc0`
(`c6823bbd2`). Branch: `saguaro/q1-nc-n1-6-vision`, local (the manager pushes).

NemoChonk's image encoder: a picture's pixels -> the rows its image tokens carry. Pixtral - 30 layers, hidden
2048, 16 heads of 128, a 14-pixel patch, a 2 x 2 spatial merger (factor 28), a SwiGLU FFN of 6144, 2-D rotary
positions on the patch grid, a pre-mm-projector RMSNorm, the 2 x 2 channel-major patch merger, and a GELU-tanh
vision-language adapter 2048 -> 3072 into the text model's embedding - read from the model's published mmproj
GGUF, as published (F32 / BF16 only; a quantised tensor or a 4-D `patch_conv` is refused by name, never
requantised). The picture ABI is IMG1 (serve/img1.py). The hand-off to the Model is a stub seam (N1.1 does not
exist at this base). CPU tests on a synthetic tower; CUDA build; no card.

## What changed (9 files, +2883 lines; two commits)

| file | what it is |
| --- | --- |
| `models/nemochonk/vision/vit_shared.hpp` | **the shared file** - the ViT ops that are the same operation in both towers (see below). The integration joins N1.6 and gl1-5-vision over it. |
| `models/nemochonk/vision/pixtral.hpp` | the tower's API and geometry: `Geo` (the published defaults, `valid()`, `rows()`), the weights view (`Mat` / `Layer` / `Weights`, F32 or BF16), `DevWeights`, `Answer`, `Tower`. |
| `models/nemochonk/vision/pixtral.cpp` | the host backend - the correctness reference, and what the CPU tests run. One graph, one op order. Single-threaded on purpose (the reference / fallback; the card or the external vision process carries speed). |
| `models/nemochonk/vision/pixtral.cu` | the CUDA / HIP single source carrying the same graph over the device. One thread per (row, output) for the matmuls (bit-identical to pixtral.cpp), the two-pass softmax, the shared-tree rms norm that degenerates to the CPU's order at blockDim 1. The weights are the caller's (`dev_upload` / `dev_room`); the encode allocates only its own scratch (`room_for`) and gives it back. |
| `models/nemochonk/vision/mmproj.hpp` | the published mmproj's geometry and weights, read with maya's GGUF reader (`maya/artifact/gguf_reader.hpp`): the two naming schemes (llama.cpp's `clip.*` and the release's `nemochonk.vision_encoder.*`), the merge's three spellings, F32 / BF16 only. |
| `models/nemochonk/vision/img1.hpp` | IMG1's reader - serve/img1.py's blob ABI (magic, count, per-picture `start` / width / height / RGB888) and its limits transcribed; throws naming the picture and the field that failed. |
| `models/nemochonk/vision/model_handoff.hpp` | the seam N1.1's Model meets the tower at: `ModelPicture` / `ModelAnswer`, the `ModelVision` interface, and `TowerVision` - the stub hand-off the plan names. |
| `models/nemochonk/tests/vision_test.cpp` | the CPU test on a synthetic tower (159 checks). |
| `models/nemochonk/CMakeLists.txt` | the `nemochonk_vision` library (host backend always; `pixtral.cu` joins with a backend on, HIP naming its own language as the family's other `.cu` targets do) and `nemochonk_vision_test` (label `nemochonk`). |

Commits: `50168650c` (the tower, the readers, the seam, the test, the CMake) and `7ab892218` (the CUDA build's
stream-type fix - below). No path outside `models/nemochonk/` moves; `serve/qfn_engine.py` untouched; no runtime
dependency, no env knobs (the N0 / CFG-2 rule the family's jobs follow); errors are `std::runtime_error` naming
the key, the tensor or the side that failed.

## The shared file - what the integration joins (vision/vit_shared.hpp)

N1.6 (this job) and gl1-5-vision run in parallel on the same base, and both are patch-embed ViTs of the
SigLIP / Pixtral class. The ops that are literally the same operation in both - the same loop, the same
accumulation order, the same rounding - live in `vision/vit_shared.hpp`, parameterised by the geometry, and
neither tower restates them. gl1-5-vision was written without seeing this job, so its own copy of these ops (if
it has one) is a parallel transcription, not a conflict: joining them is a matter of deleting one copy and
pointing both towers here. The items, by section:

1. **the element ops** (every ViT block): `silu` (the SwiGLU gate), `gelu_tanh` / `gelu_exact` / `gelu_sel`
   (the projector's activation, by its flag).
2. **the norms** (pre-norm, per-block pre-norms): `rms_norm_row` - the sum of squares accumulated in double and
   the reciprocal taken once in f32 (the family's rule, op-order-identical to `moe.hpp`'s `rms_norm` and
   `mtp.hpp`'s `mtp_rms_norm`), so a row's result does not depend on the block size, the thread count or the
   backend.
3. **the 2-D rotary positions** (every block): `rope2d_freqs` (`freqs[j] = theta^(-2j / hd)`), `rope2d_table`
   (the cos / sin table over a picture's patch grid - the first `hd / 4` pairs of a head take the patch's row,
   the second the column), `apply_rope2d` (one patch's q / k row rotated in place). `hd` must be a multiple of 4
   for the split to be exact; `mmproj.hpp` checks it at load.
4. **the patch geometry** (embed + merger): `pack_patches` (RGB888 CHW -> the patch matrix, each patch's entries
   in (channel, kernel row, kernel column) order - the order a stride-ps convolution's weight rows are stored
   in, so the embedding is one matmul), `merge_unfold` (every merge x merge block -> one channel-major
   `(d, dr, dc)` row; `merge == 1` is the identity).
5. **the preprocessing** (Mistral's resize policy): `round_half_even`, `target_size` (the long side capped, the
   aspect kept, then each side ceil'd to a multiple of the factor), `build_area_axis` / `resize_area_f32` (the
   area / box average, the INTER_AREA zoom-in rule when magnifying), `normalize_chw` (the CLIP image mean / std
   step the first matmul reads).

**The one item the integration must confirm before joining:** section 5's resize *filter*. The area / box
average is Mistral's (Pixtral's image processor resizes that way, capped at the model's max side, then ceil'd to
the factor); another family's tower may resize with a Lanczos or a bilinear filter instead. That is a policy, not
an op - it is in the shared file because Pixtral and (believed) gl1-5, both CLIP-class, use it, but the
integration should check gl1-5's resize against `resize_area_f32` and split it out if they differ. Sections 1-4
are the same math in any tower of this class and join as-is. (The header's own "WHAT IS *NOT* HERE" note carries
this caveat too: the geometry / tensor names and the attention itself stay with each tower - the tile shape, the
K/V store and the rows dimension differ per family, and NemoChonk's trunk has no K/V store for the vision pass.)

The geometry the two towers share as facts (PLAN-nemochonk section 3, the vision row): 30 layers, patch 14,
merge 2 (factor 28), max side 1540, hidden 2048, 16 heads of 128, FFN 6144, projection 3072, rope theta 10000,
eps 1e-5, ~1.67 B params / ~3.34 GB BF16, a separate mmproj GGUF.

## The Model hand-off (vision/model_handoff.hpp)

N1.6 is the tower and its preprocessing; N1.1 is the family's Model, and it does not exist at this base
(`models/nemochonk` has kernels / loader / moe / mtp / ref / tests, no model). So the hand-off is a stub seam
written once, that both sides can be built against: the Model implements `ModelVision`, the tower's adapter
`TowerVision` satisfies it, and when N1.1 lands it calls the adapter instead of restating the graph. The tower
reads one picture and answers its rows; it does not know the prompt, the placeholder span, the tokenizer's image
/ break / end ids, the conversation's state, or where the rows go - those are the Model's (N1.1) and the
server's (N1.5, families/mistral5.py; serve/preprocess.py). The header names where the three token ids would be
read from so N1.1 does not have to guess, and the token count a picture carries is `Geo::rows()` after the
resize - `(height / factor) * (width / factor)`, no newline row (unlike the Hy4 / Qwen towers'
`(h / 32) * (w / 32 + 1)`).

## The plan's checks (all CPU-only; logs and build dirs under scratch/, gitignored)

Host: 40-core, under load from the other tenants throughout; the NVIDIA cards present but never touched - no GPU
test binary run, no engine binary built or run, no nvidia-smi. The CUDA build was compile-only; the HIP check was
`-fsyntax-only`. Scratch under `./scratch/` only (`scratch/build-cpu`, `scratch/build-cuda`); `TMPDIR` absolute
under `scratch/` per the reviews' fresh-build-dir lesson.

1. **CPU test on the synthetic tower** - `nemochonk_vision_test`, **159 checks, 0 fail**. The whole graph against
   an INDEPENDENT transcription of it (not another call into the library, which would prove nothing), the
   preprocessing against its own definition (the box average, the cap and the ceil, the taps summing to one), the
   patch pack and the merger's unfold against their index arithmetic, the rotary against the frequency formula,
   the norms against a naive f64 sum of squares, IMG1 against the blob serve/img1.py writes, the refusals
   (geometry, weights shapes, sides), and the Model seam. The synthetic tower is small on purpose (2 layers,
   hidden 16, 4 heads of 4, patch 2, merge 2, projection 8); it runs in F32 and BF16, and with merge 2 and with
   merge 1, so both tail branches and both weight types are covered. Build: `scratch/build-cpu` (Makefiles, gcc
   14), `-DMAYA_BUILD_TESTS=ON`.
2. **The full nemochonk CPU suite** - `ctest -L nemochonk`, **22 / 22 passed** (353.48 sec*proc), the vision test
   included (test #128, 0.13 s). The suite's two device tests (`nemochonk_dsa_device_test`,
   `nemochonk_mqa_device_test`) are compiled as C++ against the stub CUDA runtime
   (`models/nemochonk/tests/device/cuda_runtime.h`) and run host-side - they are not GPU test binaries and touch
   no card. No regression in the family's existing modules.
3. **CUDA build (sm_75)** - rc 0. `scratch/build-cuda` (Ninja), `-DMAYA_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (nvcc 13.1.115),
   `-DMAYA_NATIVE_EXPERTS=ON -DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` (the plan-named toolchain),
   the venv's cmake / ninja (the sanctioned build toolchain). `pixtral.cu` compiled through nvcc for sm_75;
   `libnemochonk_vision.a` and `nemochonk_vision_test` linked. Compile-only - no binary run, no card.
4. **HIP syntax check** - the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
   rc 0 - **"src/ 102 of 102, engines/qfn 82 of 82 HIP compiles clean for gfx1201", 0 FAIL**. The src count is
   the base's 101 plus this job's `vision/pixtral.cu` (the tool rglobs `models/` and compiles it with
   `-DNEMOCHONK_BACKEND_HIP=1 -I models`, force-including the hip_compat `cuda_runtime.h` shim, which provides
   every runtime name the file uses).

## The two bugs the checks caught (signal that the tests and builds earn their keep)

1. **A dangling buffer in the host backend's merger path** (`pixtral.cpp`), caught by the whole-graph check at
   ~1e12: `adapter_in` pointed into a `feat` vector declared *inside* the `merge > 1` branch, so it dangled the
   moment the branch ended and the adapter's matmuls read freed memory. The merge-1 path (no merger) was
   unaffected, which is why only the merge-2 runs diverged. Fixed by declaring `merged` and `feat` outside the
   branch (the comment at the fix names the cause). This is the bug the "independent transcription" check exists
   to find - a self-referential test would have missed it.
2. **A stream-type bug in the device source** (`pixtral.cu`), caught by the CUDA build: the `<<<grid, block,
   smem, stream>>>` launch's stream argument is `cudaStream_t` (`CUstream_st*`), but the API takes an opaque
   `void*` (the host header carries no `cuda_runtime.h`). nvcc treats `void*` -> `CUstream_st*` as a hard error
   (23 launch sites); the HIP check had not been run on it yet. Fixed the family's way - `mtp.cu` casts at each
   launch site - so `encode_device` takes one typed local and every launch passes it. No arithmetic changes; the
   launches, grids and op order are untouched. Re-verified both backends after the fix (CUDA sm_75 rc 0, HIP
   gfx1201 clean).

## Open questions (for the manager / the card job)

1. **The published mmproj's `patch_conv` shape.** `mmproj.hpp` reads `vision_encoder.patch_conv.weight` as the
   2-D `[3 * patch * patch, n_embd]` form (one row per output, the row's entries in (channel, kernel row, kernel
   column) order - the order `pack_patches` produces). A 4-D `[patch, patch, 3, n_embd]` file is refused by name,
   with a message saying so. The real file's shape is owed a check before N1.6 lands on a card (the refusal is
   the safe default, but the accepted form should be confirmed against the published bytes).
2. **Two non-standard clip keys.** `clip.vision.projection_dim` and `clip.vision.spatial_merge_size` are not the
   standard llama.cpp clip keys; the reader also tries the release's `nemochonk.vision_encoder.*` spellings and
   `clip.vision.projector.scale_factor` as a third spelling of the merge (the tree's own
   `tools/vision/inkling2v_patch.py` records it as the key another converter writes for the same fact). Confirm
   against the real file which keys it carries, so the geometry read is not silently defaulting.
3. **Provenance of the fact reference.** This job's tensor names, hyperparameters and op order were cross-checked
   against a dangling external commit, `d4513eb61` ("nemochonk: add Pixtral vision tower (mmproj, CPU ref,
   on-demand GPU, serve wiring)", author Peasant Smith) - verified NOT an ancestor of HEAD and on no branch, with
   a different layout (`src/nemochonk/...`, `serve/nemochonk_vision.py`). Its files were extracted to
   `scratch/ref/` (gitignored) and used as a FACTS reference only (the tensor names, the hparams, the op order);
   every line of shipped code here is written from scratch against the plan and the tree's own house patterns.
   The manager may want the provenance of that commit settled before the integration relies on any of its
   specifics.
4. **The CPU backend is single-threaded on purpose.** `pixtral.cpp` is the correctness reference and the fallback,
   not the production path: the tower's speed is the card's (`pixtral.cu`) or the external vision process's
   (D-012), and a parallel CPU path would be a second arithmetic to keep in step for no gate. If a CPU-lane
   vision path is ever wanted, it is N0.8's tiering question, not this job's.

## GPU work owed to the manager (no card here)

- **A device parity test**: run `encode_device` (pixtral.cu) against `Tower::encode_chw` (pixtral.cpp) on the
  same synthetic tower and the same picture, at the family's bars (the matmuls are bit-identical by construction;
  the rms norm's shared-tree reduction matches the CPU's sequential order at blockDim 1, and the family's bars -
  1e-5 f32, the NC BAR's 1.5e-2 - absorb the rest, as they do for gdp.cu's and mtp.cu's norms). The device source
  compiles under both backends; it has not been run.
- **A real-mmproj encode**: open the published mmproj with `mmproj_open`, load a `Tower`, encode a real picture,
  and check the rows against the reference (llama.cpp tools/mtmd or a Pixtral forward) - which also settles open
  questions 1 and 2 against the real bytes.
- **The external vision process's half** (D-012): the tower answers rows; splicing them into the prompt at each
  picture's IMG1 `start`, or answering an SVE1 embeddings file plus the token count, is the server's / the Model's
  (N1.1 / N1.5), not this job's.

## Rules compliance

No GPU work (no CUDA / HIP test binary run, no engine built or run, no nvidia-smi; the CUDA build was
compile-only, the HIP check `-fsyntax-only`); relative paths only for the tree (the build inputs - the nvcc, the
ROCm syntax toolchain, the venv's cmake / ninja, the llama.cpp toolchain - are the brief's own sanctioned
commands); scratch under `./scratch/` only; no `cd`, no `git stash`, no `pkill -f` / `pgrep -f`; no sub-agents;
no questions asked; `git add` named files (never `-A`); no Co-Authored-By / Claude-Session / Assisted-by lines;
commits on the local branch, not pushed. `serve/qfn_engine.py` untouched (it was never a target of this job).