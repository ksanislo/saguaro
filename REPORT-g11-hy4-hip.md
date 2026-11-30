# G11 - Hy4-Flash on AMD (HIP) (Saguaro 1.2.5)

Make `saguaro-hy4` build and be offered for HIP like DeepSeek's and MiniMax's engines. Plan: `PLAN-g11-hy4-hip.md`,
audit: `ref/REPORT-a1-engine-parity.md` (Hy4's HIP cell: "not offered on AMD" - README.md:67, saguaro.py's gating).
No server started, no GPU touched; the RX 9070 XT (gfx1201) run is the manager's card test (list below).

## What was already here (the audit's CMakeLists / kernels items, with evidence)

The audit read the offer, not the build: this branch already carries upstream's Hy4-on-AMD engine work (merged in the
v1.1.6x-v1.1.7x intake), so of the audit's three sites only two needed changes:

- CMakeLists: `maya-hy4` is already built under `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)`
  (CMakeLists.txt:816, nested in the engine block open at :789 which HIP always takes), with the hipBLASLt block
  for `src/hy4/ds4/ds4_lt.cu` (:822-825) and `DS4_IQ_MIN_FORMS` (:831) - upstream `a932679b1` (amd-1169) and
  `009062897` are ancestors of this branch. **No CMakeLists change was needed** (verified by configuring and
  building, and by the HIP syntax check below, whose `src/hy4/` variant `tools/hip_syntax_check.py:44` already
  mirrors the target's flags).
- The kernels' HIP paths were largely in: `MAYA_USE_HIP` guards in `hy4_kernels.cu` (RDNA WMMA attention via
  `include/maya/kernels/rdna_wmma.hpp`, `attn_wmma_on()` gating gfx11 by default / gfx12 by `HY4_ATTN_WMMA=1`,
  :2769-2788), the hipBLASLt prompt GEMMs (`hy4_model.cu:4645-4649` `HY4_LT`), the AMD TP sum path and the gfx1100
  read-ahead default. What the tree lacked - and the plan named - was the vision tower's FP16 fallback for cards
  without BF16 matrix math (upstream #1153, `TAKE-OPT-IN` per `docs/triage/TRIAGE-upstream-prs-20261124.md:63`,
  never taken here).
- The offer was: `NO_ENGINE["hip"]["hy4"]` (old saguaro.py:782) and the README / AMD_SAGUARO lines.

## What changed

1. `src/hy4/hy4_vision.cu` (b3cae4191, 32bb24f80): the FP16 vision path (BF16 operands -> FP16 in place, 65504
   clamp) no longer compiles out under `MAYA_USE_HIP`: the kernel, the GEMM branch and the `w16` staging are
   both-backends now; `load()` picks the type - `HY4_VISION_F16` (this tree's name, the T4 layout writes it) or
   upstream's `HY4_VISION_FP16` forces it either way, and with neither set the HIP build turns it on by itself on
   gfx906 / gfx10xx, where hipBLAS has no BF16 GemmEx (gfx1100 / gfx1151 / gfx1201 and BF16 CDNA keep BF16) -
   #1153's final scoping (a7d013c8a). CUDA behaviour and bits unchanged (still env-only, no auto). Added
   `#include <cuda_fp16.h>`: CUDA's `cuda_bf16.h` pulls it in by itself, `include/maya/hip_compat/cuda_bf16.h`
   does not, so the HIP compile of `to16` failed on `__float2half_rn` until the same line #1153 added fixed it.
   `docs/HY4-FLASH.md`: the switch paragraph (both names, the AMD auto) and the AMD bullet (offered now, card
   run pending, per-card FP16 rule).
   *Re-anchored after the round-3 merge (a4d60e99d, review round-4 nit 1): this item describes the pre-merge
   shape. At HEAD the merge takes upstream's own #1153 whole - `HY4_VISION_F16` is CUDA-only again
   (hy4_vision.cu:441-445), the HIP side runs upstream's `fp16` staging, the auto scopes at hy4_vision.cu:454-457,
   and the pinned "GEMMs on FP16 tensor cores" print covers the fp16 path too (hy4_vision.cu:464-465). The card
   test pins those strings and the gfx906/gfx10xx scoping, none of which the merge changed; FIX-REPORT.md
   (round-3 section) carries the resolution site by site.*
2. Offer on AMD (7aa5cdd77):
   - `saguaro.py`: hy4 out of `NO_ENGINE["hip"]` (:781, now an empty hip list with the reason noted); the check_pc
     hint for hy4 says "or AMD GPUs (--backend hip)"; `family_fit`'s four-equal-16-GB recommendation is NVIDIA-only
     (:8917, the measured layout is the T4s' - four equal AMD cards keep the GLM line until a card run); the model
     row says the engine builds for AMD and has not run on a card yet.
   - `tools/hy4_fit.py`: `is_amd()` (arch `"gfx..."` is a name, not a CC number - `int(arch)` used to raise);
     AMD cards pass the MIN_CC filter and always take the plain layout (engine's own `--tp auto`, 32K context, no
     `HY4_HOT`/`HY4_VISION_F16` env, `measured` False); the T4 layout stays NVIDIA-only.
   - `serve/model_pull.py`: the Models page's AMD fit line for hy4: builds for HIP, offered, not run on a card.
   - README.md:67 AMD cell now "the engine compiles for HIP (gfx1201 checked); it has not run on an AMD GPU yet"
     (the DS4/MM3 wording), :72 recommends the four-card layout on NVIDIA cards and notes AMD offered-unmeasured,
     :334 folds Hy4 into the compile-for-HIP-not-run sentence; `docs/AMD_SAGUARO.md`'s table row says the setup
     offers it with the engine's own split and the per-card vision rule.
   - Test pins follow: `tools/test_setup_amd.py` (nothing marked off on AMD anymore; picking hy4 does not stop; four
     equal rx9070 keep `glm`, four T4s still `hy4`; `family_unavailable("hy4","hip")` None on Linux, "Linux only" on
     Windows; the plain-refusal test moves to the Windows shape), `tools/test_setup_hy4.py` (new
     `test_amd_cards_are_offered_plain`; the refuses-first test keeps Windows only),
     `serve/test_new_engines_ui.py` (the rx9070 XT catalog line asserts the offered-not-run note + the Inkling note).

## Files

`src/hy4/hy4_vision.cu`, `saguaro.py`, `tools/hy4_fit.py`, `serve/model_pull.py`, `README.md`,
`docs/AMD_SAGUARO.md`, `docs/HY4-FLASH.md`, `tools/test_setup_amd.py`, `tools/test_setup_hy4.py`,
`serve/test_new_engines_ui.py`. Not touched: `serve/qfn_engine.py` and `engines/qfn/` (nothing under
`engines/qfn/serve/server.py` changed, so no extractor run), `src/hy4/hy4_model.cu`, `src/hy4/hy4_kernels.cu`.

## Build, checks and tests (all one at a time; no servers, no GPUs)

- Build: `cmake -S . -B scratch/build-g11-hy4 -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON
  -DMAYA_GGML_DIR=../maya/third_party/llama.cpp` (the pinned ggml, commit 3cf03257f as VERSION.txt), then
  `ninja -C scratch/build-g11-hy4 saguaro-hy4 hy4_plan_test hy4_populate_test hy4_ring_test hy4_kernels_test
  hy4_experts_test -j 16` - **built, rc 0**; the binary carries `HY4_VISION_F16` and `HY4_VISION_FP16`. Warnings
  are the pre-existing nvcc ones (unused `ffe` / the RDNA-only `kWR`/`kWDS`/`kIx*`/`pooled4` in
  `hy4_kernels.cu` on the CUDA pass, `mm3_os.hpp` volatile compound assignment) - none from the changed files.
- HIP syntax check (gfx1201): `tools/hip_syntax_check.py --rocm ../saguaro-q1-g3-hy4-elastic/scratch/rocm --ggml
  ../saguaro-q1-g3-hy4-elastic/scratch/ggml src/hy4/{hy4_vision,hy4_model,hy4_kernels}.cu src/hy4/{hy4_main,hy4_tp,hy4_lane}.cpp
  src/hy4/ds4/{ds4_iq.cu,ds4_lt.cu}` - **8 of 8 HIP compiles clean for gfx1201** (the one FAIL it caught - the
  missing `cuda_fp16.h` include - is commit 32bb24f80). The G3 worktree's ROCm clang copy is this box's only
  HIP compiler; this worktree's `scratch/` has no own copy.
- `tools/check_hip_compat.py`: every CUDA name and header the HIP build compiles is mapped, no inline PTX;
  `tools/test_hip_compat` - **Ran 5 tests OK**.
- Unit tests: `hy4_plan_test: ok`, `hy4_populate_test: ok`, `hy4_ring_test: ok`, `hy4_kernels_test` and
  `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=`: "no GPU, skipped", rc 0.
- Python (venv): `tools.test_setup_hy4` **34 OK** (incl. the new AMD-layout pin), `tools.test_hy4_pack_gguf`
  **24 OK**, `tools.test_setup_amd` **35 OK**, `serve.test_new_engines_ui` **38 OK**,
  `tools.test_docs_new_engines` **7 OK**, `serve.test_server` **197 OK**.

## What the RX 9070 XT (gfx1201) card test must check

1. Build + load: `--backend hip` setup of `hy4-flash-maya-s` writes the plain layout (`--tp auto`, `--chunk auto`,
   32K context, no `HY4_HOT`/`HY4_VISION_F16` env); the engine loads on gfx1201 with the ROCm-7 hipBLASLt picks
   (`HY4_LT` default on; `lt-picks.txt` written into the pack at the measuring start). Batch 8's OOM fix rides this
   check: the start now prints each GPU it opens ("GPU0 opened: <name>, <arch>, <total> GB total, <free> GB free" -
   it must name the 9070 XT, not the Raphael iGPU), and hipBLASLt's handle + workspace are reserved before the plan
   sizes VRAM (a "hipBLASLt unavailable on device N" line must come at that point, never 9 s into the load).
2. Answers: the same greedy prompts as the T4 configs - the RDNA WMMA attention is gfx11-gated by default on HIP,
   so the 9070 XT runs `attn_kernel`/`attn2_kernel` unless `HY4_ATTN_WMMA=1`; compare both (the last bits may
   differ between the paths, per the env's note) and check the token stream is coherent either way.
3. Pictures: the vision tower on BF16 hipBLAS GEMMs (gfx1201 has matrix BF16, so no FP16 fallback expected - the
   start must NOT print the "GEMMs on FP16 tensor cores" line; with `HY4_VISION_FP16=1` it must, and the same
   picture must still describe right); `--vision off` round as the text-only control.
4. Engram / n-gram table: the 63.4 GB shared table reads over HIP (`HY4_EG_POPULATE` default path), SSD cold and
   warm; the CPU lane (AVX1 rows here) plus `HY4_Q4X` behaviour on this CPU.
5. TP: `--tp 2` (if a second card is around) or the `--tp 1` layer path - the peer copies (`hipMemcpyPeerAsync`)
   and the AMD TP sum path; on the single 9070 XT the plain `--tp auto` must stay one device.
6. Serve parity as shipped on this branch: READY `stop keepread` (G2's word; G5's `pause` is not in this tree -
   hy4_main.cpp:963), a STOP mid-read keeps the conversation at the chunk and the re-send reuses it, saved
   conversation round-trip with `HY4_SLOT_DIR`.
7. Memory honesty: no G3/G4 elasticity in this tree - the plan charges the whole 32K context up front; the start's
   VRAM INFO and `--reserve-gb` behaviour on the 16 GB card (the expert fill must not overcommit).
8. Before anyone believes Hy4 pictures on an RDNA 2 PC (review finding 4): one vision run on gfx1030 - it is a
   supported HIP arch and the only real card where the FP16 vision auto turns the new path on
   (`hy4_vision.cu:455-456` matches gfx906/gfx10xx post-merge - was :392 before a4d60e99d - the 9070 XT keeps
   BF16); if hipBLAS `GemmEx` with 16F operands / 32F output is not supported there the tower stops at the `VB`
   check with no third fallback.
9. A gfx908 box (CDNA 1, MI100 - a supported HIP arch in `HIP_ARCHS_WAVE64`, saguaro.py:127, and a measured card row
   of this repo's at README.md:128/:206) is a second gfx1030-style GemmEx question for the vision tower (round-2
   finding 3): #1153's auto at `hy4_vision.cu:455-456` (post-merge; :392 before a4d60e99d) is scoped
   gfx906/gfx10xx, so a gfx908 tower keeps the BF16
   `GemmEx` and its support there is open Q1's unproven point - if anyone has one, the same item-8 vision run answers
   it, and the same `VB` stop is the failure mode.

## Open questions

1. hipBLAS BF16 GemmEx on gfx1201: #1153's scoping implies RDNA 3/4 have it, but no ROCm here proved the call
   succeeds at runtime - the card test's picture check is the first evidence; a `CUBLAS_STATUS_NOT_SUPPORTED`
   there means widening the FP16 auto to RDNA too (one `need` clause).
2. gfx1201 attention: WMMA path measured on gfx11 only (the `HY4_ATTN_WMMA=1` opt-in was "not measured there"
   upstream and still is) - worth one measured A/B on the card.
3. Four equal 16 GB AMD cards: deliberately NOT recommended and NOT given the `--tp 4` layout until the engine has
   run on a card; revisit the recommendation (and `hy4_fit` measured rows for AMD) after the card test.
4. The APU story (Strix Halo unified memory) upstream carries for Hy4-on-AMD is out of this plan's scope; the
   plain layout may over-ask VRAM on gfx1151 until that port lands - the setup's `fits` check is the VRAM-only one.
5. `--parallel` / multi-conversation on AMD is untouched (Hy4 is one-conversation on every backend).
