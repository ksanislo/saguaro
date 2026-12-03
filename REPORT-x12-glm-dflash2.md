# REPORT - X12: GLM DFlash2 drafter - can it run, and on which cards

Plan: `PLAN-x12-glm-dflash2.md`. Branch `saguaro/q1-x12-glm-dflash2` off `saguaro/dev`. No GPU was used:
no CUDA/HIP binary, no engine, no nvidia-smi. GPU code was only read, never built or run; everything here is a
read of the tree plus Python/docs, CPU-tested.

## What the plan asked, and what I found

The DFlash2 drafter for GLM-5.3-Flash is **already in our tree** and already selectable - it is not a new feature to
port. The work was to (a) find it and explain the `sm_80+` claim, (b) make it *selectable in a config* on the cards
upstream hides it behind a default-OFF `SAGUARO_*` switch, and (c) write the card test. No download.

### (a) Where the DFlash2 path lives, and why "sm_80+"

- **The drafter + its decode:** `src/core/glm_dflash.cu` (+ `include/maya/core/glm_dflash.hpp`) - the block drafter
  forward (conv-attention + grouped conv FFN + a low-rank candidate selector and greedy walk), its K/V ring, its
  head/selector GEMVs and the `SAGUARO_GLM_DFLASH_*` debug knobs. Driven from `src/core/glm_model.cu`:
  `dflash_on_ = fast_mode_ && !dflash_path_.empty()` (glm_model.cu:4179); the file is read from
  `SAGUARO_GLM_DFLASH` (glm_model.cu:1843, 2259).
- **How a config selects it:** the GLM engine flag `--dflash GGUF` -> `set_env("SAGUARO_GLM_DFLASH", ...)`
  (src/program/generate.cpp:1124, parsed at :5645). The dashboard/Models page offers it (`serve/models.py`
  `dflash_file()` / `choices()`, set/cleared in `apply`), and `saguaro.py` carries it through setup and
  `--speed-calibration` (`tools/calibrate_draft.py`, the existing DFlash2-vs-MTP A/B).
- **The INFO counter that proves it ran:** the engine's start INFO line prints `mtp=%d dflash=%d`
  (src/program/generate.cpp:1168/1176), `dflash=1` being `model.dflash_ready()`; per request the `DONE` line carries
  drafts accepted/offered, which the server surfaces as the Monitor's Speculation and the request's draft counters.

**Why "sm_80+" - and the honest answer:** it is a *measurement/perf* claim, not a hard floor. The drafter's GEMVs set
`MvJob::approx = true` (they are proposals, so float-order differences are allowed); in `mv()` the multi-column
approx jobs of Q4_K/Q8_0 with >= 5 columns go to the **int8 tensor-core** kernels `mvc_mma_q4_K` / `mvc_mma_q8_0`,
which are compiled **only** under `#if __CUDA_ARCH__ >= 800 && !MAYA_USE_HIP` (glm_fast.cu:1675, 1760) and launched
only when `mma_arch()` is true, and `mma_arch()` is `compute capability major >= 8` and `false` on HIP
(glm_fast.cu:1920). Upstream timed drafting on those kernels, so it says "sm_80+".

That is the *fast* path, not the *only* path. Below sm_80 and on HIP the `approx` jobs simply fall through to the
ordinary column/tiled GEMVs - `mvc_kernel_t` ("any device; bit for bit the single-column kernel's sums", glm_fast.cu
1853) and the one-column kernels, plus `mv_rdna` on HIP - because the `mma` block is guarded by `if (tiled &&
mma_arch())` (glm_fast.cu:5738). There is **no compute-capability gate on the drafter itself**: `dflash_on_` needs only
the GLM fast path, which the engine supports from compute capability 6.0 up (src/core/device.cu:125; `__dp4a` is
emulated for sm_60 in `include/maya/kernels/dp4a.hpp`). So:

- **sm_75 (Turing) / sm_70 (Volta) / sm_61 (Pascal, P40):** runs - drafting on the **dp4a** GEMVs instead of the
  tensor cores. Whether that is faster than the MTP block (or, on one GPU, faster than not drafting) is the open
  question the card test answers per card.
- **HIP RDNA4 (gfx12xx):** runs - `mma_arch()`/`mma_ok()` return false so the (CUDA-only) mma kernels are never
  launched; the GEMVs take `mv_rdna` / the tiled `mvc_kernel_t`; the drafter's own kernels (rms/conv/attn/topk/walk)
  are plain CUDA compiled through `hip_compat` (the warp reductions already carry `__gfx906__` special cases).
- **Metal:** untouched - it has its own separate path (`src/metal/glm_metal_dflash.cpp`, tested by
  `cmake/metal_backend.cmake`'s `metal_dflash_gen` / `metal_model_big_dflash`), where `saguaro.py` says both MTP and
  DFlash2 are exact and the choice is the user's. The switch below is a setup-time offer gate and does not change the
  Metal path or any `.cu`/`.m` kernel.

## What changed

Behind one switch, default OFF; the OFF path is **bit-identical** to before (both forced-`mtp` returns still fire).

1. **`SAGUARO_GLM_DFLASH_TEST` (default OFF) makes DFlash2 selectable in a config on the hidden cards.**
   `saguaro.py` `choose_draft()` used to return `"mtp"` without asking on (a) any NVIDIA card whose min arch `< 80`
   and (b) any HIP card that is not a Ryzen-AI-Max APU - that is literally where "sm_80+ only" lived. New helper
   `dflash_test_allowed()` reads `SAGUARO_GLM_DFLASH_TEST`; when set (not empty, not `0`) it lifts those two returns
   so the setup *offers* DFlash2 there and a hand config / `--speed-calibration` can pick it. It only unlocks the
   *offer*: a `--yes` setup still defaults to MTP unless `--draft dflash2` names it, so nothing changes for anyone who
   leaves it unset. (The engine already accepted `--dflash` on any card; this removes the *setup's* refusal so the
   manager's card test can use it on a P40 / Turing / RDNA4 box.) Documented as a row in `docs/SETTINGS.md` (keeps
   `tools/test_settings_doc.py` green - I did not run that module; the row satisfies its `getenv`-must-be-documented
   scan).
2. **The card test** `tools/card_tests/dflash_vs_mtp.py` (solo, code + chat, DFlash2 vs MTP). It runs **one** GLM
   config twice on one port as a test copy (`cardrun.py`: own log + session folder, no api_key, `SAGUARO_TEST_EXE`'s
   build when given) and asks each run a short **code** question and a short **chat** question greedily:
   - `mtp`    = the config with `--dflash` dropped (the engine's MTP block; on one card, *no drafting*, which is what
     the engine does with the MTP block there - the same baseline rule `--speed-calibration` uses).
   - `dflash2`= the same config with `--dflash <drafter>`.

   It reads the proof back out of the **engine's own log**: the `INFO ... mtp= dflash=` line (which drafter is live)
   and the `DONE` lines' drafts accepted/offered and decode time. **PASS**: the DFlash2 run loaded the drafter
   (`dflash=1`) and actually drafted (`drafts_offered>0`, `drafts_accepted>0`) and answered both questions to a
   natural stop; the MTP run shows `dflash=0` (so `--dflash` is what turned drafting on); and the two runs' answers
   match (a drafter only proposes and the model verifies, so DFlash2 must give the baseline's exact tokens). The
   per-run tokens/s, the drafts kept, the answer-equality and the speed delta ride along as the evidence and are
   **never required to be a win** - this check proves the drafter *runs and is lossless* on a card it was never
   offered on; whether it *wins* is the number the manager reads off the line. `--drafter` names the GGUF already on
   the box (**no download**); `--out` keeps each run's folder.
3. **P40 is first class (plan):** `dflash_vs_mtp.py` is arch-agnostic and the switch lifts the Pascal refusal, so the
   same solo check covers the P40 wherever GLM-5.3-Flash fits. Any P40 result that breaks even here but would likely
   win elsewhere belongs in `logs/strata/FUTURE-IMPROVEMENTS.md` under "may win on other cards" - see Open questions
   (that file/dir does not exist in this tree).

## Files

- `saguaro.py` - `dflash_test_allowed()` + the two `not allow` guards in `choose_draft()`.
- `docs/SETTINGS.md` - the `SAGUARO_GLM_DFLASH_TEST` row.
- `tools/card_tests/dflash_vs_mtp.py` - the new card test (pure helpers + live `main`).
- `tools/card_tests/test_card_checks.py` - `DflashVsMtp` CPU tests; the tool added to the shared `--help`, the
  "every tool wants a config + port" and the compile lists.
- `tools/test_maya_models.py` - `DraftChoice` tests for the switch (default-off, forced-off, asked-when-on on cuda
  and hip).

No `.cu` / `.cuh` / `.cpp` / `.hpp` / `.m` was touched, so `cmake/metal_backend.cmake` and the Metal drafter are
unchanged, and the HIP build compiles exactly the sources it already did.

## Tests run and results (CPU only, one module at a time, no GPU)

- `tools/test_maya_models.py` - **62 OK** (DraftChoice: 9 existing + 4 new for the switch). Confirms the default-OFF
  path still forces MTP below sm_80 and on HIP (bit-identical), and that the switch makes those cards ask.
- `tools/card_tests/test_card_checks.py` - **57 OK** (the card checks' CPU suite + the new `DflashVsMtp`). Pins
  `drop_flag`/`variant_args`/`baseline_label`/`max_context_of`/`parse_facts`/`tok_s`/`compare` against recorded
  `INFO`/`DONE` snippets (pass, plus each FAIL: drafter never loaded; loaded but never proposed; proposals never kept;
  baseline kept the drafter; answers differ; side unfinished), and the new tool's `--help` + compile.
- `tools/check_hip_compat.py` - **exit 0** ("every CUDA name ... has a mapping, no inline PTX, no void* arithmetic").
  My diff adds no CUDA/HIP source; the check scans C/C++ only (the lone `SyntaxWarning` is the checker reacting to a
  pre-existing C++ source line, not to these files).

Nothing that touches a GPU was run.

## GPU tests left to the manager

1. **`tools/card_tests/dflash_vs_mtp.py`** - the main one, solo on each card the model fits, especially the ones
   upstream never offered DFlash2 on: **Tesla P40 (sm_61)**, a **Turing** card (sm_75), a **Volta V100** (sm_70), and
   an **RDNA4** GPU (gfx12xx). On each: place a DFlash2 GGUF on the box, `export SAGUARO_GLM_DFLASH_TEST=1`, point the
   test at it:
   `SAGUARO_TEST_EXE=<build-dir> ./tools/card_tests/dflash_vs_mtp.py CONFIG --port 8091 --drafter DFLASH.gguf`
   Read the one PASS/FAIL line for `dflash=1` + drafts kept + the two tokens/s and the delta. Also worth an A/B of the
   drafter's head GEMV (`SAGUARO_GLM_DFLASH_HEAD_MMA=0/1`) and the attention path (`SAGUARO_GLM_DFLASH_ATTN=0` to
   force the single-pass kernel) on the lower cards.
2. The existing **`glm_dflash_test`** target (CMakeLists.txt:794) - the drafter vs a CPU float forward of the same
   GGUF on the card (needs the drafter GGUF; sm_80+ historically) - to confirm numerical agreement where it builds.
3. Optional cross-check with `--speed-calibration` (the sustained decode A/B) once a config is set to draft with
   DFlash2 on a given card.

## Open questions

- **`docs/PERF-LEDGER.md` and `logs/strata/FUTURE-IMPROVEMENTS.md` do not exist in this tree** (checked the working
  tree and git history). The plan tells me to read the ledger for what was tried and to file a break-even-but-wins-
  elsewhere result under "may win on other cards" in the latter. With no GPU here there are no numbers to file; I did
  not invent the files. When the manager has a P40/RDNA4 result that breaks even here, that file/dir needs creating
  (or the ledger located) to hold it.
- **Long-context attention on the low cards.** The drafter's single-pass `attn_kernel` opts into 96 KB of dynamic
  shared memory (glm_dflash.cu:1302); the **split** attention (default, `attn_split_kernel`) uses only static shared
  memory, but it engages only when `(n_head/n_kv) * block <= 32`. If the published drafter's head group is > 2, a
  long-context solo draft would fall to the big-smem kernel, whose 96 KB opt-in exceeds the per-block shared-memory
  cap on sm_6x/sm_7x - a possible launch failure on a P40/Turing at large contexts (short solo prompts stay under
  48 KB and are unaffected). This is **pre-existing** (not introduced here); `dflash_vs_mtp.py`'s short prompts and
  `SAGUARO_GLM_DFLASH_ATTN=0` are how the card test would surface it. Fixing the engine kernels is out of scope for
  this plan.
- **Does drafting below sm_80 ever win?** The switch makes it selectable and the test measures it; I have no off-card
  number. Expect the dp4a drafting to trail the tensor-core drafting upstream measured, so on a 4x T4 the answer is
  plausibly "runs, lossless, not faster" - which is a legitimate, exact result for the ledger.
- The `SAGUARO_GLM_DFLASH_TEST` switch lifts the *setup offer* only. A running config can already be flipped to
  DFlash2 on the Models page when a drafter file is present (that path is arch-independent); the engine never gated
  the drafter by arch. So no change was needed on the serve/engine side.
