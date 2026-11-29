# G11 fix reports (local agent) - round 1 (review round 1 + the manager's FIX-FIRST) and round 2 (review round 2)

## Round 2 (REVIEW-RESULT.md, MERGE-WITH-NITS) - finding -> fix

The review opens with its FIX-FIRST already closed (its line 1: the code side in 797b0f838, re-verified in the review;
the mortar rerun stays the manager's - no AMD card on this box). Round 2 therefore starts with no blocking finding;
the four listed items, in the review's order:

1. **NIT** (src/hy4/hy4_model.cu:1995 - the HIP branch's `pr.name != nullptr` on a `char name[256]`: the address of
   an array is never null, so the test was always true) - **FIXED (4d9dd5ccf)**: the HIP branch now uses the CUDA
   branch's `pr.name[0] != '\0'` (both spellings at :1995/:2000), exactly the form the review names. The behaviour
   was already right as written (the `have &&` short-circuit was the guard that mattered, and a properties read that
   failed printed "GPU"); after the fix a read that *succeeds with an empty name* prints "GPU" in both branches too.
2. **INFO** (the "GPU opened" line prints on CUDA starts too, hy4_model.cu:1983-2004) - **NOT CHANGED, as read**:
   it is the card's own ask (CARD-RESULT-batch8.md:15, "Print the device name + free VRAM at the start") - one
   `fprintf(stderr)` + `fflush`, nothing on the READY/GEN stdout, no `serve/server.py` parsing, the CUDA compute path
   byte-identical apart from the log line. The review logs it as asked-for, not as a defect; left as-is.
3. **INFO** (card-test scope - gfx908 keeps the BF16 vision `GemmEx`, outside the FP16 auto at hy4_vision.cu:392) -
   **FIXED as card-test item 9 (3753d5b9c)**: `REPORT-g11-hy4-hip.md:113-117` carries the review's line - a gfx908
   box (CDNA 1 / MI100, a supported HIP arch at saguaro.py:127, a measured card row of this repo's at README.md:128/
   :206) is a second gfx1030-style GemmEx question for the tower, with the `VB` stop named as the failure mode. No
   code change: the other half of the review's option ("one `need` clause") would move gfx908 to FP16 on an arch
   whose GemmEx behaviour is exactly what open Q1 says nobody has proved, and the scoping is inherited verbatim from
   #1153 - the card list is the safe half on a box without the card.
4. **INFO** (test coverage - nothing automated reaches `ds4_lt::prepare` or the GPU-opened line; only the CUDA stub
   build, the gfx1201 syntax compiles and the no-GPU unit tests run here) - **NOT CHANGED, not fixable here**: no
   AMD GPU and no ROCm runtime on this box, so the mortar rerun (the same box that caught the OOM) is their first
   real run; the report's card-test items 1 and 8-9 pin what that log must show.

### Round 2 runs (the plan's modules, one at a time; no servers, no GPUs)

- `ninja -C scratch/build-g11-hy4 saguaro-hy4` - recompiled `hy4_model.cu` and linked clean (the pre-existing nvcc
  warnings only).
- HIP syntax check gfx1201, the changed file: `tools/hip_syntax_check.py --rocm ../toolchains/rocm-7.1-syntax
  --ggml ../toolchains/llama.cpp-3cf03257 src/hy4/hy4_model.cu` -> **1 of 1 clean**.
- `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`; `hy4_kernels_test` and `hy4_experts_test` under
  `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0 (the five test targets were ninja-up to date: their objects were
  already current against the rebuilt tree).
- `serve.test_server` - Ran 197 tests, OK.
- House: `serve/qfn_engine.py` / `engines/qfn/` untouched (nothing to extract), the two round-2 commits carry no
  Co-Authored-By / Claude-Session / Assisted-by lines, relative paths only.

## Round 1 - REVIEW-RESULT.md (5c568daf5) + the manager's FIX-FIRST (CARD-RESULT-batch8.md)

One commit per finding, in the review's order; the manager's card result first. House: `serve/qfn_engine.py` and
`engines/qfn/` untouched (nothing extracted); tests only the plan's modules, one at a time; no Co-Authored-By /
Claude-Session / Assisted-by lines.

## FIX-FIRST (manager, card batch 8) - the HIP load dies with a hipBLASLt OOM 9 s into the load - FIXED (797b0f838)

Read as far as this box can without the card. The line the card chased: the engine's first hipBLASLt call is
`hipblasLtCreate`, made lazily in `src/hy4/ds4/ds4_lt.cu`'s `run()` at the prompt path's first product - and
`saguaro-hy4` runs a prompt chunk at the load itself (the warm-up, hy4_model.cu:9539): weights read, the VRAM plan
filled the card down to the 0.5 GB reserve, and *then* hipBLASLt tried to allocate its handle's internals + the
64 MB workspace on a card the plan had just filled. The library printed its internal
`Hip error: 'out of memory'(2) at .../hipblaslt.cpp:147` and the start died before any placement line. The card's
own order of suspicion, item by item:

1. *which HIP device did the engine open* - not decidable on a CUDA-only box; what can be said is that the
   server's side is the same one QFN/GLM/Inkling run by on mortar (`serve/server.py:3119` child_env: the config's
   `"gpu"` goes out as `HIP_VISIBLE_DEVICES`), and the engine opens exactly those indices. Now visible in the log
   instead of guessable: the engine prints each GPU it opens at the device init, as the other engines do (card's
   "Print the device name + free VRAM at the start") - `saguaro hy4: GPU0 opened: <name>, gfx1201, 16.0 GB
   total, 15.3 GB free`. If a rerun ever names the Raphael iGPU there, device selection is the remaining fault
   and the line says so in one look.
2. *the hipBLASLt handle/workspace after the plan* - this is the fix: `ds4_lt::prepare(dev)` (the `!d.tried`
   block extracted from `run()`, so a device is still set up at most once) is called at the engine's device init
   in `plan()`'s GPU loop, **before** the `cudaMemGetInfo` reading the plan sizes itself on - the reservation now
   lands first and the plan sees the card with it gone, instead of the first product paying for it at second 9. A
   device that cannot host hipBLASLt says so once at the same point ("hipBLASLt unavailable on device N - hipBLAS
   instead", the fallback path unchanged) rather than nine seconds into a load it kills.
3. *the RAM path for a model bigger than RAM* - nothing to change found from here: the expert reads never reached
   the failure (the card's "nothing printed yet" predates the placement); the rerun's log now opens with the
   per-GPU line, and the load's own INFO lines follow as before.

`prepare()` is a no-op stub without hipBLASLt (CUDA, and HIP without `MAYA_HIPBLASLT_AVAILABLE`), so the CUDA path
is byte-identical (verified by the sm_75 rebuild + the plan's tests); `DS4_LT=0` skips it too. The rerun on mortar
(the card's two starts at 32768 / 131072) is the manager's - no GPU or ROCm here; the report's card-test item 1 now
pins what the new lines must show (1601859e8).

## Finding 1 (LOW) - the AMD `--check` summary's dangling "; not yet:" - FIXED (5e1eb72ce)

`saguaro.py:10344`: the clause (and its double space) is emitted only when some family is still unavailable on
hip; with hy4 gone from `NO_ENGINE["hip"]` the line ends "... here: GLM-5.3-Flash, DeepSeek-V4.1-Flash,
MiniMax-M3.1-Flash, Hy4-Flash, Inkling 2 Mini, Qwen3.8-Flash-Next (docs/AMD_SAGUARO.md)." Nothing in the tree
pinned the old text (grep over "*.py" for "not yet: " - only this line), so no test moved.

## Finding 2 (LOW) - the hy4 refusal's `--backend hip` hint on Windows - FIXED (46ecd533f)

`check_pc` (saguaro.py:1804): the hint now says "it runs on a Linux PC with NVIDIA GPUs (V100 / T4 and newer) or
AMD GPUs on Linux (--backend hip)" - the review's second option. Plain `--backend hip` stayed unscoped only where
it can help (the hint is reached from Metal too, where Linux advice is the right pointer); no test pinned the old
string (the AMD tests check the refusal's *reason*, which is unchanged).

## Finding 3 (INFO, accepted) - `HY4_VISION_FP16` honoured on CUDA - NOT CHANGED

Accepted as reported: no change. A CUDA box that had exported the then-ignored env gets the documented behaviour;
the unset-env path is byte-identical, docs and the report already say it.

## Finding 4 (INFO, card-test scope) - the gfx10xx FP16 vision auto on RDNA 2 - FIXED as a card-test note (1601859e8)

`REPORT-g11-hy4-hip.md`'s card-test list gains item 8: one vision run on gfx1030 before anyone believes Hy4
pictures on an RDNA 2 PC - the supported arch where the auto turns the new path on (the 9070 XT keeps BF16), with
the `VB`-check failure mode named. No code change: the review's own reading (an RDNA 2 run, or the list note)
needed the card, which this box does not have.

## Finding 5 (NIT) - `is_amd()` runs into the constants - FIXED (59a966d88)

`tools/hy4_fit.py`: blank line before `T4_GROUP`.

## Finding 6 (NIT) - the Models-page hy4 row's English - FIXED (742444d90)

`serve/model_pull.py:156`: "Made for four 16 GB NVIDIA cards (Linux), but its engine builds for AMD (HIP) too; ..."
- the README row's wording. The page's pin (`serve/test_new_engines_ui.py:323`, "four 16 GB NVIDIA cards") still
matches; nothing else pinned the string.

## Runs (the plan's modules, one at a time; no servers, no GPUs)

- HIP syntax check, gfx1201 (the review's un-runnable check - a ROCm syntax copy exists at
  `../toolchains/rocm-7.1-syntax`, so it ran again): `tools/hip_syntax_check.py --rocm ../toolchains/rocm-7.1-syntax
  --ggml ../llama.cpp-combined` over `src/hy4/hy4_model.cu src/hy4/ds4/ds4_lt.cu` -> 2 of 2 clean; the full hy4 set
  (`hy4_model.cu`, `hy4_kernels.cu`, `hy4_vision.cu`, `ds4/ds4_iq.cu`, `ds4/ds4_lt.cu`) -> 5 of 5 clean. (The first
  run's FAIL - `load_saved` used before its definition - was caught here and fixed before the commit.)
- `ninja -C scratch/build-g11-hy4 saguaro-hy4` - rebuilt clean (the pre-existing nvcc warnings only); the five
  test targets up to date.
- `hy4_plan_test` ok; `hy4_populate_test` ok; `hy4_ring_test` ok; `hy4_kernels_test` and `hy4_experts_test` under
  `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
- `serve.test_server` (python -m unittest) - Ran 197 tests, OK (after the saguaro.py / model_pull.py changes).
- py_compile clean: saguaro.py, serve/model_pull.py, tools/hy4_fit.py.
