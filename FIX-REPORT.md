# G11 fix reports (local agent) - round 1 (review round 1 + the manager's FIX-FIRST), round 2 (review round 2), round 3 (review round 3 + the manager's merge FIX-FIRST) and round 4 (the manager's card-13 FIX-FIRST + review round 4's nit)

## Round 4 (REVIEW-RESULT.md:1 FIX-FIRST = CARD-RESULT-batch13.md - the VRAM plan overcommits one 16 GB AMD card; + review nit 1) - finding -> fix

### FIX-FIRST (manager, CARD-RESULT-batch13.md) - "on HIP the VRAM plan must reserve every allocation it makes after placement ... and a later allocation that still fails must give back experts ... Print the plan's VRAM budget line (placed / reserved / free)" - FIXED (3d896c529, cbfe8f8cb + e63d469d1, ea6921dea)

The card's three failures, all on one 16 GB gfx1201 (free 16.8 GB at the open): the 32K start died on a 198 MiB
`cudaMalloc` 8 s into the load - one of the per-layer allocations during the load (rows, pool, or the layer's
expert set: which one is immaterial - the plan had filled the card to the last counted byte and ROCm keeps more
for itself than the open's free figure said), the
131K start and the plain server start completed the load and died at the warm-up on `the light sets' scratch
(64 MB) failed` (ds4_iq.cu's `light_buf`: `kLightMaxExp kLightRows` rows of >= 8192 - 64 MB of int8 rows and an
8 MB float twin - allocated at the first set, after the plan). Three changes, all inside MAYA_USE_HIP guards:

1. **The reserve, before the expert residency is sized** (3d896c529, `plan()` where `free_b` is built): on HIP
   every GPU's `free_b` loses a further `hip_later` = **two light sets** (2 x 72 MB: the scratch is per device AND
   stream, and the token pass and the prompt path each take one) **+ 320 MB** for the warm-up's first kernels'
   buffers, the 198 MiB one and the runtime's own growth. The card's fourth listed item, hipBLASLt's 64 MB
   workspace, needs **no** charge here and the comment says why: `lt::prepare()` took it before the free VRAM was
   read (batch 8's fix, `hy4_model.cu:2280`), so the free figure already excludes it - and a card it would not sit
   on never allocates it (`init_dev` says so once and its products run on hipBLAS). The reserve flows into every
   consumer of `free_b` (the rho bisection, the kv_pick ladder, tensor_split's `fb`, the `--room-report` room
   figures): the plan simply places about 0.49 GB less and the load keeps its allocations. CUDA: block compiled
   out, byte-identical.
2. **The expert cache gives way** (cbfe8f8cb + e63d469d1): a later allocation that fails despite the reserve does
   not end the load. `Gpu::alloc` retries once through a hook that `Impl::load` opens from the layer-load loop to
   the staging-slot allocations and closes **before** `fetch_setup`/`ps_init` (the hook is set only on the HIP
   build; `serve`/answer-time allocators never see it, and the CUDA build never sets it - every CUDA start
   behaves byte-identically). `Impl::give_way` syncs the device, then frees whole `l.experts` blocks - the layer
   holding the most first, and only `partial()` ones, so the CPU lane always has a place to run them: their device
   slot map goes all -1 (the picks of that layer read the model's file on the lane), the `allocs` book is kept so
   `~Impl` cannot double-free, `gp.used`/`vbytes` follow, and one stderr line names layer, count and MB. The
   features that ride the VRAM expert blocks go with them: HY4_HOT's swaps and HY4_PSTREAM's copies are off for
   the start (`ps.on` also makes give_way refuse once the copies exist), and the GPU fetch's per-step copies too -
   `fetch_setup` stays on the CPU lane whenever `gave_mb != 0`, said in an INFO line. Across the warm-up the same
   give-way answers the light sets' scratch itself: ds4_iq (the hy4 copy only) retries `light_buf` once through a
   `set_give_way` hook that `Model::load` registers from `m->load`'s success to its own end (RAII: cleared on
   every return path, null while the engine answers - a set that does not fit at the run says so as before),
   routed to the current device's GPU. A load that gave way ends with a NOTE line naming the MB and the three
   features that stand down.
3. **The VRAM budget line** (ea6921dea): on HIP, one stderr line a GPU as the T4 build's load prints its figures -
   `saguaro hy4: GPU<n> VRAM budget: <x> GB placed, <y> GB reserved, <z> GB left of the <f> GB free at the open`.
   placed: what the plan put on the card (layers' parts, experts, caches, the head, the lane's staging);
   reserved: `--reserve-gb`, the scratch, the vram-late figure, the picture's room and the new HIP reserve;
   left: what remains of the open's free figure - the three sum to the open's figure, so the mortar rerun's
   "memory figures within the bars" reads straight off it. `plan()` is weighed several times a start (the chunk
   ladder, the spans, the drafter's room, the `--room-report` tries), so the lines go to `Impl::budget_lines`
   (cleared on entry, filled only where the layer split completes - tensor parallel returns with its members'
   own figures and prints nothing) and the load prints them once, after the final `decide`, for the plan it
   starts with. No new stdout: all of this is `fprintf(stderr)` / INFO lines, never READY/GEN.

Why these numbers: the card asks for the *categories* it lists, charged before the residency is sized, plus a
give-back net and a printed budget; the iq set (64+8 MB, computed from ds4_iq's own constants, doubled for the
second stream) and the flat 320 MB are the honest figures for the two observed deaths plus the class the 198 MiB
one belongs to. 0.49 GB of a 16.8 GB card is ~3% of the expert fill - the reliability the card demanded, and the
give-way exists precisely for the case where even that is not enough (it ends nothing: the layer runs on the lane).

For the mortar rerun (the card's same three): every start now prints `GPU<n> opened: ...` (batch 8's line), then
the `GPU<n> VRAM budget: ... placed / ... reserved / ... left` line before the load, and `the expert cache gives
way` appears only if a post-placement allocation still failed (with the NOTE naming the MB and the features that
stood down) - a clean run shows the budget line with `left` >= 0 and no give-way at 32768, 131072 and 1048576.

### NIT 1 (docs currency) - REPORT-g11-hy4-hip.md's pre-merge vision wording and its hy4_vision.cu:392 cites - FIXED (c72d2f827)

Item 8/9's cites re-anchored to the merged file (`hy4_vision.cu:455-456`, "was :392 before a4d60e99d") and the
What-changed item 1 tagged as the pre-merge shape, pointing at the post-merge truth (`HY4_VISION_F16` CUDA-only
at :441-445, upstream's `fp16` staging on HIP, the auto scoping at :454-457, the pinned print covering the fp16
path at :464-465). Docs only, as the review says: the card test pins the strings and the gfx906/gfx10xx scoping,
which the merge left as they ran.

### INFO 2 / INFO 3 (the review's own, unchanged this round) - no ask taken

The gfx1201 syntax check stays un-runnable inside this run too: the ROCm clang copy lives outside the worktree
(`../toolchains/rocm-7.1-syntax`) and this worktree holds no copy - reading it is fenced out here exactly as the
round-4 review noted; the coder's recorded runs stand. INFO 3 (a)-(e) carried no ask; (c) keeps its safe
direction (with `HY4_LT=0`/`DS4_LT=0` the workspace is never reserved and the plan charges nothing for it).

### Runs (one at a time; no servers, no GPUs)

- Build: `ninja -C scratch/build-g11-hy4-merge saguaro-hy4` and the eight test targets - clean after each of the
  four code commits (CUDA sm_75 tree; the HIP-only blocks do not compile here, per INFO 2).
- The plan's five unit tests, one at a time: `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`;
  `hy4_kernels_test` and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
  MERGE-RESULT.md's three as well, one at a time: `hy4_elastic_test: ok`; `hy4_pstream_test: ok`; `hy4_snap_test: ok`.
- `serve.test_server` (`-m unittest serve.test_server`, the module loader's count) - **Ran 197 tests, OK** (no
  Python changed since; the commits after the run touched only src/hy4 C++).
- Extractor: re-run from a scratch/ copy (scratch/r5: engines/, serve/, tools/saguaro/extract_qfn_engine.py) -
  reproduced `serve/qfn_engine.py` byte for byte (153 definitions); `git status` clean; the tracked file untouched
  (nothing under engines/ changed at all this round).

## Round 3 (REVIEW-RESULT.md's round-3 list + its line-1 FIX-FIRST, MERGE-RESULT.md) - finding -> fix

### FIX-FIRST (manager, REVIEW-RESULT.md:1 + MERGE-RESULT.md) - merge conflicts with today's dev - FIXED (a4d60e99d)

`git merge saguaro/qfn-first` (c581e882b + p40a 7feb95cf6, not a rebase) as MERGE-RESULT.md directs; three files conflicted,
each resolved keeping both sides:

1. **README.md** - git's rerere first replayed a recorded resolution that took upstream's reflowed model/hardware tables
   whole and silently dropped all three of this branch's hy4-on-AMD lines; that replay was rejected and the three lines
   re-applied onto upstream's restructure: the model row's `the engine compiles for HIP (gfx1201 checked); it has not
   run on an AMD GPU yet` cell, the recommendation's `four equal 16 GB NVIDIA cards (on AMD its engine is offered but
   not recommended until it has run on a card)`, and the GPU-AMD row's `the DeepSeek, MiniMax and Hy4-Flash engines
   compile for HIP and have not run on a card yet` (upstream's own text in these regions was the unchanged base text,
   so nothing of theirs was given up; the re-applied hunks are the branch's diff at its own three sites).
2. **docs/HY4-FLASH.md** (one conflict hunk; MERGE-RESULT expected two - the second merged cleanly) - upstream's new
   sentences (the Context menu's **1M tokens**, the elastic K/V memory rule, the dashboard's "not tested yet" mark)
   land whole after this branch's paragraph, keeping its `four equal 16 GB NVIDIA cards`, its `HY4_VISION_F16` /
   `HY4_VISION_FP16` parenthetical and `Any other set of cards, AMD ones included`.
3. **src/hy4/hy4_vision.cu** (five hunks) - upstream carries #1153 itself now: a complete HIP FP16 fallback (`Impl::fp16`,
   staging-time weight conversion `to_16_host`/`kBf16` + `bf16_to_f16_inplace_kernel`, `pack_act16` through the
   layernorm / bias-act / to-16 / merge-gather kernels, the `gemm` dtype switch on `CUDA_R_16F`, `HY4_VISION_FP16`
   forcing on both backends, the HIP auto on gfx906/gfx10xx, TF32 off with the auto). **That side landed whole** -
   including its `const void* X` signatures and the `#if !defined(MAYA_USE_HIP)` guards on the CUDA-only `f16`/`to16`/
   `w16` path, so this branch's now-redundant parallel implementation (its `f16`-carries-everything load block, the
   de-guarded `to16`) was retired in favour of upstream's stronger one - and the branch's parts survive: the
   `#include <cuda_fp16.h>` with the hip_compat comment, the scope notes (the switch's both-backends rule, the
   T4-layout name), and the `vision: GEMMs on FP16 tensor cores` stderr line, which the merged code prints for the
   `fp16` path too - upstream's prints nothing, while the card test pins the line (REPORT-g11-hy4-hip.md item 3: with
   `HY4_VISION_FP16=1` on gfx1201 it **must** print; item 8: gfx1030's auto must show the path on), and it is not
   doubled where `f16` already printed (`fp16 && !f16`). The net delta of the merged file over upstream's side is
   exactly those three comments and that one guarded print.
   Auto-merged and re-read: `lt::prepare` still before the plan's `cudaMemGetInfo` (hy4_model.cu:2280, post-merge line),
   the GPU-opened block intact, the offer intact (NO_ENGINE has no hip key at all, `family_fit`'s `backend != "hip"`
   keeps the four-card recommendation NVIDIA, `--check`'s conditional clause), `ds4_lt.hpp`'s `prepare`, CMake's
   HIP-only `ds4_lt.cu` definitions and the three new hy4 test targets. `serve/qfn_engine.py` moved only as
   upstream's own pair with `engines/qfn/serve/server.py`; `tools/saguaro/extract_qfn_engine.py` reproduces the merged
   file byte for byte (run here: 153 definitions, git status empty) - the generated-file rule intact, nothing hand-edited.

### Round-3 findings, in the review's order

1. **NIT** (hy4_model.cu - the always-true `pr.gcnArchName != nullptr` on `char gcnArchName[256]`) - **FIXED (8d2598e12)**:
   now `pr.gcnArchName[0] != '\0'` at the merged file's :2364, the exact form the review names ("closes it the way the
   name line was closed" - and the name line's 4d9dd5ccf form sits two lines below it). Behaviour on a real read is
   unchanged; a read that succeeds with an empty arch name now leaves `archb` empty instead of printing `", , "`.
2. **INFO** (the CUDA-visible GPU-opened line) - **NOT CHANGED, as read**: the card's own ask (CARD-RESULT-batch8.md:15),
   stderr-only, one line, CUDA compute byte-identical. Round-2's reading, still held.
3. **INFO** (nothing automated exercises the HIP-only paths) - **NOT CHANGED, not fixable here**: no AMD GPU or ROCm
   runtime on this box; the mortar rerun stays their first real run and the REPORT's items 1 and 8-9 (plus item 3's
   pinned print for the `HY4_VISION_FP16` case, which the merged code now makes true again) say what the logs must show. The merged vision auto is upstream's
   `fp16` path - same gfx906/gfx10xx scoping, so items 8-9's questions stand exactly as written.
4. **INFO** (64 MB reserved when `HY4_LT=0`) - **NOT CHANGED**: not a defect, as the review itself concludes - the
   reservation is gated by hipBLASLt's own need (the OOM batch 8 caught does not care which switch asks for the
   product), and the plan charging itself 64 MB less is the safe direction.
5. **INFO** (`prepare(dev)` tags `dev`, allocates on the current device) - **NOT CHANGED**: correct as used (the sole
   caller is inside `cudaSetDevice(devs[i])` at hy4_model.cu:2273->:2280 post-merge, ds4_lt.hpp:37-40 says it), and a
   second caller is a future change's problem to read for; no behaviour to change here.
6. **INFO** (REPORT-g11-hy4-hip.md:73-77 prints the syntax check with the gone `../saguaro-q1-g3-hy4-elastic/scratch/rocm`)
   - **NOT CHANGED, by the review's own reasoning**: the report is the historical record as run; rewriting the command
   it ran would falsify it. Noted here and in this round's runs instead: the same check re-ran against
   `../toolchains/rocm-7.1-syntax` (the copy rounds 1-3 used).
7. **INFO** (CARD-config-mortar.json's absolute paths) - **NOT CHANGED**: the mortar run's artifact record, secret-free
   (no api_key anywhere), read by no code line of the repo - exactly what the review holds.

### Round-3 runs (the plan's modules and MERGE-RESULT's three, one at a time; no servers, no GPUs)

- Merge: the build + tests below ran **at the merge commit** and again after the nit fix.
- Fresh CUDA sm_75 build in a **new** dir, `scratch/build-g11-hy4-merge` (Release, `MAYA_ENABLE_CUDA=ON`,
  `-DMAYA_BUILD_TESTS=ON`, ggml from `../maya/third_party/llama.cpp`): `ninja maya-hy4` - **saguaro-hy4 linked,
  0 errors** (the pre-existing nvcc warnings only), and the eight test targets built.
- HIP syntax check gfx1201 (`../toolchains/rocm-7.1-syntax`, `../toolchains/llama.cpp-3cf03257`): the three merge
  files `hy4_vision.cu hy4_model.cu ds4/ds4_lt.cu` - **3 of 3 clean**; the five-file hy4 set - **5 of 5 clean**;
  after the nit fix, `hy4_model.cu` - **1 of 1 clean**.
- The five plan tests, one at a time: `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`;
  `hy4_kernels_test` / `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0. MERGE-RESULT's
  three, one at a time: `hy4_elastic_test: ok`; `hy4_pstream_test: ok`; `hy4_snap_test: ok`. All re-run after the
  nit fix: the same eight results.
- `serve.test_server` (`-m unittest serve.test_server`, the module loader's count) - **Ran 197 tests, OK** - at the
  merge commit and after the nit fix.
- House: the merge and nit commits carry no Co-Authored-By / Claude-Session / Assisted-by lines; `serve/qfn_engine.py`
  and `engines/qfn/` changed only through the merge's own upstream pair, extractor re-verified byte-identical;
  relative paths only, temp files under `scratch/`.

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
