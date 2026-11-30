**FIX-FIRST** (manager, card batch 13): see CARD-RESULT-batch13.md - the VRAM plan overcommits one 16 GB AMD card.

# G11 code review, round 4 (local agent) - Hy4-Flash on AMD (HIP): the merge and the last nit

MERGE-WITH-NITS

Scope: `git diff 7feb95cf613e8e7d5ee6c689009aa8d32f3046f1..HEAD` (23 commits) at f1688bb9e - the branch's offer and
vision work as reviewed in rounds 1-3, plus what changed since the round-3 review: the manager's merge FIX-FIRST
(MERGE-RESULT.md) executed in a4d60e99d (`git merge saguaro/qfn-first`, not a rebase - and its second parent is
exactly 7feb95cf6, today's dev tip the manager test-merged against, so the review range is again net branch work on
current dev), the round-3 nit fix 8d2598e12, and the round-3 fix report f1688bb9e. Nothing blocks the merge or the
mortar rerun; the one gate stays the manager's card run (no AMD GPU on this box).

## The previous round, closed item by item

- NIT (round 3, the always-true `pr.gcnArchName != nullptr`) - FIXED (8d2598e12), verified at HEAD: the HIP branch
  now reads `have && pr.gcnArchName[0] != '\0'` (src/hy4/hy4_model.cu:2364), the `pr.name[0] != '\0'` form of both
  branches sitting at :2368/:2373. An empty arch name from a successful read now leaves `archb` at "" instead of
  printing the empty `", %s"`; a real read behaves as before.
- FIX-FIRST (manager, REVIEW-RESULT.md:1 + MERGE-RESULT.md, the merge conflicts) - DONE (a4d60e99d), verified
  hunk by hunk below. The branch's own three doc lines survived; no dev content was given up; FIX-REPORT.md's
  round-3 section documents each conflict site and its resolution.

## The merge, verified site by site (a4d60e99d)

Method: for every file the branch changed, the net hunk set `7feb95cf6..HEAD` was diffed against the pre-merge branch
hunks `2a887fe2d..392d5eb57`. Eleven of the twelve files are byte-for-byte identical across the merge:
`saguaro.py`, `tools/hy4_fit.py`, `serve/model_pull.py`, `docs/AMD_SAGUARO.md`, `docs/HY4-FLASH.md`,
`src/hy4/ds4/ds4_lt.cu` + `.hpp`, `tools/test_setup_amd.py`, `tools/test_setup_hy4.py`, `serve/test_new_engines_ui.py`
and `README.md` (rerere's bad replay - it dropped all three hy4-AMD lines - was rejected and the lines re-applied onto
upstream's reflowed tables: the model row's HIP cell :74, the recommendation's NVIDIA-only four-card clause :80-81,
the GPU-AMD row :157; the `git diff 7feb95cf6..HEAD` of the file is exactly those three lines, nothing else of
upstream's restructure moved). The twelfth file's two deltas are both intended:

1. `src/hy4/hy4_model.cu` - the only difference is the round-3 nit fix at :2364 (above).
2. `src/hy4/hy4_vision.cu` - upstream carries #1153 itself in this dev, and the resolution **takes upstream's side
   whole** (its `Impl::fp16` :338 with staging-time FP16 - `pack_act16` through the layernorm/bias-act/to-16/
   merge-gather kernels, `to_16_host` :265, the kBf16->F16 in-place kernel after the upload at :720-726 ordered by the
   `ev_up` events on the copy stream, the `gemm` dtype switch at :430, `HY4_VISION_FP16` forcing on both backends
   :451-461, the HIP auto on gfx906/gfx10xx at :452-457, TF32 off with the auto :462) and retires the branch's
   parallel `f16`-carries-everything implementation. The branch's parts survive as exactly three comments plus one
   print: the `cuda_fp16.h` hip_compat note (:14), the two scope notes (:442, :447-449), and the
   `vision: GEMMs on FP16 tensor cores` stderr line extended to the fp16 path (`if (fp16 && !f16)` :464-465, so it
   never doubles the CUDA `HY4_VISION_F16` print at :443). So the merged file's behaviour delta over dev's own is one
   guarded stderr line - the base ALREADY auto-enabled FP16 vision on gfx906/gfx10xx for HIP (that is upstream's
   #1153 landing in dev), and the card test's pinned print (REPORT items 3 and 8) is made true for the fp16 path.
   The CUDA-only `f16`/`to16`/`w16` guards (#if `!defined(MAYA_USE_HIP)` :440, :744-750) are upstream's own and keep
   the T4 production path's bits: f16 branch at :424-428 unchanged, and with neither env set CUDA takes the old BF16
   `GemmEx` (:430-432, dt=CUDA_R_16BF) with no new line, exactly as dev does.

## Generated file, locks, threads, OFF paths - re-read at HEAD

- Generated file: `git log 7feb95cf6..HEAD -- serve/qfn_engine.py engines/qfn/` is empty - the merge took dev's side
  whole for both (TREESAME to parent 2, so the pair landed exactly as upstream extracted it). Re-verified here
  without touching the tracked file: the extractor run from a scratch/ copy of its two paths reproduces
  `serve/qfn_engine.py` **byte for byte** (153 definitions).
- Locks/threads/stdout: the `lt::prepare` / GPU-opened hunks are byte-identical to what round 3 read and cleared
  (d.mu -> g_mu order, no nesting, no new thread); placement re-checked post-merge inside the plan-once device loop -
  `cudaSetDevice(devs[i])` (:2273) -> `if (lt::available()) lt::prepare(devs[i])` (:2280) -> the plan's
  `cudaMemGetInfo` (:2282). All new prints remain single `fprintf(stderr, ...)` + one `fflush`
  (hy4_vision.cu:443/:465, hy4_model.cu:2367/:2372/:2377), never on the READY/GEN stdout.
- Behaviour OFF, byte-identical: CUDA with no env - no line, no dtype change (:441 is inside the CUDA guard,
  fp16=false, f16=false); HIP gfx1100/gfx1151/gfx1201/CDNA - `need_fp16` false (:455-456), BF16 stays bit-for-bit;
  the only reachable new output anywhere is the FP16 line when the fp16 path is actually on, which is the feature.
- Offer: `NO_ENGINE` has no hip key at all (`NO_ENGINE.get("hip")` -> None), `family_unavailable("hy4","hip")` ->
  None on Linux (inline call); `hy4_fit.layout` on four equal gfx1201 - `args []`, `env {}`, ctx 32768, `measured`
  False; four T4s - the full measured T4 layout unchanged; `family_fit` - four rx9070 hip -> "glm", one -> "qfn",
  four T4s cuda -> "hy4" (inline calls, all matching the pins). `hy4_fit`'s doc itself is now merge-consistent
  ("its HY4_VISION_F16 is the CUDA cards' switch; the engine picks the vision tower's FP16 fallback itself per AMD
  card (upstream #1153)", tools/hy4_fit.py:11-13) - as is docs/HY4-FLASH.md:56-58 ("`HY4_VISION_FP16` ... forces it
  either way on any card, and the AMD build picks FP16 by itself on gfx906 and RDNA 1/2").
- House: 23 commits in the range, none with Co-Authored-By / Claude-Session / Assisted-by lines; no code line of the
  diff carries a path outside the repo (the `/storage` and `/opt` strings are CARD-config-mortar.json's secret-free
  artifact record and report prose, unchanged from round 3 INFO 7); no api_key/secret anywhere in the diff.

## Findings (round 4, by severity)

1. NIT (docs currency, no code ask) - REPORT-g11-hy4-hip.md describes the branch's PRE-merge vision implementation:
   item 1 (:19-23) says `load()` picks the type with `HY4_VISION_F16` ... "or upstream's `HY4_VISION_FP16` ... forces
   it either way" and calls the machinery "both-backends" - at HEAD `HY4_VISION_F16` is CUDA-only again
   (hy4_vision.cu:440-445) and the HIP side runs upstream's `fp16` staging; and card items 8-9 cite
   `hy4_vision.cu:392` / "the auto at hy4_vision.cu:392", which is :452-456 post-merge. The historical record as run
   was accepted in round 3 (INFO 6), and FIX-REPORT.md's round-3 section carries the correction - but the sibling
   reviews' line-drift nit applies: one docs commit re-anchoring items 8-9 (and tagging item 1 as the pre-merge
   shape) makes the run-sheet's cites read true again. Cosmetic: the card test pins STRINGS ("GEMMs on FP16 tensor
   cores", which the merged code prints) and arch scoping (gfx906/gfx10xx - unchanged by the merge), not line
   numbers. Not worth holding the merge or the rerun.
2. INFO (un-runnable here this round) - the gfx1201 HIP syntax check could not be re-run in THIS review: this run is
   fenced to the worktree, the toolchain lives outside it (`../toolchains/rocm-7.1-syntax`, as round 3 INFO 6 said),
   and this worktree holds no ROCm copy. The coder's post-merge runs stand on the record: 3 of 3 on the merge files,
   5 of 5 on the hy4 set at a4d60e99d and 1 of 1 on hy4_model.cu at 8d2598e12 (FIX-REPORT.md round-3 runs).
   Mitigating: the merged vision region is upstream's own #1153 code, which compiles under HIP in dev's own intake.
3. INFO (unchanged from rounds 2-3, each held there with the review's own reason) - (a) the CUDA-visible
   "GPU%zu opened" line (hy4_model.cu:2367/:2372) is the card's own ask, one stderr line per device; (b) the
   HIP-only paths (`ds4_lt::prepare`, the GPU-opened line, the vision fp16 auto) still have no automated cover on
   this GPU-less, ROCm-less box - the mortar rerun is their first real run; (c) `prepare` is gated by DS4_LT's own
   availability, so `HY4_LT=0` still reserves the 64 MB workspace (the plan then charges itself less - safe
   direction); (d) `prepare(dev)` allocates on the current device, correct for the sole caller at :2280;
   (e) CARD-config-mortar.json's absolute paths are the secret-free artifact record.

## Runs (one at a time; no servers, no GPUs)

- Build: `ninja -C scratch/build-g11-hy4-merge saguaro-hy4` and the eight test targets - **"no work to do"**: the
  fresh sm_75 tree at HEAD is the committed tree (a4d60e99d's merge + 8d2598e12 built it; f1688bb9e is docs-only).
- The plan's five unit tests, one at a time: `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`;
  `hy4_kernels_test` and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
  MERGE-RESULT.md's three, one at a time: `hy4_elastic_test: ok`; `hy4_pstream_test: ok`; `hy4_snap_test: ok`.
- `serve.test_server` (`-m unittest serve.test_server`, the module loader's count) - **Ran 197 tests, OK**.
- Extractor: re-run from a scratch/ copy - reproduced `serve/qfn_engine.py` byte for byte; `git status` clean before
  and after (this review writes REVIEW-RESULT.md only; all temp work under scratch/r4/).
- Inline (not the plan's modules): the offer/fit/layout/family_fit calls above, all matching the pins of
  tools/test_setup_amd.py, tools/test_setup_hy4.py and serve/test_new_engines_ui.py (whose pins the merge kept
  byte-identical).

## Card test

REPORT-g11-hy4-hip.md's nine-item RX 9070 XT list stands as the one to run; the merge changes nothing in it except
what nit 1 says about two stale line cites. Its item 3's pinned print is now guaranteed for the `HY4_VISION_FP16=1`
case by hy4_vision.cu:464-465, and items 8-9's auto scoping (gfx906/gfx10xx on, gfx1201 and gfx908 off) reads true
at hy4_vision.cu:452-457.
