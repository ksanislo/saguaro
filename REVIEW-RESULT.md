MERGE-WITH-NITS

# G11 code review, round 5 (local agent) - Hy4-Flash on AMD (HIP): the card-13 fix

Scope: `git diff 7feb95cf613e8e7d5ee6c689009aa8d32f3046f1..HEAD` (23 commits) at df5dfe4f2 - everything the rounds
1-4 reviews passed (offer, vision #1153 landing, batch-8 fix, merge a4d60e99d, the round-4 nit 8d2598e12), plus the
manager's card-13 FIX-FIRST (CARD-RESULT-batch13.md: the VRAM plan overcommits one 16 GB gfx1201) as fixed in
3d896c529 (the HIP plan reserve), cbfe8f8cb + e63d469d1 (the expert cache gives way), ea6921dea (the budget line)
and the round-4 nit's docs re-anchor c72d2f827. Nothing here blocks the merge or the mortar rerun; the gate stays
the manager's card run (no AMD GPU and no ROCm on this box).

## The previous round, closed item by item

- FIX-FIRST (manager, CARD-RESULT-batch13.md) - DONE, the three asks verified at their lines below.
- NIT 1 (docs currency) - FIXED (c72d2f827): REPORT-g11-hy4-hip.md's items 8-9 now cite hy4_vision.cu:455-456 and
  item 1 is tagged the pre-merge shape; the cites read true at HEAD: `HY4_VISION_F16` is CUDA-only at :440-445, the
  gfx906/gfx10xx auto is :455-456, and the pinned `vision: GEMMs on FP16 tensor cores` line covers the fp16 path at
  :464-465 (`fp16 && !f16` - it cannot double the CUDA print). INFO 2/3 - unchanged, unchanged reason.

## The batch-13 fix, read site by site

1. The reserve (3d896c529) - inside the HIP-only block after `free_b[i]` is built (src/hy4/hy4_model.cu:2479), every
   GPU's free figure loses `hip_later` = two iq light sets (2 x 72 MB) + 320 MB flat (:2492) before
   `late.set_room` (:2495), so it flows into every `free_b` consumer (the rho bisection, the kv ladder,
   tensor_split's `fb`, the room figures). The figures match ds4_iq's own constants - kLightMaxExp 512 /
   kLightRows 16 / `max(k, 8192)` (src/hy4/ds4/ds4_iq.cu:1573-1574, :2017): 512x16x8192 = 64 MiB int8 + its 8 MiB
   float twin; 464 MB = ~0.49 GB as the report says. hipBLASLt's workspace is charged nothing because `lt::prepare`
   took it before the plan's free read (batch 8, :2280->:2282, re-verified). CUDA: the block compiles out.
2. Give way (cbfe8f8cb + e63d469d1) - `Gpu::alloc` retries once through the hook (:616-620); the hook is armed only
   on the HIP build (:5058-5062) from the layer-load loop to :5317-5320 - after the placer's `on_cpu` snapshot
   (:5275-5282) and before `fetch_setup`/pstream init, so nothing that rides the expert blocks runs while it is
   open. `Impl::give_way` (:697-738): `give_mu` (:698), refuses while pstream's copies exist (:699), device-syncs,
   frees whole `l.experts` blocks largest-first and only `partial()` ones (:707-709), slot map + `slot_d` to all -1
   (:722-725), erases the freed pointer from `gp.allocs` (:716-717 - that book is the only device-free list,
   :1356, and `l.experts` is nulled too: no double-free), fixes `used`/`vbytes[kVWeights]` (the experts' part,
   :3843), and stands HY4_HOT / HY4_PSTREAM / the GPU fetch down (:734-737); the load's NOTE follows (:5321-5328).
   ds4_iq's light sets get the same once-retry across the warm-up through the hook `Model::load` keeps set from its
   success to its own end (RAII, hy4_model.cu:11087-11094; ds4_iq.cu:2023-2027, :2321; ds4_iq.cuh:197) - null while
   the engine answers, never set on CUDA. Checked: `give_mu` is taken nowhere else, and `light_buf` holding
   `g_lmu` across the hook is the only order (give_way calls no iq function) - no inversion, no nested acquire of a
   non-reentrant lock, no lock held across `cudaMalloc` anywhere in the window. Per-GPU threads only touch their
   own GPU's layers (`l.gpu == gi` filters first); `L` is pre-sized in `plan()` (:2746) and never grown during the
   load, and the warm-up hook path is single-threaded. Tensor parallel keeps its slices in `TL` (:3262) and its `L`
   entries have `experts == nullptr` (:3256), so give_way can never pick a TP layer: TP starts behave exactly as
   before batch 13 (and the fetch never coexists with TP, :7346-7349). Routing stays coherent: slot -1 IS the lane
   for a non-TP layer (`on_lane` :446, the lane entries :8456, the kernels' slot map :8387), so a given-away layer
   reads the model file on the lane and `INFO vram_slots` counts it (:5183+).
3. The budget line (ea6921dea) - `plan()` clears `budget_lines` on entry (:2335) and fills it only on the
   full-split path (:2988-3003; tensor parallel returns earlier with the lines empty and prints nothing);
   placed + reserved + left sums to the open's `free0` by construction, and the load prints the lines once after
   the final `decide` (:4947-4952) - the plan it starts with, not the weighing tries. All stderr, one full
   `fprintf` per line; nothing reaches the READY/GEN stdout.

## Generated file, OFF paths, house - re-read at HEAD

- Generated file: `git log 7feb95cf6..HEAD -- serve/qfn_engine.py engines/qfn/` is empty - nothing has touched the
  pair since the rounds 3/4 byte-for-byte extractor reproduction, and neither the extractor nor the inputs changed.
- Behaviour OFF: the CUDA build's only new lines are two null-pointer checks (`gives_way` at :618 - the field is
  never set on CUDA; `gave_mb != 0` at :7338 - it always is 0) and the null-hook check in `light_buf`; the
  give_way body compiles on CUDA and is unreachable. HIP with no env adds only the feature's own lines (the
  reserve, the budget line). `serve/qfn_engine.py`, `engines/qfn/`, `tools/saguaro/extract_qfn_engine.py`,
  `tools/hip_syntax_check.py`, `tools/check_hip_compat.py`: zero commits in the range.
- Offer re-called inline: `NO_ENGINE` has no hip key; `family_unavailable("hy4","hip")` None; `family_fit` four
  rx9070/hip -> "glm", one -> "qfn", four T4/cuda -> "hy4"; `hy4_fit.layout` four gfx1201 -> `args []`, `env {}`,
  ctx 32768, `measured` False; the T4 layout unchanged - all matching the pins of test_setup_amd / test_setup_hy4 /
  test_new_engines_ui. The offer/README/docs lines are byte-identical to what round 4 verified (no commit since the
  merge touched them except c72d2f827, which only re-anchored the REPORT, and REPORT-g11-hy4-hip.md:38-43/:117/:122
  now read true at HEAD).
- House: 23 commits, zero Co-Authored-By / Claude-Session / Assisted-by lines; no code line carries a path outside
  the repo (the `/storage` strings are CARD-config-mortar.json's secret-free artifact record, unchanged INFO); no
  api_key/secret anywhere in the diff.

## Findings (round 5, by severity)

1. LOW (new, HIP-only, non-default path) - the warm-up give-way path lacks the pstream guard's twin for the GPU
   fetch. `give_way` refuses while pstream's copies exist (`if (ps.on)` :699) but not while the fetch runs
   (`fx.mode != 0`): with HY4_FETCH=gpu/mix (explicit, or a `gpu`/`mix` verdict remembered - set at :7386/:7525,
   copies built at the end of m->load), the light sets' scratch fails at the warm-up anyway, and the hook fires,
   give_way frees blocks the fetch's live per-step tables point into (`l.fx_hptr` :7460-7463, `gp.fxs.eptr`); it
   clears `fx.want`/`fx.mode` for later steps (:736-737), but the current warm-up step's remaining layers - whose
   `fxl` was decided before - can still route through freed slots: garbage for a layer, or a memory fault. This
   timing also prints neither line that says why: the NOTE at :5321 already ran (gave_mb was 0 then) and
   fetch_setup's "GPU fetch off: the expert cache gave way" (:7338-7342) ran before the warm-up too. One-clause
   fix mirroring :699: `if (ps.on || fx.mode != 0) return false;` (the window path always has fx.mode == 0, so the
   window's behaviour is untouched). Reachability narrow: the fetch is off by default, the plain AMD layout sets no
   HY4_FETCH, and hip_later now reserves the light sets - the mortar rerun's config cannot reach it, so this does
   not gate the rerun or the merge; it should land before any fetch-on HIP start is trusted.
2. NIT (artifact) - CARD-RESULT-batch13.md:8 says the 131K death log is "Full log:
   CARD-engine-131k-batch13.log (committed beside this file)": the file sits in the worktree but is untracked -
   .gitignore:11 (`*.log`) ignores it and 18ce50e3d committed only the two .md files (`git ls-files` and the range
   diff show no log). The rerun loses its before-picture: force-add it, or amend the sentence to name its real
   home on mortar.
3. INFO (un-runnable here, as rounds 3-4) - the gfx1201 HIP syntax check still cannot run inside this fence (the
   ROCm clang copy lives outside the worktree; this worktree holds no copy). The sm_75 build at HEAD is "no work to
   do" - which also proves the CUDA side and the UNCONDITIONAL new bodies compile (give_way, the Gpu::alloc retry,
   the ds4_iq retry compile under CUDA) - but not the ~50 lines inside `#if defined(MAYA_USE_HIP)` (hip_later
   :2479-2494, the window :5058-5062/:5317-5330, the budget fill :2988-3003, the Model::load hook :11087-11094).
   Those were read symbol by symbol here and line up (hip_later in scope at :2994, `vis_keep`/`main_gi` Impl
   members, `&Impl::give_way_cb` converts to the plain function-pointer field, `iq::set_give_way` through the
   file's existing `iq` alias, GiveOff RAII covers every return path) - and a slip would fail loudly at mortar's
   build-hip, not silently. The coder's recorded syntax runs stand; these five blocks postdate them.
4. INFO (coverage) - nothing automated exercises hip_later / give_way / the budget line (HIP-only; the give_way
   body compiles on CUDA but is never armed): the first real exercise is the mortar rerun, whose expected lines the
   FIX-REPORT round-4 "For the mortar rerun" paragraph pins - the budget line with `left` >= 0 at 32768/131072/
   1048576, `the expert cache gives way` + the NOTE naming all three stand-downs only if a later allocation still
   failed. A GPU machine could arm the hook in a unit test later; nothing to do on this box.
5. INFO (unchanged from rounds 2-4, each held with the review's own reason) - the CUDA-visible "GPU opened" line
   is the card's own ask; `prepare` gated by DS4_LT only, so HY4_LT=0 charges the plan nothing (safe direction);
   `prepare(dev)` allocates on the current device (sole caller inside `cudaSetDevice`); the mortar config's
   absolute paths are the secret-free artifact record.

## Runs (one at a time; no servers, no GPUs)

- `ninja -C scratch/build-g11-hy4-merge saguaro-hy4` + the eight test targets: "no work to do" - the committed tree
  at HEAD is the tree the coder built.
- The plan's five unit tests, one at a time: `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`;
  `hy4_kernels_test` and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
  MERGE-RESULT's three, one at a time: `hy4_elastic_test: ok`; `hy4_pstream_test: ok`; `hy4_snap_test: ok`.
- `serve.test_server` (`-m unittest serve.test_server`) - **Ran 197 tests, OK** (76 s).
- Inline (not the plan's modules): the offer/fit/layout/family_fit calls above, all matching the pins.
- `git status` clean before and after; all temp work under scratch/; this review wrote REVIEW-RESULT.md only.

## Card test

REPORT-g11-hy4-hip.md's nine-item list stands; for the batch-13 rerun read the pass bar off the new lines: every
start prints `GPU<n> opened:` (batch 8), then `GPU<n> VRAM budget: <x> GB placed, <y> GB reserved, <z> GB left of
the <f> GB free at the open` before the load, and a clean run at 32768/131072/1048576 shows `left` >= 0 with no
give-way; `the expert cache gives way` and the NOTE naming HY4_HOT, HY4_PSTREAM and the GPU fetch may appear only
together, and finding 1 says why a fetch-on start must not see one at the warm-up.
