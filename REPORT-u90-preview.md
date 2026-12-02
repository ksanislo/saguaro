# U90-PREVIEW (read-only, 1.2.7 input): upstream Project Maya v1.1.89 + v1.1.90 against dev (2026-12-01)

Scope (per PLAN-u90-preview): (1) per upstream commit of v1.1.89/v1.1.90 what it changes for users, which engine,
on-by-default or opt-in, exact or answer-changing; (2) a trial merge of v1.1.90 into a scratch branch of dev
(`git merge --no-commit`, analysed, aborted) with per-hunk resolutions; (3) the rename layer: names upstream added
that `tools/saguaro/rename_upstream.py` must map; (4) upstream PR refs newer than pr-eval-3's (#1441) whose content
v1.1.90 does not carry: take-now / later. **No code changed, no GPU touched, no tests run (the plan names no test
module).** git plus a scratch hunk-printer (`scratch/u90-preview/hunks.py`) were the only programs beyond the
filesystem.

State: dev = `saguaro/qfn-first` @ `3cc532d49` (HEAD here), VERSION `1.2.6-dev`; v1.1.88 (`3ab51d48c`, merged by
u88) is an ancestor; `git merge-base HEAD v1.1.90` = v1.1.88 exactly, so the trial merge brought exactly the 20
commits of `ref/upstream-v1190-commits.txt` (9 in v1.1.89 @ `4967f88ca`, 11 in v1.1.90 @ `aad6b12c5`).

## 1. The 20 commits, one row each

Engine names are upstream's (`maya-ik2` = our `saguaro-ik2`, `maya.py` = our `saguaro.py`). "Exact" = the rows and
sums, and so the answers, are unchanged by the commit itself; where the commit message says "the same answers", it
is marked exact. Upstream's own claims are its claims - the cards to re-verify them are the manager's (section 5).

### v1.1.89 (v1.1.88..v1.1.89, oldest first)

| Commit | Engine | What changes for users | Default | Exact? |
|---|---|---|---|---|
| `e1a67ab18` | ik2 | `IK2_RECENT`: a staging area inside the VRAM tier keeps the last tokens' fetched experts, so a token finds what earlier tokens fetched (offload path, bus-fetch decode mode); the slots come out of the tier, so prompts read slower as N grows | opt-in (`IK2_RECENT=1`; off by default) | exact (an expert's bytes are the same wherever they sit) |
| `a54b4bf61` | ik2 | `IK2_RECENT=1` grown: kept slots read in place by prompts (no extra copies), a size rule (`IK2_RECENT_PCT`, 25% of the tier), per-prompt keeps of hot-layer misses; 1-2% slower 2K/8K prompts vs +25-45% decode on 8/10 GB cards | still opt-in | exact |
| `392dd473b` | ik2 | VRAM savings on every card (merged K/V allocation ~80 MiB on Inkling 2 Mini, planar Q8_0 scales in one block, FP16 copies of FP8 rows only where cuBLAS attention reads them); `IK2_VRAM_TRACE=1/2` (debug); **`IK2_RECENT` now on by itself where the engine picks the bus-fetch decode mode (one NVIDIA GPU, Linux, looped model with its profile, from the second start on)** - `=0` off, `=1` on wherever it can run | VRAM rework: always; recent: auto-on on Linux+NVIDIA one-GPU bus-fetch | exact (layout only; recent exact per the row above) |
| `9f83b529e` | ik2 CPU lane | faster NVFP4 lane rows (AVX-512: one permute per sub-block, no per-sub-block conversion/multiply; AVX2 variant); the lane's NUMA placement extended to every model whose experts the lane has rows for (was Inkling 2 Small's), skipped for taskset-ed processes and predicted bus-fetch; the calibration's lane timings measured on their own thread (a PC's first start decoded ~0.6x before this); `IK2_LANE_ROWS=avx2/scalar` (tests) | always (NUMA off below 2 nodes / restricted CPU sets) | exact (same bits as `ik2_exact.h`'s `row_dot`) |
| `95f7398b1` | ik2 | `IK2_WLEND`: between prompts the prompt work buffers' rows past the first 128 hold more experts and give them back before a chunk runs (pins/allocates nothing); `IK2_WLEND_CHECK=1` (tests); `IK2_HEADROOM_MB` (experimental, off: a request-taken extra expert block from the card's free memory above N); the bus-fetch decode estimate counts the kept experts; `IK2_HOT_POOL` (tests) | WLEND: on in the bus-fetch decode mode (one NVIDIA GPU, one conversation, no KV streaming, no drafting on that path); HEADROOM_MB: off | exact |
| `b7e4747cf` | serve/web | the chat page's three.js starter idea becomes a full Neptune scene spec (both idea lists share one text) | n/a | n/a (UI text) |
| `dba65b425` | docs/ik2 | SETTINGS wording (MAYA_GLM_PRESTAGE, IK2_RECENT say their effect; IK2_HEADROOM_MB marked experimental); the lending's platform guard names only the platforms it has | n/a | no behaviour |
| `c9f556014` | ik2 (Windows) | IK2_RECENT and IK2_WLEND on by default on Windows with one NVIDIA GPU too, gated: they turn on by themselves only where the experts left pinned in RAM fit Windows' pinning budget and the free RAM (1.5 GiB beside), else one "recent experts: off for this run" line and the release's load; a refused staging allocation ends the feature, not the start | Windows-only defaults (Linux: same code as before) | exact |
| `4967f88ca` | release | v1.1.89 VERSION/CHANGELOG; the portability check takes `__builtin_LINE` (nvcc + MSVC compile it); SETTINGS `IK2_WLEND` row | n/a | n/a |

### v1.1.90 (v1.1.89..v1.1.90, oldest first)

| Commit | Engine | What changes for users | Default | Exact? |
|---|---|---|---|---|
| `ca6337556` | ik2 + setup + serve + build | **Intel Arc support (preview)**: `maya-ik2` builds on oneAPI/SYCL (Windows and Linux/WSL2), `--backend intel`, setup auto-picks Intel on a PC whose only usable GPU is a discrete Arc card >= 8 GB (integrated Intel GPUs refused); Inkling 2 Mini only, one GPU, text only, no drafting/pictures/multi-GPU; oneMKL's SYCL BLAS used when installed, else own kernels; `--bench` and the Monitor name the Arc card; new: `include/maya/sycl_compat/*`, `src/platform/sycl_onemkl_shim.cpp`, `tests/sycl_compat_test.cpp`, `tools/test_setup_intel.py`, `docs/INTEL_ARC.md` rewritten; maya.py +284 (check_intel_pc, INTEL_MODELS_ONLY, build-sycl), setup.py +142 (compiler/oneMKL checks); this is also where maya-ik2 starts reading Q2_0/MXFP4 experts on Intel | preview, opt-in (`--backend intel`; auto-pick only where no NVIDIA/AMD card exists) | n/a for a new backend; NVIDIA/AMD builds take the same paths as before |
| `d4b8712b5` | glm (HIP) | opt-in MFMA wave64 twin of the wmma2 MLA prompt attention for CDNA3/4 (gfx942/gfx950): `MAYA_GLM_PREFILL_ATTN=mfma` (a contributor measured ~+28% prompts at 25K on an MI350P, untested on gfx942); `tests/hip/glm_prefill_attention` extended | opt-in, default unchanged (F32 kernel on CDNA; ignored off CDNA) | not bit-exact vs the F32 kernel (FP16 products, F32 sums) - answer-changing when enabled |
| `86f7cbeba` | docs | the MFMA value's wording: its contributor's measurement | n/a | n/a |
| `902475c9e` | setup | `--bench` on Intel: the drafting part says "no drafting" where the config asks `--drafting auto` (plain decoding on Intel); the same lines on other backends | n/a | n/a (output wording) |
| `6e78dc064` | glm (kernels) | **the DSA indexer's HM 3 histogram compiles for Pascal (sm_60/61) again** (upstream #1431): `__match_any_sync` needs sm_70; below sm_70 the branch counts one atomic a lane (the same histogram; the indexer never runs below CC 8, it only has to compile). Restores sm_60/61 builds of the GLM engine that v1.1.86 broke - **relevant to our P40 (sm_61)** | automatic (compile fix) | exact (sm_70+ compiles the same code) |
| `070e0d2c4` | hy4 (kernels) | **the vision tower's BF16 packing compiles on Windows with an AMD card** (upstream #1368): `std::memcpy` in device code -> `__builtin_memcpy` in `hy4_vision.cu`'s `pack_act16`; the Hy4 engine did not build on Windows HIP (gfx1201/gfx1151) from v1.1.84 to v1.1.89. Our gfx1201 matters for Windows builds only (we run Linux) | automatic (compile fix) | exact (NVIDIA compiles the same line) |
| `fc8b16766` | ik2 (Windows) | upstream #1378: on Windows with one NVIDIA card the load reads Windows' per-process pinning budget *before* planning the VRAM tier; where the experts left in RAM pass what is left of it, the pools are planned with the cache path's least from the start (one NOTE says so) - fixes Inkling 2 Small starts ending "the VRAM tier is too small for the cache path" when Windows refused part of the pin; `IK2_TIER_CACHE_MIN=0` keeps the old plan | automatic on Windows (nothing changes on Linux, AMD, or where the experts fit); Windows compile-only upstream | exact (it plans the same paths earlier) |
| `618240fa6` | docs | README: four user speed reports (#1170, #1356, #1383, #1429) | n/a | n/a |
| `714c47067` | ik2 (kernels) | the Q2_0/MXFP4 readers move into kernels of their own: the row-dot/grouped/window/matrix/FP16-decode kernels are built with and without the two types and a launch takes the with-them kernel only for a Q2_0 or MXFP4 matrix - undoes v1.1.89's register/speed tax on the other types ("instruction for instruction v1.1.89's again", compared on an sm_70 build); Intel keeps one kernel for every type | automatic (speed/regression fix on NVIDIA + AMD) | exact |
| `b8182120a` | ik2 (Intel) | Intel Arc (Windows) offload path: a token's missing experts are host-copied on a queue of their own while the experts already in VRAM run (IK2_HFETCH, on by default on Windows-Intel, off on Linux-Intel unless `=1`; not a setting on NVIDIA/AMD - it sits inside the Intel build guard); `IK2_AHEAD=4` look-ahead copies behind the visit's own on Intel | on by default on Windows+Intel only | exact (same rows and sums) |
| `aad6b12c5` | release | v1.1.90 VERSION/CHANGELOG; README + docs/INTEL_ARC Intel Arc lines and the Arc B580 speed row; SETTINGS `IK2_HFETCH` row; the three fixes (#1431, #1368, #1378) and README speed reports in the CHANGELOG | n/a | n/a |

Answer-risk for the intake as a whole: nothing in these 20 commits changes answers by default on our fleet. The
default flips (`IK2_RECENT`, `IK2_WLEND`, `IK2_KEEP_EST` on Linux+NVIDIA one-GPU bus-fetch mode; Windows-only ones)
change decode speed and tier layout, not the rows; the only answer-changing knob is
`MAYA_GLM_PREFILL_ATTN=mfma`, opt-in and CDNA-only (inert on our gfx1201). The two compile fixes (Pascal, Windows-
HIP-hy4) restore builds we care about. The biggest regression risk is `714c47067`'s kernel rebuild (claims
instruction identity on sm_70 for the non-Q2_0/MXFP4 kernels - our T4/P40/V100/gfx1201 ik2 builds should be
compared and benched).

## 2. The trial merge: v1.1.90 into dev, hunk by hunk

Done as the plan says, in this worktree: branch `u90-trial-merge` at dev's tip, `git merge --no-commit --no-ff
v1.1.90`, analysed, then `git merge --abort`; the scratch branch was deleted and the worktree is back at
`saguaro/q1-u90-preview` @ `3cc532d49` clean. (INFO: the repo has rerere on, and the trial run recorded preimages
for the 23 conflicted paths in the shared rr-cache - new preimages, no cached resolution replayed; the real
u90-merge will start from the same fresh conflicts. The full ours/theirs hunk dumps of the four big files are in
`scratch/u90-preview/*.hunks.txt`, untracked.)

Git saw the rename layer's `maya.py -> saguaro.py` move: upstream's `maya.py` hunks landed as conflicts in
`saguaro.py` (14 hunks), not as a modify/delete. Result: **21 content conflicts + 2 modify/delete**, and a good
part of the 46 touched files merged clean. The 150 conflict hunks are dominated by one mechanical cause: our tree
renamed the very lines upstream edits (SAGUARO_* env names, "saguaro-ik2", "saguaro:" texts), so whole tables and
headers collide as blocks even where the upstream change is one sentence.

Clean auto-merges (new upstream files - they arrive under upstream names and need the rename pass - first):
`include/maya/gpu_kernel.h`, `include/maya/sycl_compat/{cuda_runtime.h,cublas_v2.h,cuda_fp16.h,cuda_fp8.h,intrinsics.hpp}`,
`src/platform/sycl_onemkl_shim.cpp`, `tests/sycl_compat_test.cpp`, `tools/test_setup_intel.py`;
clean content merges: `include/maya/kernels/glm_batch.hpp`, `serve/server.py` (the 3-line `not in ("metal","intel")`
gpu_list gate + telemetry intel flag), `serve/telemetry.py` (the `_WinIntelGpu`/`_IntelDrm` monitor classes),
`serve/web/turbo-core.js` (the Neptune scene text), `setup.py` (the oneAPI/oneMKL checks),
`src/hy4/hy4_vision.cu` (#1368 fix), `src/ik2/ik2_draft.cu`, `src/ik2/ik2_iq_tables.h`,
`src/kernels/cuda/glm_batch.cu` (the MFMA twin + `mla_attn_path` hook), `src/kernels/cuda/glm_dsa_indexer.cuh`
(#1431 fix), `tests/hip/glm_prefill_attention.cpp`, `tests/ik2_off_test.cu`, `tests/ik2_tier_test.cpp`,
`tools/check_hip_compat.py`.

### The 23 conflicts, per hunk

House rule for every one: **keep ours where dev reworked the area, take theirs where it is pure upstream
behaviour**, and re-run the rename layer over what lands (its settings pass rewrites MAYA_SYCL_* etc. in
auto-merged files; --check is the gate).

Small files, hunk by hunk:

- `VERSION` (1 hunk): ours (`1.2.6-dev`); theirs' `1.1.90` never lands (house rule).
- `CHANGELOG.md` (1): block conflict of the whole version section. Ours wins the structure (the Saguaro section,
  the "kept for compatibility" notes); take theirs' new `## v1.1.89`/`## v1.1.90` blocks verbatim under the
  upstream history heading like u87/u88 did (they quote Arc numbers; brand pass leaves "Project Maya" credits).
- `README.md` (2): dev reworked the README around docs/SPEEDS.md and dropped upstream's Quality + Speeds-matrix
  sections (the u84b merge set this precedent); ours wins both hunks. Upstream's new Arc B580 speed row belongs in
  our `docs/SPEEDS.md` (manual, with the "Intel Arc preview" note), not back in the README table.
- `docs/INTEL_ARC.md` (1): one line each side - ours says "This is outside Saguaro. Saguaro's engine has no Intel
  backend", theirs updates it because that changed upstream. **Take theirs, brand-renamed**: Saguaro's own Intel
  Arc preview (from this intake) runs Inkling 2 Mini only, not DeepSeek; keep our link sentence.
- `docs/SETTINGS.md` (2): hunk 1 spans our renamed GLM settings table (dev added the expert-helper/ram-tier rows,
  renamed MAYA_ -> SAGUARO_); hunk 2 is a 684-line upstream block (DS4 RDNA2 GEMMs, indexer TCs, ...) that dev
  cut/restructured. Ours wins both; then hand-apply the v1.1.88..v1.1.90 SETTINGS delta: the IK2_* rows new or
  re-worded (`IK2_VRAM_TRACE`, `IK2_RECENT` + `IK2_RECENT_PCT` with the auto-on default, `IK2_WLEND` +
  `IK2_WLEND_CHECK`, `IK2_HEADROOM_MB`, `IK2_HOT_POOL`, `IK2_KEEP_EST`, `IK2_LANE_NUMA` re-worded, `IK2_LANE_ROWS`,
  `IK2_AHEAD` (4 on Intel-hfetch), `IK2_HFETCH`, the Intel `IK2_HOT`/`IK2_HOT_PRIOR`/`IK2_HOT_CORE` sentence), the
  `SAGUARO_GLM_PRESTAGE` re-wording, and the `SAGUARO_GLM_PREFILL_ATTN` row's new CDNA `mfma` value. The bare
  IK2_* rows go in as-is (house rule: bare IK2_* stay bare unless dev already renamed them - `IK2_LANE_NUMA` did
  on dev, see the ik2_lane.cpp hunk).
- `serve/web/chat-view.js` (1): import lines. Ours wins (dev's turbo imports `CODING_IDEAS, TURBO_DROPS, ...,
  turboToggle`, `MenuLabel`); theirs renamed the idea constant to `THREE_SCENE_PROMPT` - reconcile with the
  auto-merged `turbo-core.js` (it now defines `THREE_SCENE_PROMPT`; dev's `turbo-core.js` carries its own TURBO_*
  set): keep our imports, port the Neptune-text change into our turbo ideas surface; do not import a symbol our
  chat-view does not use.
- `src/core/glm_prefill.cu` (1): a comment block only (ours' SAGUARO_ names vs theirs' same comment + the mfma
  sentence). Ours' text + append theirs' two mfma clauses, renamed `SAGUARO_GLM_PREFILL_ATTN=mfma`; the code hunks
  (the MFMA twin's selection, `mla_mfma_supported()`) merged clean into this file.
- `src/ik2/ik2_cpu.cpp` (1): ISA detect. Ours is dev's three-level `isa_level()` **with the AVX1 tier for our
  Sandy/Ivy-Bridge Xeons** (no upstream equivalent); theirs is `9f83b529e`'s new `Form` enum + MSVC `__cpuid`
  detection + `IK2_LANE_ROWS` override for Windows/Intel. Union: keep our AVX1 level, fold theirs' MSVC path and
  the lower-form override into it; losing the AVX1 tier would strand our lane CPUs.
- `src/ik2/ik2_kernels.cuh` (2): h1 our `experts_down(..., cls, want)` signature vs upstream's per-type split +
  the `#ifdef MAYA_USE_SYCL` `xe_q8_rows_set`/`xe_attn_set` hooks - keep our signature, take the per-type
  declarations and the SYCL hooks. h2 the ggml type-id constants: take theirs (adds `kMXFP4 = 39`, `kQ2_0 = 42`,
  `kIQ3_S`, `kIQ2_S`) and keep our `kQ5_0 = 6`.
- `src/ik2/ik2_lane.cpp` (1): `numa_parts()`. Take theirs' logic (placement computed once, and skipped for a
  process confined by taskset/container CPU sets - exactly what our pr-eval notes asked to protect) but keep our
  env name `SAGUARO_IK2_LANE_NUMA` (dev renamed this one knob; do not reintroduce the bare upstream spelling).
- `src/ik2/ik2_off.cu` (1): theirs adds `off_fetch_plan_win()` (b8182120a hfetch planning); ours has nothing
  there. Take theirs (rename the launch macro), guard it with the Intel block as upstream does.
- `src/ik2/ik2_off.cuh` (1 whole-file block): the header diverged only by our renames/dev notes vs theirs' 9 new
  hfetch lines. Ours wins; port theirs' declarations at the same places (the file is inside the CUDA/HIP
  compile for all backends - the hfetch decls must not sit outside their guard for NVIDIA builds).
- `src/ik2/ik2_tier.hpp` (1): the `IK2_TIER_ORDER` comment gains `"looped" 2` (95f7398b1) - take theirs' line,
  keep our SAGUARO_ mention spelling.
- `tools/ik2_fit.py` (1 whole-file block): dev rewrote the file (Inkling 2 Small + Strata packs, AMD reserve,
  our wording); upstream's change here is ca6337556's 4-line Intel delta. Ours wins; the Arc fit delta is not
  ported (no Arc card in the fleet; open question).
- `tests/ik2_kernels_test.cu` (7): union. Take theirs' grown decode/reference/mixed/N tables (16 types incl.
  Q2_0/MXFP4) and the `#ifdef MAYA_USE_SYCL test_xe_q8/test_xe_attn` calls; keep ours' Q5_0 coverage and the
  `SAGUARO_IK2_PASCAL` block (hunk 7's tail) - our P40 test surface.
- `CMakeLists.txt` (2): h1 (mm3 arch message + the whole ik2 arch block): ours' renamed message line wins, take
  theirs' new SYCL/ik2 build block after the rename decisions of section 3 (our ik2 target is `saguaro-ik2`; the
  new `maya_sycl_runtime`/`maya-onemkl` helper targets follow the kept-names convention, section 3). h2: our
  `saguaro-qfn` external-project block stays untouched by the merge's intent; take theirs' union hunk (the
  `cmake/glm_dsa.cmake` include + the MSVC+SYCL `/arch:AVX512` VNNI/VBMI fixup).
- `tests/ik2_mail_test.cu` and `tools/test_port_portability.py` (modify/delete: deleted in HEAD, modified by
  v1.1.90): dev's tree has never carried these two files (no path touched in first-parent history since the
  merge-base); theirs' changes are one line each (`ik2_mail_test` bump, `__builtin_LINE` in the portability
  check). **Keep them deleted** - u87/u88 did the same; the portability-check change is moot for us since the
  check lives in our CI differently.

The four files with real work:

- `saguaro.py` (14 hunks; upstream's `maya.py` Intel + Ling-parity blocks vs dev's setup rework - qfn family,
  T4/RDNA refusal wording from the review findings, drafting options, bench harness): per hunk - (1)
  `select_build_backend`: ours, add the `"intel": "build-sycl"` entry under our exe names; (2) the 183-line
  Intel block (`INTEL_MODELS_ONLY`, oneAPI lines, `check_intel_pc`): take theirs, hand-renamed, under our
  `check_metal_pc`; (3) `check_pc` ik2 refusal: ours (review finding 2's Linux wording) plus theirs' hy4-on-
  Windows clause is theirs' block - keep ours; (4) metal rebuild targets: ours; (5) the "loading takes" setup
  texts: ours + theirs' one Intel line; (6) the bench harness: ours (our plan_prompts/plan_parallel work), port
  the `S.intel_gpus()` selector where bench runs; (7) Intel model default + `INTEL_MODELS_ONLY` fail: take
  theirs' port; (8) `write_config_ik2`: ours (our `ik2_drafting`/`ik2_default_drafting` shape), take the
  `ngpu`/`--gpus` clause if our version lacks it; (9) the 35-line vram/amd/intel setup block: port into our
  `setup_ik2`; (10) the not-built refusal texts: ours + the Intel clause; (11) the 435-line upstream setup
  section (drafter/tokenizer/vision steps + Intel guards): ours wins (dev's drafter/vision step functions), port
  the `if intel:` guards; (12) `--backend` choices: union - add `intel`; (13) `--check` model pick for
  Intel-without-`--model`: take theirs' line; (14) the Metal line + new Intel "can run" line: both.
- `serve/model_pull.py` (3): dev redesigned the catalog (fit notes, cards/ram_gb read here, our `Q.IK2_QUANTS`
  with the Strata packs). Ours wins all three; port only the backend-gating shape (`backend not in ("hip",
  "metal", "intel")` on the hy4 downloads, `_nvidia_ccs(backend)` parameter, the discrete-Arc filter) - not
  theirs' `DS4_OTHER`/`GLM_EXL3`/cyber-frost listing block, which our catalog already covers its own way.
- `serve/models.py` (2): h1 union: keep ours (the qfn family branch) and add theirs' new
  `family == "ik2" and cfg.get("backend") == "intel"` branch (draft none, images False); theirs' hy4/ling
  branches conflict with our diverged hy4 (elastic) state - ours stands for those families. h2: take theirs
  (discrete `SU.intel_gpus()` for the models page), it layers over our line cleanly.
- `src/ik2/ik2_main.cu` (51) and `src/ik2/ik2_kernels.cu` (65): the two hardest, and the bulk of the real merge
  work. Theirs brings: the Windows pin-budget tier planning (fc8b16766, inside `_WIN32` guards), the
  IK2_RECENT/WLEND/HOT_POOL/KEEP_EST tier + calibration machinery and the `"looped"` tier order (main.cu hunks
  13/26/27/35/42/43/44/45/49/50), the `IK2_VRAM_TRACE`/allocation rework (392dd473b), the Intel guard blocks
  (ca6337556 - prompt expert batching, hfetch, Q2_0/MXFP4 read paths), and in kernels.cu the whole
  `714c47067` per-type kernel instantiation split. Ours brings: the elastic-ctx VMM pools and `kv_take`
  (hunk 45's ours side), lane parity + `g_two` split work, `SAGUARO_IK2_HOST_STAGE`/`SAGUARO_IK2_ALLOC` host
  staging, `SAGUARO_IK2_LT_STORE`, `SAGUARO_IK2_PF_GPU1=1` prompt experts on GPU 1 (hunk 17), the Pascal sm_6x
  ik2 kernels, the keepread/P125l pause machinery's READY words (i3), Strata-pack quant types in the row dots
  (kernels.cu hunks 3/4/6), and the renamed log lines. Per-hunk choice: **ours wins every hunk inside a reworked
  area** (elastic pools, split/peer hand-offs, drafting estimates, setup/load lines, log texts); **theirs' new
  feature blocks (recent staging, work-buffer lending, hot-pool, keep-est, vram-trace, per-type kernels) are
  ported forward on top of our structure**, each kept inside its own platform guard so NVIDIA/AMD Linux code
  paths stay byte-unchanged except where a default flips (recent/wlend/keep-est in the bus-fetch mode, which is
  a deliberate upstream default and needs the card rows of section 5). kernels.cu: adopt theirs' per-type
  kernel structure wholesale (it is the regression fix and the identity claim is verifiable by SASS compare),
  then re-port our Strata-pack types and Pascal kernels into it - this single re-port is where a u90-merge
  branch earns its keep; both files want a review pass that diffs our feature list (i3's keep gate, elastic
  `kv_take`, `PF_GPU1`, Pascal) against the merged result before any build is trusted.

Also worth the manager's note: none of the four pr-eval-3 take-now ports (#1412 #1413 #1417 #1428) is an
ancestor of v1.1.90 either, so a pr-take branch landed before the u90-merge conflicts the same way u88's did;
merging u90 first and re-landing pr-take-3 after (the u88 order) is the cheaper order.

## 3. The rename layer: what v1.1.89/90 adds that tools/saguaro/rename_upstream.py must map

The tool's five families (internal / settings / logprefix / names / brand, one table in `rename_rules.py`) catch
most of it without being listed - the settings pass renames a NEW upstream `MAYA_FOO` by pattern once it proves
the name reaches the environment. What the merge should expect, family by family:

**Settings pass (automatic, verify with `--check` afterwards):** the three new environment names v1.1.90 reads -
`MAYA_SYCL_PROF`, `MAYA_SYCL_GEMM` (its `mkl` value is documented in the Arc notes), `MAYA_SYCL_EVENTS` - become
`SAGUARO_SYCL_*`, plus their proven mentions (the CMake comment naming `MAYA_SYCL_GEMM=mkl`, the docs). No
collisions: no `SAGUARO_SYCL_*` exists in our tree. The `mfma` addition to `MAYA_GLM_PREFILL_ATTN` renames with
the existing row. `MAYA_USE_SYCL`/`MAYA_USE_HIP`/`MAYA_LAUNCH` are compile-time macro names our tree already
carries with the MAYA_ spelling (`MAYA_LAUNCH` is in our `ik2_off.cu` today) - not env names, not renamed, leave.

**CMake option names (leave, on purpose):** `MAYA_ENABLE_SYCL` and `MAYA_SYCL_ONEMKL` (new `option()`s). Our
CMakeLists deliberately keeps `MAYA_ENABLE_CUDA/HIP/METAL/...` (154 `MAYA_` sites today, `cmake/saguaro_old_names.cmake`
carries the compatibility story), so the new switches follow the kept convention and get no `SAGUARO_` twin -
say it in the merge commit so the rename gate does not flag them as collisions.

**New helper target names (decision + exception-list entries):** `maya_sycl_runtime` (INTERFACE target) and
`maya-onemkl` (SHARED shim, output `libmaya-onemkl.so` / the Windows delay-load names - the engine looks the shim
up by that name). Our kept-names rule holds for `maya_kernels`/`maya_mmq` (already in `rename_rules.EXC_TEXT`)
and for the engine binaries `maya`/`maya-ds4`/`maya-hy4`/`maya-mm3` (only `maya-ik2` became `saguaro-ik2`); the
two new names fit the kept family. Recommend: add `maya_sycl_runtime` and `maya-onemkl` to the exception list as
kept names; renaming them means renaming the loader strings too, for no user gain. (If the manager prefers the
saguaro- prefix for everything new, it is one table entry plus the shim's name strings - flag before the merge,
not after.)

**Log prefixes:** the added `"maya-ik2:"` strings are covered by the existing rules (the v1.1.86 NOTE pattern and
the engine-prefix table); the NEW prefix `"maya (Intel):"` (2 added sites, ca6337556's bench/monitor lines) has no
rule today - either it trips `--check` after the merge (then add the rule) or it is a hole: verify on the merged
tree, expected mapping `"saguaro ik2 (Intel):"` to match our `saguaro ik2:` prints.

**Names family:** `maya.py`/`START-MAYA.bat` text mentions in the new files (test_setup_intel.py's docstring,
model_pull comments) are rewritten by the existing rules; the path renames (`--paths`) add nothing new (no new
root-level maya file; `docs/INTEL_ARC.md` has no MAYA_ prefix; `include/maya/sycl_compat/` stays under our kept
`include/maya` path). **Manual, not in any rule: `tools/test_setup_intel.py` does `import maya` / `self.maya` /
`maya.HIP_ARCHS`** - our module is `saguaro.py`; no NAMES rule rewrites a bare `import maya` (and it must not
globally - the `maya.*` browser keys stay by exception). Hand-port the import in the merge, and consider a narrow
rule for `^import maya$` under `tools/test_setup_*` so the next upstream setup test does not slip through.

**Bare IK2_* names:** every new knob keeps its bare upstream spelling by house rule (the u88 sweep's convention):
`IK2_HFETCH`, `IK2_RECENT`, `IK2_RECENT_PCT`, `IK2_WLEND`, `IK2_WLEND_CHECK`, `IK2_HEADROOM_MB`, `IK2_HOT_POOL`,
`IK2_KEEP_EST`, `IK2_LANE_ROWS`, `IK2_VRAM_TRACE`, `IK2_TIER_CACHE_MIN`, `IK2_TIER_POOL_MIN`, `IK2_AHEAD_HOST`,
`IK2_ATTN_MMA`, `IK2_XE_Q8(_ROWS)`, `IK2_XE_ATTN`, `IK2_XE_TILES(_AVG)`, `IK2_TEST_XE_*`, `IK2_MEM_LOG`,
`IK2_HOT_PRIOR`, `IK2_HOT_CORE` - all absent from our tree today (collision sweep run: nothing). One dev
exception to apply by hand: `IK2_LANE_NUMA` is `SAGUARO_IK2_LANE_NUMA` on dev (step 2's ik2_lane.cpp hunk), so
upstream's hunk and its SETTINGS row must land under our renamed name; check the merged SETTINGS table for a bare
`IK2_LANE_NUMA` row sneaking in.

Brand family: the v1.1.89/90 CHANGELOG and README prose ("Maya now runs on Intel Arc...", "the Maya-L model")
stays Maya-branded under the existing rule (upstream history below the Saguaro section); the `maya.py` code
comments' "Maya's Intel backend" ride in as plain comments - the brand pass is .md-only and that is fine.
