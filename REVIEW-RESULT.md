**FIX-FIRST** (manager) - merge conflicts with today's dev, see MERGE-RESULT.md; otherwise MERGE (review round 3 below).

**The manager's card-batch-8 item is resolved** (manager, CARD-RESULT-batch8.md): the code side is in (797b0f838, re-verified in rounds 2 and 3 below); the mortar
rerun stays the manager's - this box has no AMD card.

# G11 code review, round 3 (local agent) - Hy4-Flash on AMD (HIP)

MERGE-WITH-NITS

Scope: `git diff 2a887fe2d974bd4191dcccce3db01c8f148ea130..HEAD` (17 commits: the offer and the vision FP16 fallback,
the two review rounds and their fixes, card batch 8's result with the hipBLASLt reservation + GPU-opened line, and the
round-2 nit fix 4d9dd5ccf) against PLAN-g11-hy4-hip.md / REPORT-g11-hy4-hip.md / FIX-REPORT.md /
CARD-RESULT-batch8.md. Nothing blocks the merge; the one open gate is the manager's mortar rerun.

## The previous round, closed item by item

- NIT (the always-true `pr.name != nullptr`) - FIXED (4d9dd5ccf), verified at HEAD: both branches of the GPU-opened
  block now test `have && pr.name[0] != '\0'` (hy4_model.cu:1995, :2000), the CUDA branch's form the review named.
  Re-verified by the sm_75 rebuild and the gfx1201 syntax compile of the changed file (runs below).
- Finding 3 (gfx908 joins gfx1030's GemmEx question) - CLOSED as the report's card-test item 9 (3753d5b9c):
  REPORT-g11-hy4-hip.md:113-117, and its references check out (`HIP_ARCHS_WAVE64` carries gfx908 at saguaro.py:127;
  the MI100 card rows are README.md:128 and :206; the auto at hy4_vision.cu:392 is gfx906/gfx10xx only).
- Finding 2 (the CUDA-visible GPU-opened line) and finding 4 (no automated cover of the HIP-only paths) - NOT
  CHANGED, as read in round 2 and said so in FIX-REPORT.md's round-2 section; they stay as INFO 2 and 3 below.

## Findings (round 3, by severity)

1. NIT - src/hy4/hy4_model.cu:1991: the HIP branch still guards the arch with `pr.gcnArchName != nullptr`, but
   `hipDeviceProp_t::gcnArchName` is `char gcnArchName[256]` (hip/hip_runtime_api.h:233) - the address of an array is
   never null, the same always-true test 4d9dd5ccf just removed from `pr.name` in this same block (it missed this
   twin, three lines above the fix). Behaviour as written is right (`have` short-circuits first, and a real HIP
   properties read always names the arch); the only reachable difference is a read that succeeds with an empty arch
   name, which prints `GPU0 opened: <name>, , 16.0 GB ...` (the empty `", %s"`) instead of leaving `archb` at "".
   `pr.gcnArchName[0] != '\0'` closes it the way the name line was closed.
2. INFO (CUDA-visible, log-only, and asked for) - src/hy4/hy4_model.cu:1983-2004: the "GPU%zu opened: <name>,
   <arch>, <x> GB total, <y> GB free" line prints on CUDA starts too. It is the card's own ask
   (CARD-RESULT-batch8.md:15); one `fprintf(stderr)` + `fflush` each, nothing on the READY/GEN stdout, the CUDA
   compute path byte-identical, a CUDA start log just gains one line. Held as read, unchanged.
3. INFO (test coverage) - nothing automated exercises the HIP-only paths: `ds4_lt::prepare` (ds4_lt.cu:152-165,
   called at hy4_model.cu:1907), the GPU-opened line, and the vision FP16 auto (hy4_vision.cu:385-393). They are
   proven here only by the gfx1201 syntax compiles (3 of 3, re-run below) and the CUDA stub build; the CUDA unit
   tests never reach them (no GPU). The mortar rerun is their first real run; REPORT items 1, 8 and 9 say what the
   logs must show (:88-93, :109-117). Unavoidable on this box; unchanged from round 2.
4. INFO (64 MB when the prompt Lt is off) - `prepare` is gated by ds4_lt's own switch (`lt::available()`,
   ds4_lt.cu:151, DS4_LT at :97-100), not by the engine's separate `HY4_LT` prompt switch
   (hy4_model.cu:4675-4678): `HY4_LT=0` with DS4_LT unset still reserves the handle + 64 MB workspace at plan time
   (ds4_lt.cu:128) although no Lt product will run. Harmless and in the safe direction (the plan then charges itself
   ~64 MB less), but on the 16 GB card that is 64 MB the expert fill no longer sees - card item 7's `--reserve-gb`
   check can notice it. Not a defect: no way to make the reservation *cheaper*, only equal-or-smaller plans.
5. INFO (API footgun) - `prepare(dev)` tags and properties `dev` (ds4_lt.cu:132-133) but `hipMalloc` allocates the
   workspace on the *current* device (:128); the sole caller does `cudaSetDevice(devs[i])` right before
   (hy4_model.cu:1900 -> :1907), and ds4_lt.hpp:37-40 says "the current one with -1". Correct as used; a second
   caller that passes a non-current device would put the workspace on the wrong card.
6. INFO (report docs) - REPORT-g11-hy4-hip.md:73-77 prints the HIP syntax check's command with `--rocm
   ../saguaro-q1-g3-hy4-elastic/scratch/rocm`, a copy that no longer exists (round 1 noted the G3 worktree lost it);
   this box's current copy is `../toolchains/rocm-7.1-syntax` (what rounds 1-3 actually used). The report is the
   historical record as run - only flagging that its printed command no longer runs as written.
7. INFO (paths/secrets) - CARD-config-mortar.json commits the card box's absolute paths (its exe/pack/log at :3,
   :28-29, :40, `/opt/rocm-7.1.0/lib` at :49, `/opt/llm/models/...` at :45): the mortar run's artifact record, with
   no secret in it (no api_key anywhere in the diff) and no code line of the repo reads those paths. No added code
   line anywhere in the diff has a path outside the repo.

## Generated file, locks, threads - re-read at HEAD

- Generated file: `git log 2a887fe..HEAD -- serve/qfn_engine.py engines/qfn/` is empty (0 commits) - the extractor
  rule is intact, nothing to regenerate.
- Locks: `prepare` (ds4_lt.cu:157-162) takes `d.mu`, copies the store under `g_mu`, releases `g_mu`, then
  `init_dev` - the same `d.mu` -> `g_mu` order as `run()` (:182-187) and the store-write (:274); `init_dev`/
  `load_saved` take neither (:103-142); no nested acquire of one lock, `g_mu` never held across a GPU call.
  `init_dev` is idempotent under `d.mu` (`d.tried`, :126-127), so prepare-then-run initialises once.
- Ordering: `lt::set_store` runs in `load()` at hy4_model.cu:3854-3856 before any `plan()` call (:3949, :3975,
  :4019), and `plan()` device-inits once (`if (G.empty())`, :1895), so the reservation sits inside the device loop
  (after `cudaSetDevice`, before the `cudaMemGetInfo` the plan sizes on, :1900-1909) and reads the same
  lt-picks.txt the lazy path did. CUDA/CMake legality: the live section needs `__HIPCC__` + the per-source
  `MAYA_HIPBLASLT_AVAILABLE` the HIP-only block sets (ds4_lt.cu:6/31, CMakeLists.txt:822-825); the CUDA stub
  `prepare` returns false (:333) and `available()` is false, so hy4_model.cu:1907 calls nothing there.
- Threads and stdout: no new thread in the diff; all new prints are single `fprintf(stderr, ...)` calls
  (ds4_lt.cu:129, hy4_model.cu:1994/1999, hy4_vision.cu:397-398), one with an `fflush`, never on the engine's stdout.
- Behaviour OFF, byte-identical: CUDA with no env set - `f16` false, the old BF16 `cublasGemmEx` branch
  (hy4_vision.cu:373-374), `w16` a no-op (:669), no new line (:397-398); the T4 layout's `HY4_VISION_F16=1` takes the
  same FP16 branch as ever; the new CUDA-visible `HY4_VISION_FP16` alias is a second name nobody sets by default,
  documented (docs/HY4-FLASH.md:54-58) and accepted since round 1. HIP cards with matrix BF16 (gfx1100/gfx1151/
  gfx1201/CDNA 3-4) compute `need=false` (:389-393) and keep the BF16 path bit-for-bit. The FP16 machinery now
  compiled for HIP is the CUDA T4 production path unchanged (same kernel :168-177, same GEMM branch :368-372);
  hip_compat maps every new spelling (`CUDA_R_16F`/`CUBLAS_COMPUTE_32F`/`CUBLAS_GEMM_DEFAULT_TENSOR_OP`/
  `cublasGemmEx` cublas_v2.h:25/51/62/40, `cuda_fp16.h` -> `hip/hip_fp16.h` cuda_fp16.h:2, `cudaDeviceProp`/
  `cudaGetDeviceProperties` -> the HIP ones cuda_runtime.h:41/83; `strncmp` via the file's `<cstring>` :8).
- Offer: `NO_ENGINE` has no hip cell at all (saguaro.py:781-789) and `family_unavailable` reads it with `.get`
  (:8934, no KeyError); Windows keeps "Linux only" for hy4 on any backend (:8939-8940). Inline calls (not a test
  run): `family_unavailable("hy4","hip")` None on Linux / "Linux only" on Windows; `family_fit` four gfx1201 +
  92 GB -> "glm", one -> "qfn", four T4s cuda -> "hy4" (:8920's `backend != "hip"` is what keeps the four-card
  recommendation NVIDIA); the AMD `--check` line lists all six models and emits no "; not yet:" clause
  (:10347-10352); `check_pc("hy4")` on Linux hip runs on to `check_hip_pc` (saguaro.py:1811-1817, which gates cards
  by the HIP arch lists, not by family). `hy4_fit` gfx cards take the plain layout - `args []`, `env {}`, 32768,
  `measured` False, speeds "" (inline; hy4_fit.py:21-23, :61, :66) - and the T4 layout is byte-for-byte the old one.
  The Models page's AMD row (serve/model_pull.py:199-203) can never mark hy4 recommended. The offer's pins in
  tools/test_setup_amd.py, tools/test_setup_hy4.py and serve/test_new_engines_ui.py match all of this (read).
- House: 17 commits, none with Co-Authored-By / Claude-Session / Assisted-by lines.

## Runs (one at a time; no servers, no GPUs)

- Build: `ninja -C scratch/build-g11-hy4 saguaro-hy4` + the five test targets - "no work to do": the sm_75 tree is
  current at HEAD (4d9dd5ccf touched only hy4_model.cu and the fix round rebuilt).
- HIP syntax check gfx1201 (the rocm-7.1-syntax toolchain): the three changed `.cu` files -
  `src/hy4/hy4_vision.cu`, `src/hy4/hy4_model.cu`, `src/hy4/ds4/ds4_lt.cu` - **3 of 3 HIP compiles clean**.
- The plan's unit tests, one at a time: `hy4_plan_test: ok`; `hy4_populate_test: ok`; `hy4_ring_test: ok`;
  `hy4_kernels_test` and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0.
- `serve.test_server` - **Ran 197 tests, OK** (via `-m unittest serve.test_server`; note, pre-existing and outside
  this diff: `python -m serve.test_server` runs only 183, because the mid-file `unittest.main()` at
  serve/test_server.py:3569-3570 exits before the classes defined after it load - the 197 the reports quote is the
  module loader's count, reproducible).
- Inline (not the plan's modules): the offer/fit calls above, all matching the pins. The offer's own test modules
  (test_setup_amd, test_setup_hy4, test_new_engines_ui, test_docs_new_engines) are outside the plan's named set -
  verified by reading their pins and by those calls, as in rounds 1-2.

## Card test

REPORT-g11-hy4-hip.md's nine-item RX 9070 XT list stands as the one to run (its item 1 pins what 797b0f838 must
show, items 8-9 the gfx1030/gfx908 GemmEx questions); round 3 adds nothing to it. The round's only code ask is
finding 1's one-character-class fix at hy4_model.cu:1991, cosmetic, not worth holding the merge or the rerun for.
