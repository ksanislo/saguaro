**FIX-FIRST is resolved** (manager, CARD-RESULT-batch8.md): the code side is in (797b0f838, checked below); the mortar
rerun stays the manager's - this box has no AMD card.

# G11 code review, round 2 (local agent) - Hy4-Flash on AMD (HIP)

MERGE-WITH-NITS

Scope: `git diff 2a887fe2d974bd4191dcccce3db01c8f148ea130..HEAD` (12 commits: the offer and the vision FP16 fallback,
the review round and its fixes, card batch 8's result with the hipBLASLt reservation fix) against
PLAN-g11-hy4-hip.md / REPORT-g11-hy4-hip.md / FIX-REPORT.md / CARD-RESULT-batch8.md. Findings by severity; none
blocks the merge - the only open gate is the manager's card rerun.

## The previous round, closed item by item

- FIX-FIRST (CARD-RESULT-batch8.md:9-14, the hipBLASLt OOM 9 s into the load) - FIXED as far as a CUDA-only box can
  go (797b0f838); checks below. REPORT-g11-hy4-hip.md:88-93 now pins what the rerun's log must show (the GPU-opened
  line naming the 9070 XT, the Lt reservation before the plan).
- Finding 1 (the dangling "; not yet:" clause) - FIXED (5e1eb72ce): saguaro.py:10349-10352 emits the clause only
  while something is still not offered. Verified by direct call: Linux hip now ends "..., Hy4-Flash, Inkling 2 Mini
  (docs/AMD_SAGUARO.md)." with no empty clause; the Windows shape still lists "not yet: Qwen3.8-Flash-Next
  (saguaro-qfn), Hy4-Flash, Inkling 2 Mini". Nothing pinned the old text (grep: "not yet: " hits only this line).
- Finding 2 (the Windows refusal's `--backend hip` hint) - FIXED (46ecd533f): saguaro.py:1808-1809 now says "or AMD
  GPUs on Linux (--backend hip)". No pin on the old string.
- Finding 3 (`HY4_VISION_FP16` honoured on CUDA) - NOT CHANGED, as accepted; docs/HY4-FLASH.md:54-56 says so plainly.
- Finding 4 (the gfx1030 FP16-vision auto run) - FIXED as card-test item 8: REPORT-g11-hy4-hip.md:109-112, naming
  the `VB`-check failure mode.
- Finding 5 (is_amd running into the constants) - FIXED (59a966d88): tools/hy4_fit.py:24-26, blank line before
  `T4_GROUP`.
- Finding 6 (the Models-page row's English) - FIXED (742444d90): serve/model_pull.py:156-157 "but its engine builds
  for AMD (HIP) too"; the pin at serve/test_new_engines_ui.py:323 ("four 16 GB NVIDIA cards") still matches.

## Findings (round 2, by severity)

1. NIT - src/hy4/hy4_model.cu:1995: the HIP branch guards the name with `pr.name != nullptr`, but
   `hipDeviceProp_t::name` is `char name[256]` (hip/hip_runtime_api.h:112) - the address of an array is never null,
   so the test is always true. Behaviour is right as written (`have` short-circuits first and a failed properties
   read prints "GPU"); the CUDA branch at :2000 already has the correct form (`pr.name[0] != '\0'`) - use it in both.
2. INFO (CUDA-visible, log-only, and asked for) - src/hy4/hy4_model.cu:1983-2004: the new "GPU%zu opened: <name>,
   <arch>, <x> GB total, <y> GB free" line prints on CUDA starts too, not just HIP ones. It is the card's own ask
   (CARD-RESULT-batch8.md:15, "Print the device name + free VRAM at the start"): one `stderr` fprintf + fflush
   (nothing on stdout - the READY/GEN protocol is untouched and serve/server.py parses no such line), placed after
   the `cudaMemGetInfo` the plan reads and printing that same figure; the CUDA compute path stays byte-identical,
   a CUDA start log just gains one line.
3. INFO (card-test scope) - src/hy4/hy4_vision.cu:392: the FP16 vision auto fires on gfx906 / gfx10xx only. gfx908
   (CDNA 1, MI50/MI60) is a supported HIP arch too (saguaro.py:127, `HIP_ARCHS_WAVE64`) and has no matrix BF16
   either - its tower keeps the BF16 `cublasGemmEx` (hy4_vision.cu:391-394), so the same hipBLAS-without-BF16-GemmEx
   mode that REPORT item 8 names for gfx1030 is possible there, and no card-test item covers it. The scoping is
   inherited verbatim from upstream #1153 (docs/triage/TRIAGE-upstream-prs-20261124.md:63, "pre-sm80/gfx906"), so
   this belongs to the report's open Q1 (what GemmEx really supports per arch), not to a regression: one `need`
   clause or one line in the card-test list closes it.
4. INFO (test coverage) - nothing automated exercises the two new HIP-only paths: `ds4_lt::prepare` at plan time
   (src/hy4/ds4/ds4_lt.cu:152-165, called at src/hy4/hy4_model.cu:1907) and the GPU-opened line are proven here
   only by the CUDA stub build, the gfx1201 syntax compiles and the CUDA unit tests, which never reach them
   (no GPU). The mortar rerun is their first real run - the same box that caught the OOM. Unavoidable here; the
   report's card-test items 1 and 8 say what to look for.

## The card batch 8 fix, read closely (797b0f838)

- The diagnosis holds against the code: `hipblasLtCreate` + the 64 MB `hipMalloc` were made lazily at the first
  product (the `!d.tried` block inside `run()`, now ds4_lt.cu:188 -> `init_dev`), and the load runs a warm-up prompt
  after the plan has filled the card - a late OOM in the library, exactly the card's line 9. The fix moves that
  first use to `prepare()` at the device init loop, before the `cudaMemGetInfo` the plan sizes itself on
  (hy4_model.cu:1903-1909).
- Locks: `prepare` (ds4_lt.cu:157-162) takes `d.mu`, copies the store path under `g_mu`, releases `g_mu`, then
  `init_dev` - the same `d.mu` -> `g_mu` order as `run()` (:182-187) and the store-write (:274); `g_mu` is never
  held across a GPU call; no nested acquire of either. `init_dev` is idempotent (`d.tried` under `d.mu`), so
  prepare-then-run initialises once. `off()`/`available()` take no lock and are called unlocked, as before.
- Ordering with the picks store: `lt::set_store` runs in `load()` at hy4_model.cu:3854-3856, before any `plan()`
  call (:3949, :3975, :4019), so `init_dev`'s `load_saved` at prepare time reads the same lt-picks.txt the lazy
  path did - the store's picks still load.
- Device and fallback: prepare is called after `cudaSetDevice(devs[i])`, so the workspace lands on that device;
  a device without hipBLASLt says so once at the start and every later `run()` returns false cheaply (`!d.live`,
  :189) with `lt_on` unchanged - the hipBLAS fallback is the same products path as before. `DS4_LT=0` or a build
  without hipBLASLt: `available()` is false (ds4_lt.cu:151, stub :332), nothing is reserved, nothing printed.
- CUDA: the whole live section is compiled out (`#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)`,
  :6/:31; stub `prepare` returns false, :333), so `lt::available()` at hy4_model.cu:1907 never calls it - the CUDA
  binary's only diff from base is the log line of finding 2. Verified by the sm_75 rebuild.

## What else holds (re-checked against HEAD)

- Offer: `NO_ENGINE` has no "hip" cell (saguaro.py:781-789), `family_unavailable` reads it with `.get` (:8934, no
  KeyError); `family_unavailable("hy4","hip")` is None on Linux, "Linux only" on Windows (verified by direct call);
  `check_pc("hy4")` on hip runs on to `check_hip_pc` (saguaro.py:1811-1817). `family_fit` keeps the four-card
  recommendation NVIDIA-only via `backend != "hip"` (:8920-8923) - inline: four gfx1201 + 92 GB -> "glm", four T4s
  -> "hy4". `hy4_fit.layout` gives gfx cards the plain layout - `args []`, `env {}`, context 32768, `measured`
  False, speeds "" (inline + the pin at tools/test_setup_hy4.py:154-165); the `is_amd` short-circuit at
  tools/hy4_fit.py:61 is what keeps `int("gfx1201")` from raising, and the T4 layout is byte-for-byte the old one
  (inline). The config writer takes `lay["env"]` (empty for AMD), saguaro.py:9214.
- The offer's tests really pin it: tools/test_setup_amd.py (:72-83 nothing marked off / hy4 does not stop,
  :93-95 four rx9070 -> glm vs four T4s -> hy4, :99-108 unavailable None / Linux-only, :110-119 the plain refusal
  moved to the Windows shape), tools/test_setup_hy4.py:154-165 and :233-240, serve/test_new_engines_ui.py:347-348
  (offered-not-run fit line + the Inkling suffix - matches serve/model_pull.py:199-203, whose AMD path can never
  mark hy4 recommended).
- Behaviour OFF, byte-identical: CUDA vision - the removed `#if`s excluded only HIP, the f16 branch is behind the
  runtime flag, the stderr line keeps its condition, and the unset-env path never touches the new code
  (hy4_vision.cu:383-395); HIP cards with matrix BF16 (gfx1100/gfx1151/gfx1201/CDNA 3-4) get `need=false` -> BF16
  and no new line. The vision FP16 machinery that does run under HIP is the CUDA T4 production path unchanged
  (same kernel, same in-place staging at hy4_vision.cu:669, same GEMM branch :369).
- HIP legality of the new lines: `cuda_fp16.h` -> hip_compat's hip_fp16.h (the F16 helpers `to16` uses),
  `CUDA_R_16F`/`CUBLAS_COMPUTE_32F`/`CUBLAS_GEMM_DEFAULT_TENSOR_OP`/`cublasGemmEx` -> the HIP spellings
  (hip_compat/cublas_v2.h:51/62/68/73), `cudaDeviceProp`/`cudaGetDeviceProperties` -> the HIP ones
  (hip_compat/cuda_runtime.h:41/83), `strncmp` via the file's existing `<cstring>` (:8).
- Threads and stdout: no new thread anywhere in the diff; both new prints are single `fprintf(stderr,...)` calls
  (:129, hy4_model.cu:1994/1999) with an `fflush`, never on the engine's stdout.
- Generated file: `serve/qfn_engine.py` and all of `engines/qfn/` have no commit in the range (`git log` over both
  paths is empty) - nothing to regenerate, rule intact.
- Docs match the code: README.md:67/:72/:334, docs/AMD_SAGUARO.md:13 (the table stays in step with NO_ENGINE as its
  header requires), docs/HY4-FLASH.md:54-56 and :143-146 (the per-card FP16 rule matches hy4_vision.cu:392;
  "Windows and Mac: not built" matches the WIN refusal at :8939).
- House: no absolute path in any added code line (CARD-config-mortar.json's /storage and /opt/rocm entries are the
  card box's own artifact paths, like the sibling CARD files; no secrets anywhere - the config has no api_key);
  12 commits for the numbered steps, no Co-Authored-By / Claude-Session / Assisted-by lines.

## Runs (one at a time; no servers, no GPUs)

- Build: `ninja -C scratch/build-g11-hy4 saguaro-hy4` rebuilt `ds4_lt.cu` (stale against HEAD from the last round)
  and linked clean - the sm_75 object now matches HEAD.
- HIP syntax check gfx1201 (the rocm-7.1-syntax toolchain): `tools/hip_syntax_check.py` over the three changed
  files, one run each - `src/hy4/ds4/ds4_lt.cu`, `src/hy4/hy4_vision.cu`, `src/hy4/hy4_model.cu`: 1 of 1 clean
  each, 3 of 3. (The unmodified hy4 set was 5 of 5 in the fix round and no touched file changed since.)
- `scratch/build-g11-hy4/hy4_plan_test` - ok; `hy4_populate_test` - ok; `hy4_ring_test` - ok; `hy4_kernels_test`
  and `hy4_experts_test` under `CUDA_VISIBLE_DEVICES=` - "no GPU, skipped", rc 0; the five test targets were
  already up to date (ninja no work).
- `serve.test_server` - Ran 197 tests, OK.
- Inline (not the plan's modules): `family_unavailable`, `family_fit` (hip: four rx9070 -> glm; cuda: four T4s ->
  hy4), `hy4_fit.layout` (gfx plain / T4 measured) and both shapes of the `--check` AMD line, all matching the
  pins. The other Python modules the report ran (test_setup_amd, test_setup_hy4, test_new_engines_ui,
  test_docs_new_engines) are outside the plan's named set - their subjects verified by reading the pins and by
  these calls instead.

## Card test

REPORT-g11-hy4-hip.md's RX 9070 XT list is the one to run, and its item 1 now pins what 797b0f838 must show. Add
finding 3's one line: a gfx908 box, if anyone has one, is a second gfx1030-style GemmEx question for the vision
tower.
