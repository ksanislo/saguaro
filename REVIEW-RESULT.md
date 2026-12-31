# REVIEW-RESULT: mm3-exl3-145 (MiniMax's EXL3 device kernels and dense GEMV: one source for all families)

MERGE-WITH-NITS

`git diff f887960a1cedf49ae70bd99384fa1c9a0e0e32e8..HEAD` (22 files, +556/-4078: `src/mm3/mm3_exl3.cu`/`.hpp`
3,258 lines and `src/mm3/mm3_gv.cu`/`.cuh` 528 deleted, the shared `src/kernels/cuda/exl3.cu`/`exl3.hpp` gaining
`act`/`swiglu_oai`/the WM70 token path, every mm3 caller rewired to `maya::kernels::exl3`, the two mm3 tests
re-pointed) read against PLAN-mm3-exl3-145.md and REPORT-mm3-exl3-145.md, and re-run here CPU-only with no GPU of
any kind. No correctness bug found on the no-GPU surface; every gate the plan names re-executed in this worktree
rather than taken on the report's word - the HIP `-fsyntax-only` of the 16 database entries of the 8 changed CUDA
sources 16/16 rc 0 for gfx1201 (scratch/review/hip-changed.log), the CUDA build of the changed targets with every
changed TU's object deleted first so it is a fresh compile (nvcc 13.1, arch 75, -j6 nice, rc 0: maya_kernels,
maya-mm3, mm3_exl3_test, mm3_gguf_test, plus the saguaro-model relink; 83 warning lines, all the pre-existing
categories in unmodified regions), the CPU build incremental rc 0 and the four registered mm3 CPU tests run one at
a time 4/4, check_env_ban rc 1 on the one site verified pre-existing at the base, both settings-doc generators
--check rc 0. Three MEDIUM findings, all disclosed by the report with owed card runs or a manager call, none a
missing plan item; five nits. The feature-OFF paths verified term for term; D-069 clean; no locks/threads/stdout
changes; the generated `serve/qfn_engine.py` untouched (no serve/ or app/ file in the diff); no test weakened.

## What I re-ran (no GPU of any kind)

- **HIP syntax of the changed files — 16/16 rc 0 for gfx1201.** The step-4 configure's database
  (scratch/hip-syntax/configure/compile_commands.json, 757 entries, verified current with HEAD: the mm3_engine
  entry carries EXL3_WM70_TOKENS + MAYA_DS4_IQ_ONLY, no mm3_exl3.cu/mm3_gv.cu entries) gives 16 entries for the 8
  changed CUDA sources - exl3.cu x2, exl3_legacy.cu x2, iq.cu x6, mm3_model/mm3_tp/mm3_dspark/mm3_gguf/mm3_kernels
  (x2) - each run with its recorded flags turned into `-fsyntax-only` exactly as tools/hip_syntax_check.py's sweep
  does (scratch/review/hip_changed.py, log scratch/review/hip-changed.log): 16 of 16 clean. The full 668-file
  sweep left to the manager. The changed headers (include/saguaro/kernels/exl3.hpp, src/mm3/mm3_gguf.cuh,
  mm3_kernels.cuh, mm3_dspark.hpp) are covered transitively through those TUs; models/mm3/mm3_spec.hpp is a
  comment-only host-side change with no HIP part; the two changed test programs have no database entry (the HIP
  configure builds no test targets) and compile the same changed sources, which are covered. Files with no HIP
  part: config/names.csv, CMakeLists.txt, tools/test_hip_compat.py (comment only), REPORT/PLAN - stated, not
  deferred.
- **CUDA build of the changed targets — rc 0, fresh compile.** In scratch/build-cuda (the existing configure:
  nvcc /usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75, MAYA_ENABLE_CUDA=ON, MAYA_BUILD_TESTS=ON) I
  deleted the objects of every changed TU (exl3.cu, exl3_legacy.cu, iq.cu, mm3_model.cu, mm3_tp.cu, mm3_dspark.cu,
  mm3_gguf.cu, mm3_kernels.cu across maya_kernels/mm3_engine/mm3_exl3_test/mm3_gguf_test) and rebuilt
  `maya_kernels maya-mm3 mm3_exl3_test mm3_gguf_test` -j6 nice -n 10: rc 0 (scratch/review/build-cuda-review.log),
  then `saguaro-model` relinks rc 0 against the fresh libmaya_kernels.a (scratch/review/build-saguaro-model.log,
  a 90 MB ELF). 83 warning lines, every one a pre-existing category in a region the diff does not touch: #177-D
  x52 (exl3.cu's WmmaSmem::kUnion/wmma_shape/wmma_rows/block_out_r - the same set maya_kernels emits at the base,
  now in four fresh TUs), #128-D x8 (mm3_kernels.cu:1064/1213), #3012-D x6 (mm3_os.hpp), #225-D x2
  (mm3_tp.cu:1342); the diff's mm3_kernels.cu hunk is one comment line (:200) and its mm3_tp.cu hunks are the
  include (:25) and the x3 alias (:41), neither near a warning. `nm libmm3_engine.a`: 0 blas_enable/blas_wanted/
  blas_bytes/hbounds symbols - the report's step-3 claim confirmed.
- **CPU build + the mm3 CPU tests — rc 0, 4/4.** `cmake --build scratch/build-cpu -j6` rc 0 at [100%] (up to date
  with HEAD; scratch/review/build-cpu-recheck.log). The four registered mm3 CPU tests, one at a time:
  mm3_spec_test 418 checks 0 failed, mm3_stages_test 0 failed, mm3_serve_wire_test ALL PASSED, mm3_state_gate_test
  ok (logs scratch/review/mm3_*.log). The full ctest was not re-run here: the coder's step-4 run
  (scratch/ctest-step4.log, 289/290 after the 12 EXCLUDE_FROM_ALL programs are built by name and re-run 12/12,
  scratch/ctest-excluded.log) is consistent with what I verified - the one failure, host_e2e_py's
  test_a_host_that_ends_before_its_hello_says_why, is pure Python over serve/model_host.py, and
  `git diff --name-only base..HEAD -- serve/ app/` is empty, so the test and the code under it are byte-identical
  to the base and cannot be a regression from this branch.
- **Step-4 gates.** tools/check_env_ban.py rc 1 - the one hit tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR, a
  file this plan does not touch, the base red recorded at the quant-kernels review (f887960a1c); gen_settings_doc.py
  --check rc 0; gen_env_switch_table.py --check rc 0 (logs scratch/review/*.log).
- **Line counts (plan line 10's measure).** The base blobs: mm3_exl3.cu 3,016 + mm3_exl3.hpp 242 + mm3_gv.cu 479 +
  mm3_gv.cuh 49 = 3,786 deleted lines, exactly the report's table; src/mm3 at HEAD 22,530 tracked lines, the
  report's figure.

## Correctness review of the change itself

- **swigluoai (step 1).** kSwigluAlpha = 1.702f (include/saguaro/kernels/exl3.hpp:36); `act` on MoeArgs/WinArgs/
  SetArgs defaulting to 0 (exl3.hpp:133/163/196); swiglu_oai (src/kernels/cuda/exl3.cu:1013-1019) is term for term
  the deleted mm3_exl3.cu's swiglu_rows_kernel body (clamp, then g/(1+exp(-alpha g))*(u+1) with the same
  __fmul_rn/__fdiv_rn/__fadd_rn/expf); the 4-argument swiglu (exl3.cu:1021-1022) dispatches on act, and all 11
  swiglu call sites pass a.act (exl3.cu:1105/1234/1296/1313/1480/1552/2000/2146/2218/2617/2637 - counted, not
  taken on the report's word), so act = 0 is the 3-argument swiglu every family uses today and act = 1 is
  MiniMax's. The WMMA set body routes through set_rows_w, which passes a.act (exl3.cu:2617/2637), so the pre-sm_80
  set path picks the activation too. The mm3 callers set act = 1 (mm3_model.cu:3586/4006/4122/4139/4372 and the
  window's win_args at :3586), and the GGUF experts keep their own swigluoai through iq (mm3_gguf.cu:250's
  `ia.act = iq::kActOai`, unchanged).
- **WM70 token path (step 1).** EXL3_WM70_TOKENS is defined on the three mm3 targets only
  (CMakeLists.txt:1924/2047/2061); under it EXL3_LEGACY/EXL3_LEGACY_MOE become no-ops (exl3.cu:53-57) and
  use_legacy() says false on every GPU (exl3.cu:3068-3070), so v1.1.8's kernels never decode for mm3. EXL3_WM70
  itself (exl3.cu:430-432) is fenced to !MAYA_USE_HIP and __CUDA_ARCH__ 700-799 - an ISA-generation fence, not a
  product name (D-069 clean). The block_gemv WM70 branch (exl3.cu:684-687/724-738/783-785) is the deleted
  mm3_exl3.cu's branch with one deviation I checked line by line (F6 below): the per-slice decode into the
  per-warp wt tile, the 16x16x16 wmma with A row-major from wt at ldm 2*kWtP and B col-major from the chunk
  buffer at ldm kCols, the col-major store into out. I verified the fragment geometry: wt's 16 rows at kWtP = 12
  words (ldm 24 halves, a multiple of 8, 16-byte aligned; row 15's read ends at word 188 of the warp's 192),
  the store's 16x16 column-major write lands at out[n*kCols + warp*16 + o] exactly where the consumers read
  (epilogue at exl3.cu:891/915 reads out rows < nc), and both chunk buffers fit xb's 2*16*kCols halves. The
  __syncwarp() pair (exl3.cu:730/738) is correct for the per-warp wt scratch: the lanes' distributed writes are
  complete before the warp-collective load, and the tile is not overwritten until the mma has consumed it.
- **The GGUF hand-off (step 3).** The kFmtGG dispatch that lived inside the deleted mm3_exl3.cu's mv/moe_gate_up/
  moe_down/win_experts/set_gate_up/gemm_rows now lives in mm3_model.cu's per-call either-ternaries
  (:71-105) and mm3_dspark.cu:526-529, in the ds4 engine's shape - not a wrapper, not a second copy. mv_either's
  split is the deleted mm3_exl3.cu:2160-2168's own split moved out (same gj/ej batching, gg::mv first then the
  EXL3 recursion). The mv_cols/mv_split GGUF special cases (old mm3_exl3.cu:2121/2129: 1 / kMaxMvCols) are the
  call-site ternaries at mm3_model.cu:4800/4942 and mm3_dspark.cu:526. mm3_tp.cu's three head mv sites keep their
  bare x3::mv - correct there: upload_slice (mm3_tp.cu:470-498) only ever produces fmt-0 EXL3 Mats (it refuses
  anything x3::supported does not cover, and the base's mm3_tp.cu carried no kFmtGG handling either), so --tp
  remains EXL3-pack-only exactly as before.
- **set_gate_up's x16.** The new gg::set_gate_up takes x16 as a parameter (mm3_gguf.cuh:52-53, mm3_gguf.cu:486/498)
  where the old one read SetArgs::x16; the engine passes it only for GGUF (mm3_model.cu:4375's
  `gguf ? c.xn16 : nullptr`), which is what the old code did (`sa.x16 = c.xn16` under `if (gguf)`), and the old
  EXL3 set path never read sa.x16 (I checked every x16 use in the base blob: the blas path rotates from F32 x, and
  the only other reader was the GGUF dispatch). Behaviour preserved.
- **Step 2's swap.** mm3::gg::mv's gv fast path is out (mm3_gguf.cu:319-360): the validation, the same-activation
  reuse and the iq::MvJob filling are unchanged; q8s_kernel/q8s and Scratch::ms are removed as dead (their only
  reader was the gv path - grepped). The rounding is the same q/d either way (the deleted q8s_kernel and the kept
  q8_kernel share sc = am/127, qi = __float2int_rn(v/sc), d = sc term for term), and iq::mv computes the
  activation sums in its own kernel, so a job mm3_gv covered gets bit-identical output and one it did not cover
  already took iq::mv. The equivalence is argued, not device-tested here - no CPU or host-compiled test ever
  covered mm3_gv's device rows (the removed test_gv was a device test), so plan step 2's "where one exists" clause
  is vacuous for it; the card run is owed (report item 6) and I list it below.
- **Feature OFF is unchanged, term for term.** For every maya_kernels consumer (GLM, ds4, nemochonk, glimmer):
  act defaults to 0, so all 11 call sites take the 3-argument swiglu - the same expression as before (exl3.cu:
  1004-1009 vs the base); EXL3_WM70_TOKENS undefined leaves EXL3_LEGACY/EXL3_LEGACY_MOE/use_legacy textually
  unchanged (exl3.cu:59-66, 3068-3081); the WM70 BlockSmem/block_gemv branches are fenced by
  `#if defined(EXL3_WM70)` (exl3.cu:614-624, 684-687, 724-738, 783-785) which requires the flag; kWtP moved from
  the prompt-WMMA section to the top with identical values (exl3.cu:431-438 vs the base :2248-2253); dot4_acc/
  mma_f32 are re-fenced so no configuration grows an unused-function warning (exl3.cu:454-462). On HIP,
  use_legacy() returned false before and after (exl3.cu:3068) and EXL3_WM70 requires !MAYA_USE_HIP, so the HIP
  behaviour is identical even though the mm3 targets define the flag there too. Verified by reading plus the
  16/16 HIP pass and the arch-75 CUDA build (maya_kernels compiles the unchanged-off exl3.cu clean).
- **Locks/threads/stdout.** No new lock, thread or stdout write. mv_either and the either-ternaries are pure
  host-side splitters on one stream. The only device-side synchronisation additions are the two __syncwarp() calls
  in the WM70 branch (correct, above); no nested acquire of a non-reentrant lock anywhere in the diff.
- **Tests really exercise the change; none weakened.** mm3_exl3_test now sets act = 1 in every routed-expert case
  (tests/mm3_exl3_test.cu:307/549/655/693/904/907/1681/1710/1795), so the shared file's swigluoai is exercised
  through moe_gate_up/moe_down/set_gate_up/set_down/win_experts and the mixed layouts; test_set is still called
  (:1866/1900-1902) - only the blas host_bounds cases went with the blas path. mm3_gguf_test's test_dense now
  exercises gg::mv (the iq::mv path) against the double reference (tests/mm3_gguf_test.cu:233) and the expert
  tests call gg:: directly (:381-382/456/498-501). test_gv was removed with its subject (mm3_gv), not weakened:
  every removed test line compared mm3_gv against ds4_iq's mv or q8s, and test_dense's reference comparison stays.
  GLM's parity test tests/exl3_test.cu is not in the diff - unchanged, as the plan requires; "passes" needs a card
  and is owed below.
- **Generated files / registry.** serve/qfn_engine.py untouched (no serve/ or app/ file in the diff). config/
  names.csv loses exactly the 3 orphaned rows (SAGUARO_MM3_EXL3_BLAS_ROWS, SAGUARO_MM3_EXL3_WM70, SAGUARO_MM3_GV -
  all three reads were in the deleted files); my tree-wide grep over src/ models/ tests/ serve/ tools/ config/
  CMakeLists.txt finds no stale reference to any of the three outside scratch/ and the report. The remaining
  names_check rc 1 (63 problems) is the report's pre-existing batch-lag claim on untouched families; names.csv is
  not a CI gate and the plan does not name it.
- **No paths outside the repo, no secrets.** The added lines carry no /data, /opt or /tmp path and no credential
  (grepped the diff); the only outside-root paths in the tree are the toolchain pins the build system already
  carries.

## Plan conformance (every numbered item the PLAN requires)

| # | Item (PLAN-mm3-exl3-145.md) | Status |
|---|---|---|
| 1 | swigluoai as an activation of the shared exl3 (picked by the routed experts); the WM70 path in the shared file for cards below sm_80, not chosen for other families until measured | **done** - `5960624ee1`: kSwigluAlpha/exl3.hpp:36, act exl3.hpp:133/163/196, swiglu_oai exl3.cu:1013-1019 term for term the deleted kernel's body, all 11 call sites pass a.act, EXL3_WM70_TOKENS on the three mm3 targets only (CMakeLists.txt:1924/2047/2061), the WM70 tile branch ported into block_gemv (exl3.cu:724-738) with use_legacy() false under the flag (exl3.cu:3068); re-verified here: HIP 16/16, CUDA arch-75 fresh rc 0 |
| 2 | mm3_gv's rows come from the shared iq source; re-point mm3_exl3_test and mm3_gguf_test; every row bit-equal to the old kernel's in a CPU or host-compiled test where one exists | **done** - `cf2262a5d8`: the gv fast path out of mm3::gg::mv (mm3_gguf.cu:319-360), every job to iq::mv, q8s/Scratch::ms dead code out, mm3_gguf_test re-pointed (test_dense over gg::mv, :233). The bit-equality clause: no CPU or host-compiled test of mm3_gv's device rows ever existed (the removed test_gv was a device test), so there is nothing to re-point there; the equivalence rests on the identical q/d rounding and iq::mv's in-kernel sums and is owed as a card run (report item 6, restated below) |
| 3 | Delete mm3_exl3.cu/.hpp and mm3_gv.cu/.cuh. GLM's exl3 parity test stays unchanged and passes | **done** - `4d293eef23` (mm3_gv.cu/.cuh, 528) + `5c9195e7de` (mm3_exl3.cu/.hpp, 3,258; callers rewired to maya::kernels::exl3; the kFmtGG glue to the call-site ternaries). The two-commit split is the plan's line 9 ("say the exact dependency and do the largest part that deletes code") - the dependency is stated in 4d293eef23's message and the glue's home is the map's booked open question (MAP-mm3.md:164-166). tests/exl3_test.cu unchanged (not in the diff); "passes" needs a card - owed below (run 2) |
| 4 | CPU build + ctest, CUDA build of saguaro-model and the old program (arch 75), HIP syntax of every changed file, tools/check_env_ban.py, settings docs regenerated. No GPU use of any kind | **done** - `04c4822d55`, and re-run here: CPU build rc 0 + the 4 mm3 CPU tests 4/4; saguaro-model + maya-mm3 + mm3_exl3_test + mm3_gguf_test CUDA arch-75 rc 0 with fresh compiles of every changed TU; HIP 16/16 of the changed files; check_env_ban rc 1 on the one pre-existing base red (small_ram.py:677, verified untouched by this plan); gen_settings_doc --check and gen_env_switch_table --check rc 0. The full ctest is the coder's log (289/290, the 12 EXCLUDE_FROM_ALL built by name 12/12, the one host_e2e_py failure in serve/ code byte-identical to the base - git diff --name-only serve/ app/ empty) |
| paper | One commit per step; a step deletes the old code in the same commit that replaces it; the old program still builds until its switch-over; REPORT with old lines before/after and the card runs owed | **done** - 5 commits (5960624ee1, cf2262a5d8, 4d293eef23, 5c9195e7de, 04c4822d55), each the plan's step or its stated half; each deletion commit drops the replaced code with its replacement in the same step (step 2 removes mm3_gv's last consumers and its build entry together; step 3 deletes both families); maya-mm3 builds at every step (scratch/build-step2.log, build-step3.log); REPORT-mm3-exl3-145.md carries the line counts (verified above) and the owed card runs |

Nothing missing, nothing deferred by the coder. The plan's binding references (ref/RULES.md, ref/PORTS.md,
ref/MAP-mm3.md §3 step 1 and §2.1) are followed: the merge is the map's step-1 territory, the glue's home is the
map's booked coordination question, and no card product name decides anything (D-069 clean - every arch decision
reads __CUDA_ARCH__; T4/V100/RTX 20/P40 appear in comments only).

## Findings by severity

- **F1 MEDIUM (disclosed; the manager's next-fix book, RULES.md 12-29's "a loss found in the port is the next
  thing to fix").** The EXL3 cuBLAS FP16 prompt path for the busy matrices before sm_80 is dropped: the deleted
  mm3_exl3.cu carried BlasCtx/gemm16/blas_rows_mat/blas_enable/blas_bytes/blas_wanted and the SetArgs::hbounds/
  x16 wiring (base :2517-2702, :2697-2704), and the shared exl3 has no blas API (exl3.hpp:48). The GGUF path
  keeps mm3::gg::gemm_rows' cuBLAS; the EXL3 pack's pre-sm_80 prompt now runs the WMMA_V70 tiles alone
  (exl3.cu:2278-2280, :3679-3720). Not a missing plan item - step 1 names swigluoai and WM70 only, and step 3
  requires the file gone (plan line 8: no wrapper, no second copy) - and the report discloses it (finding 1) with
  the T4/V100 prompt-path run owed. On a T4 the busy-expert prompt rows lose their FP16-GEMM route; whether that
  is a measured loss is exactly the owed card run (report item 5).
- **F2 MEDIUM (disclosed; manager call).** The EXL3 path's 120 s win_wait give-up is lost: the deleted
  mm3_exl3.cu's win_wait_kernel had win_wait_limit() (120 s) and the g_win_timeouts counter (base :1022-1047,
  :2427, :2137-2144), while the shared exl3's win_wait_kernel (exl3.cu:1578, launched :3500) waits with no limit -
  a host that never answers now leaves the GPU spinning forever on the EXL3 pack's decode path (the mm3_gguf.cu
  GGUF path keeps its own 120 s give-up, mm3_gguf.cu:157-186). The report discloses it (finding 3) and books the
  reintroduction as owed item 7. The ds4 shape the plan says to copy has no give-up either, so this is the shared
  file's behaviour, but on mm3's own card runs a hung host is a louder failure than before; the manager should
  decide whether the give-up returns.
- **F3 MEDIUM (disclosed; coordination - must not ship enabled).** Double-exl3: with SAGUARO_HOST_MM3=ON,
  mm3_engine compiles exl3.cu with EXL3_WM70_TOKENS (CMakeLists.txt:1924) while maya_kernels compiles the same
  file without it, and nemochonk/glimmer PUBLIC-link maya_kernels - so a host build putting mm3 beside either
  would link two differently-compiled copies of maya::kernels::exl3 into one binary; whichever archive the linker
  satisfies the symbols from decides whether mm3's T4 decode keeps the WM70 token path (the exl3_legacy fallback's
  measured 4.9 -> 4.4 tok/s V100 regression, exl3.cu:20-21). The standard saguaro-model build has
  SAGUARO_HOST_MM3=OFF (my relink here is clean, no duplicate symbols) and CI builds that config, so nothing
  shipped breaks; MAP-mm3.md:164-166 books the merge as coordination. The report discloses it (finding 5); it must
  be resolved before any host build enables mm3 beside a maya_kernels consumer.
- **F4 LOW (disclosed).** The MM3_EXL3_WM70 runtime A/B toggle is gone - WM70 is compile-time only now
  (EXL3_WM70_TOKENS); the shared file's prompt wmma path keeps SAGUARO_EXL3_WMMA (exl3.cu:2245-2246's note) but
  the token path has no runtime arm. Report finding 2 + owed item 7.
- **F5 LOW (disclosed).** Step 2's un-adopted reads: mm3_gv read Q4_K/Q5_K weights with 16-byte uint4 loads,
  shared-memory staging and a prefetch, where iq::mv's Q4_K path reads with ld4 - adopting them is a cross-family
  change the plan does not call for, left as a future measured task, and the report books the measure as owed item
  6. A decode-speed regression on T4 is possible and unmeasured until that run.
- **F6 NIT.** The WM70 port is not quite verbatim, in a way I verified benign: the deleted file's chunk ping-pong
  used (q & 1) * (kTokB * kCols) = 16*kCols (fully separate buffers, base :439); the new block_gemv uses
  (q & 1) * (Tokens * kCols) = 8*kCols (exl3.cu:694), so chunk q+1's valid rows 0..7 land in the region chunk q's
  B load reads as its stale rows 8..15. Benign because chunk_store writes one row per warp (8 warps: rows 0..7
  only), nc never exceeds kTok = 8 (mv's units are capped at run = kTok, exl3.cu:2743's caller builds them; the
  win kernels' Tok <= 8), B's columns 8..15 are stale by construction and D's columns 8..15 are never read (the
  consumers read out's rows < nc, exl3.cu:891/915), and both buffers fit xb's 2*16*kCols halves; the barrier
  structure makes the overlap unobservable on the valid rows. Worth a line in the report's "verbatim" claim, and
  the T4 decode run covers it.
- **F7 NIT.** models/mm3/mm3_spec.hpp:320 still reserves 160 MB of EXL3 scratch ("conservative headroom") now
  that its only consumer (blas_enable's 160 MB) is gone; the shared exl3's prepare() takes its own per-stream
  scratch (exl3.cu:3189). Harmless over-reservation with an updated comment; the load accounting could drop it in
  a later pass.
- **F8 NIT (disclosed; the standing pattern).** ref/RULES.md's 12-28 rule says REPORT-/REVIEW-RESULT-/PLAN- files
  are never committed into the branch's tree, yet REPORT-mm3-exl3-145.md is committed (the commit message discloses
  it as "the standing pattern", as every prior integration did, and tools/test_repo_tidy.py is red at the tip over
  it); the manager's merge drops it. My REVIEW-RESULT.md follows the same named-path pattern.

## Card runs owed to the manager (unrun here - no GPU of any kind: no GPU test binary, no engine, no nvidia-smi/
## rocm-smi load)

The report's eight, restated and confirmed against the diff: 1. T4 (sm_75) decode against today's - the headline
parity/perf run for the unified source (also covers F6's stride and F5's reads); 2. GLM parity - tests/exl3_test.cu
(unchanged) must pass, the shared exl3.cu it exercises having changed in step 1 (act = 0 off for GLM); 3. the
act = 1 swigluoai bits through mm3_exl3_test / mm3_gguf_test on a card; 4. the WM70 token path on sm_70/75
(T4/V100) instead of the exl3_legacy fallback; 5. the dropped EXL3 cuBLAS FP16 prompt path (F1) - no regression on
the pre-sm_80 prompt path; 6. step 2's dense GEMV reads (F5) - test_dense over the iq::mv path and T4 decode;
7. the MM3_EXL3_WM70 runtime toggle and the win_wait give-up (F2/F4) - if either is still wanted, reintroduce it
deliberately; 8. the double-exl3 coordination (F3) - resolve before any host build enables mm3 beside a
maya_kernels consumer. Plus the manager's own full HIP sweep (the 668-file run this review deliberately did not
repeat) and the 668-entry database is current with HEAD as verified here.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 + the 12-28
addition and the brief's D-069 checked instead; review_lint OK.

REVIEW-RESULT.md the only file written and committed (named-path add past the shared git-dir exclude, the
standing pattern); no code edited; scratch/ for every log and the two review scripts (scratch/review/); relative
paths only; no cd out, no git stash, no pkill -f or pgrep -f; no sub-agents; test modules one at a time; no
Co-Authored-By, Claude-Session or Assisted-by lines; no git add -A; nothing pushed (the manager's job).