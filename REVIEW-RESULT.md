# REVIEW-RESULT-sm80-paths-audit

FIX-FIRST

The audit itself is sound: its path table, the A/B/C guard classes, the §4 smem and §5 alignment criteria and the
fix list were re-verified independently across all seven engines (~50 file:line citations spot-checked; every
load-bearing one reproduces — the `_qfn_archs 75` hardcode and its ExternalProject flow, the qsa_select.cu
trap/gate/attr chain, the C-class ptxVersion gates, the empty-below-800 no-op kernels, the pdsa/q4k_mv 149/144-160 KB
auto-disable on sm_86/89/120, mm3's ≥70 arch filter, the llama.cpp pin, the PTX+SASS gencode, and the
image_arch.hpp / cuda_runtime.h facts on `saguaro/q1-qsa-tc-sm86`). But the report's compile-results section — the
plan's explicit "report warnings/errors" deliverable — contradicts the report's own logs: §0's "0 errors; 1
pre-existing host-side warning", §6's "0 warn" cells and "compile clean" understate what those very logs record,
~317 (sm_86) / ~318 (sm_89) nvcc+gcc diagnostic lines across the 202 files, 215 of them #128-D "loop is not
reachable", including a #63-D shift-count diagnostic at qsa_select.cu:2413 — the topk prefix path of the audit's own
focal file — and 147 at native_mmvq.cu:1259. The cause is a harness bug the report did not catch:
scratch/compile_engines.py:41 counts only the literal `warning:` (gcc format) and is blind to nvcc's
`warning #NNN-D:` diagnostics; the per-target summaries (compile-sm86.log's `warning_lines=0`) propagated into §6.
The compile run itself was genuine and clean on the error side — this review recompiled qsa_select.cu for sm_86 and
sm_89 and glm_batch.cu for sm_86 with the recorded flags: rc=0, the same two qsa_select.cu warnings the log carries,
object sizes byte-identical to the build tree. Every warning class is benign (unused code, dead loops at some
template instantiations, a deprecated volatile, partial virtual overrides, a missing-return lambda) and none of them
changes an A/B/C verdict or the fix list — but the record must say what the logs say. One HIGH, one MEDIUM, three
LOWs, three INFOs; the fix is a bounded REPORT-sm80-paths-audit.md amendment (warning inventory + wording + the
citation corrections + the stale qsa-tc-sm86 status note). No code change is owed.

## Scope of the diff

The brief's range `ec20e9978..HEAD` carries 362 commits. The task's own contribution is one: `dede89a5c`
(REPORT-sm80-paths-audit.md, +299, no code). The first 361 (`ec20e9978..d4762a34c`) are the fast-forward onto the
plan's base — the already-reviewed-and-shipped release history (ple-auto-oom, rc2, ple-auto-oom2 and its review
f85d416c7 inside the range, rc3, rc4, the bl37b steps, the Metal work, rc5 = d4762a34c, the arch14 inventory and its
review 68754bc77 inside the range) — the same convention the previous reviews recorded (f85d416c7: "the first 354
are the fast-forward..."; 973a40937: "the first 361 are the fast-forward and already-reviewed work"). The report's
§0 records the base (release/1.3.5 = d4762a34c) and the fast-forward. This review's scope is `dede89a5c` and the
verification of its claims against the tree.

`git diff --stat d4762a34c..HEAD`: one file, REPORT-sm80-paths-audit.md, 299 insertions, 0 deletions. No code, no
build files, no tests, no serve/, no generated file. The brief's code-change checks are therefore N/A with evidence
(see Hygiene). `src/glm` does not exist (src/ = artifact core ds4 hy4 ik2 kernels ling metal mm3 platform prefill
program spec strata_fmt) — the report's open question 1 is confirmed; its treatment (the top-level maya engine =
src/kernels/cuda + src/core + src/program) matches the plan's intent. engines/ = qfn only.

## What was verified (file:line)

### The report's central claim — the qfn hardcoded-arch crash site (verified; one citation error, LOW-1)

- Top-level CMakeLists.txt:2586 `set(_qfn_archs 75)`; the block (:2579-2654) seeds 75 and overrides it only when
  every entry of `_maya_archs` is pre-Turing (:2589-2597, :2622-2631), passing `-DCMAKE_CUDA_ARCHITECTURES=${_qfn_archs}`
  to the qfn_engine ExternalProject (:2647). An sm_80+ card's list leaves it at 75 → an sm_75-only image → the
  device-CC-gated TC kernels run the baked-in trap. The crash story is real. (The report attributes the hardcode to
  "engines/qfn's CMakeLists.txt:2586" — wrong file; LOW-1.)
- engines/qfn/src/kernels/cuda/qsa_select.cu: mma_tf32 trap :238 (helper :236; report :235 — drift), the <800 trap
  comment :219, block_scores_tc_kernel :247 ✓ exact, s75_mma :365/trap :371 (report :366), block_scores_sm75_kernel
  :386 (report :387), the cluster's <900 trap :1763 ✓, qsa_block_scores_tc :2143 ✓ exact, the device-CC gate with
  the sm75 fallback :2195 ✓ exact, cudaFuncSetAttribute :2237 ✓ exact, qsa_block_topk_cluster :2286 ✓ exact,
  `fa.ptxVersion >= 90 && fa.binaryVersion >= 90` :2307-2308 ✓ (the C-class pattern to copy is real).
- The branch fix is real: `saguaro/q1-qsa-tc-sm86`'s engines/qfn/include/strata/core/image_arch.hpp (kSm80Image = 80,
  image_sm80_or_newer, sm80_kernel_selected) ✓; the H-1 premise is true on this base:
  include/maya/hip_compat/cuda_runtime.h declares cudaFuncSetAttribute (:165) but no cudaFuncAttributes /
  cudaFuncGetAttributes ✓. The cross-branch commits exist: 8f266928b, a297c7200, 7c1dffb73, 973a40937 ✓ — but see
  MEDIUM-1: 128974084 (FIX-REPORT) closed H-1/M-1/M-2 at 14:12:19 -0800, 66 minutes before this report's 15:18:23.

### The C-class gates and the B-class no-op/trap sites (spot-checked across all seven engines)

- qfn: moe_fused.cu:655 `fa.ptxVersion < (d.cc >= 80 ? 80 : 75)` ✓ exact; moe_fused_iq.cu:1220 `ptxVersion < 75` →
  false ✓ exact; qsa_prompt_attn.cu cp_async16 :564/trap :567 ✓, prompt_attn_i8_kernel :584 ✓, imma16832 trap :1164
  ✓, prompt_attn_i8v3_kernel :1222 ✓, the SAGUARO_PROMPT_ATTN_IMMA gate :2542 ✓ exact (the cc<70 refusal is :2483,
  report :2485 — drift); prefill/kernels.cu gr_upmix host :2544 ✓, the device major≥8 gate :2565 (report :2564),
  gr_upmix_cuda_kernel `#if __CUDA_ARCH__ >= 800` :2366 with no #else → empty below ✓ (the silent-garbage class B is
  real), gdn_rec_kh_kernel :758 (report :759) with STRATA_GDN_CP_ASYNC :726-730 and the real plain-copy fallback
  (gdn_cp4 :731-737) ✓ class A, gdn_keyhead_ok :861 ✓; fused_gr.cu cp_async16 :931 gated ≥800 (:928) with the float4
  #else ✓, gr_down_multi_kernel :313's 80 KB (8 tokens × 2560 × 4 B) opt-in-capped + cudaFuncSetAttribute
  (:1086-1118) ✓, gr_down_staged_kernel :979 ~10 KB/token with attr past 48 KB (:1120-1134) ✓ — class A holds, but
  the report's kernel lines for this row are wrong (LOW-2); qsa.cu qsa_attend_kernel :439 + attr :684 ✓;
  sampler.cu sampler_greedy_cluster_kernel :219 (report :220) + ptx/binary ≥90 :1220-1221 ✓; verify_kernels.cu
  gpu_stamp_kernel :1661 + the ≥90 checks :1733/:1761 ✓; iq_kernels.cu (qfn) gemm_iq_f16_grouped_kernel :6176
  (report :6175) ✓; mmq_nvfp4_w4a4.cu w4a4_probe_kernel :25/:39 ✓.
- maya: glm_batch.cu mla_attn_mma_kernel :1499 ✓ + mt_mma `#if >= 800` :1488 with no #else → no-op below ✓ (the
  instruction is mma.sync m16n8k16 at :1489, the report says "m16n8k8" — LOW-3) + fits() :2675 ✓; dsa_score_tc_kernel
  :2461 ✓ + major≥7 :2546 ✓; glmd_batch.cu index_score_wmma_kernel :341 ✓ + the Pascal trap :347 ✓ + sw_attr_ok
  :1658-1670 ✓; glm_fast.cu mvc_mma_q8_0 :1674 ✓ / mvc_mma_q4_K :1760 ✓ both `#if >= 800` with no #else → empty
  below ✓, mma_arch :1926 ✓ / mma_ok :1945 ✓, mla_split_mma_kernel :3534 ✓ (gate :3538, no #else) + mla_mma_on
  :6563 ✓ + MLA_MMA_SMEM :3511 ✓; glm_dsa_indexer.cuh mma16816 :620/trap :622 ✓; glm_prompt_dsa.cuh cp_async16 :91 +
  traps :95/:102/:110/:119/:124 ✓ + score_smem :38 ✓; glm_prompt_dsa_engine.cuh device_ok :21 ✓ (major≥8 && optin ≥
  need, with the stderr message — the sm_86/89/120 auto-disable is real); glm_dense_mv.cuh q4k_mv_kernel :142/trap
  :144 (report :151 — LOW-3), the major≥8 cap :391 ✓, launch_t's opt-in gate + message :333-352 ✓ (the report's §4
  cites :391 as the "opt-in gate"; :391 is the major gate — LOW-3); exl3.cu mv_kernel :803 ✓ / moe_gate_up_kernel
  :995 ✓ / moe_down_kernel :1032 ✓ / win_gu_kernel :1116 ✓ / win_down_kernel :1160 ✓, the EXL3_TC/WM70/F32 same-body
  tiers :412/:553/:563 ✓ class A, tc::mma16816 :1663 `#if >= 800` with no #else → no-op below ✓, use_legacy :2989 ✓,
  mma_supported :3587 ✓; iq_kernels.cu (maya) gemm_iq_f16_grouped_kernel :1060 ✓.
- ds4: ds4_kernels.cu index_score_tc_kernel :1101 ✓ + the <750 trap :1375 ✓ + the smem/regs comment :1378-1380 ✓,
  sparse_attn_mma_kernel :2416 ✓, sparse_attn_v7_kernel :4549 ✓, v7t4 :4777+ ✓, attn_v7_now :5020 ✓, attn_mma_now
  :5090 ✓, pdl_on :3937 ✓ (the report's path column says ds4_pdl.cuh; the device-side pdl_wait/pdl_trigger are there,
  :19/:24 — LOW-3); ds4_iq.cu set_tc_kernel :1234 ✓ + traps :1238/:1240 ✓ + tc_ok :1573 ✓; ds4_gguf.cu
  mx_set_tc_kernel :1009 (report :1008) ✓ + trap :1013 ✓ + tc_ok :1384 ✓ + major :1401 ✓.
- ik2: ik2_kernels.cu attn_flash_f16_kernel :1366 ✓, kFaSmem/kFaSmem75 :1262/:1264 ✓, the trap region :1107-1117 ✓,
  the wgmma helpers :1274-1320 ✓, arch_class :7748 ✓, need_class :7797-7799 ✓, need_class(75, "attn_flash") :7947
  (report :7957 — that is the cudaFuncSetAttribute line; §4's attr cite :7966 — LOW-3), fa_wgmma :7918 ✓ + the
  comment :7917 ("a 9.x GPU of a build with sm_90a" — the "not fixable by a version check" claim is sound);
  ik2_draft.cu set_head_q8 :1166 ✓ + `head_tiles = major >= 8` :1174 ✓ exact; the Pascal stubs ik2_pascal.cu ✓.
- ling: ling_kernels.cu mla_dec_wmma_kernel :1376 ✓ + the #else empty arm :1628-1631 ✓ exact, mla_dec_wmma_hg_kernel
  :1649 ✓, mla_dec_wmma_tile_ok :1986 ✓, mla_dec_hg_ok :2030 ✓, kMlaKs = kMlaK + 8 = 584 :1360/:1640 ✓.
- hy4: hy4_kernels.cu attn_tc_kernel :1525 ✓ + trap :1530 ✓ exact, attn_flash_kernel :1683 ✓, attn_tc_on :3475 ✓;
  hy4_model.cu:8773's host warning ✓ verbatim in the log (gcc -Wreturn-type) — but its device-side twin #940-D sits
  in the same log, uncounted (HIGH-1).
- mm3: mm3_exl3.cu EXL3_TC :304 ✓ / EXL3_WM70 :314 ✓ (gated ≥800 at :303), block_gemv :424 ✓ same body,
  tc::mma16816 :1260 no #else → no-op below ✓, mma_supported :2653 ✓ + mma_now's cache :2433-2434 ✓; top-level
  CMakeLists.txt:1177-1193 the `_mm3_archs` ≥70 filter ✓ exact.

### §4 (smem) and §5 (alignment)

- Q8G_MAX_SMEM native_mmvq.cu:2968 ✓ exact + the check :3041 ✓ exact (48 KB cap, no attr needed ✓); s2_gemv_fast.cu
  MAX_SHARED_HALVES :41 ✓ exact ("8 KB of shared" comment ✓).
- §5's constants: kFaLd = kFaD + 8 = 136 ik2_kernels.cu:970 ✓ (272 B ✓); MT_LD = MT_KV + 8 = 520 glm_batch.cu:1455
  ✓ (1040 B ✓); MLA_ROW = MLA_KV + 8 = 520 glm_fast.cu:3508-3509 ✓; kMlaKs = 584 ✓; kKRow = kKey + 8 = 136 halves =
  272 B glm_prompt_dsa.cuh:31 ✓; AP = 136 — exl3.cu:1661 / mm3_exl3.cu:1259 (maya/mm3; the report's "qfn AP 136
  halves" misattributes it — no AP constant in qfn's qsa_prompt_attn.cu; LOW-3). All row pads are multiples of 16 B
  on the checked sites; the "no misalignment found" conclusion stands.
- pdsa 149 KB / q4k_mv 144-160 KB vs the sm_86/89 99 KB opt-in: both gates are real (device_ok
  glm_prompt_dsa_engine.cuh:21-35 with the message; launch_t glm_dense_mv.cuh:333-352 with the message) → §4's
  "auto-disabled on sm_86/89/120" holds; the sm_80/90 opt-ins (163/227 KB) admit them ✓.

### The compile run (§6) — genuine, errors clean; the warning column is wrong (HIGH-1)

- The logs are real: scratch/compile-sm86[-target].out, compile-sm89*, compile-sm86q*, compile-sm89q* carry
  per-file "Building CUDA object" lines; the .o artifacts exist under scratch/b-sm86, b-sm89, qfn-sm86, qfn-sm89
  with mtimes 12-09 13:27 / 14:19 / 14:31 — before the 15:18 commit; the per-target summaries are in
  compile-sm86.log / compile-sm89.log / compile-sm86q.log / compile-sm89q.log.
- Counts ✓: top-level 107 .cu (37+9+2+2+20+3+2+7+5+10+10; maya_core's 2 is artifact-backed — its sm86 .out records
  only pinned.cu, device.cu.o was up-to-date from an earlier run: INFO-1), qfn 95 (59+2+1+6+21+1+5) ✓; rc=0 and 0
  errors everywhere ✓ (re-verified with `\berror\b` over every log).
- Flags ✓: flags.make CUDA_FLAGS = `-O3 -DNDEBUG -std=c++20 "--generate-code=arch=compute_86,code=[compute_86,sm_86]"`
  (b-sm86/maya_kernels; likewise compute_89 in b-sm89 and qfn-sm89) → the "every image carries build-arch PTX + SASS"
  claim ✓; CMakeCache CMAKE_CUDA_ARCHITECTURES=86 ✓ (b-sm86, qfn-sm86).
- Pin ✓: third_party/ggml/VERSION.txt == scratch/llamacpp HEAD == 3cf03257f219afbe7334045ff7c6a06ac68c627d ✓.
- Independent recompile (this review, CPU only, nvcc 13.1, the recorded flags from flags.make, nice -n 19, output
  into scratch/): qsa_select.cu sm_86 rc=0 warns=2 — the same :2370 #550-D + :2413 #63-D the log carries; sm_89
  rc=0 warns=2 (same); glm_batch.cu sm_86 rc=0 warns=0; object sizes byte-identical to the build tree's (1079704 /
  1079576 / 2368400). The logged compiles are genuine and reproducible.
- The warning column ✗ (HIGH-1). Diagnostic lines in the logs (Remark lines excluded) vs the report's "0 warn" /
  "1 warn" / "compile clean":
  - top-level, sm_86 / sm_89: maya_kernels 24 (22×#177-D, 2×#549-D — incl. glm_fast_path.cu:5845 "variable w_rq is
    used before its value is set"); maya-mm3 19 (8×#128-D mm3_kernels.cu:1061/1210, 8×#3012-D mm3_os.hpp:168,
    2×#225-D mm3_tp.cu:1312 "the format string ends before this argument", 1×#177-D); maya-hy4 15 (13 nvcc + 1 gcc:
    4×#3012-D, 2×#550-D hy4_vision.cu:454 + hy4_kernels.cu:754, 6×#177-D hy4_kernels.cu:1326/2942 + hy4_model.cu:8845,
    2×#940-D hy4_model.cu:8773 — the device-side twin of the one reported warning, plus the reported gcc line);
    maya_engine 3 (1×#177-D, 2×#549-D); saguaro-ik2 6×#177-D; ik2_kernels 3 / 4 (the sm_89 extra: #177-D
    float_to_bits unused — arch-dependent: the fp8 software fallback is unused on the ≥890 pass where the intrinsic
    is used; consistent with the report's own §3.4 fp8 row); maya-ds4 2×#177-D; saguaro-ling 5 (4×#177-D, 1×#550-D);
    maya_core / maya_prefill / maya_mmq 0 ✓.
  - qfn, identical per arch: strata_kernels 232 (207×#128-D across ~10 unique lines — native_mmvq.cu:1259 ×147, the
    `for (l = 0; l < NW - 1; ...)` partials loop dead at NW=1 instantiations; native_bf16.cu:206 ×32;
    iq_kernels.cu:5583/4140/4059/3922/3811 ×22; qsa_decode_attn.cu:561/127 ×4; dflash2.cu:313 ×2; 17×#177-D;
    3×#20199-D iq_kernels.cu:3939 + verify_kernels.cu:330; 2×#550-D; 2×#20058-D iq_kernels.cu:5198; 1×#63-D
    qsa_select.cu:2413 — `(uint32_t) d << (24 - 8 * (P - 1))`, the topk prefix path, "shift count is too large");
    strata_engine 4 (#611-D expert_source.hpp:759/1393, prefetch only partially overridden in FileExpertSource /
    ArenaExpertSource, ×2 each); strata_mmq 4 (#177-D moe_fused_iq.cu:109/1328/1336/1339, geo_flash helpers);
    strata_core / strata_kq / strata_mmq_w4a4 / strata_prefill 0 ✓.
  - Totals: ~77 (sm_86) / ~78 (sm_89) top-level + 240 qfn = ~317/~318 per arch, against the report's single
    host-side warning.
- Cause ✓: scratch/compile_engines.py:41 `warns = len(re.findall(r"warning:", ...))` — the gcc format only; nvcc's
  `warning #NNN-D:` is invisible to it, so every summary line reads `warning_lines=0` and §6's table inherits that.
  The error count is right (`\berror\b`, 0 everywhere). The report's §6 note ("The single warning is pre-existing
  and arch-independent") quotes the one gcc line verbatim — the author saw the logs and counted the wrong format.

### Sweep coverage and open question 1

- Beyond the swept directories there is no sm_80+ path-selection code the table missed: no cp.async / mma.sync /
  ldmatrix / wgmma anywhere in src/platform, src/spec, src/artifact, src/metal, engines/qfn/metal, bench or tests;
  the only `__CUDA_ARCH__` hits are the device-compile checks at src/strata_fmt/sf_codecs.h:80/87 (no arch tier).
- src/glm does not exist (see Scope) — open question 1 can be closed "confirmed"; the report's treatment of the
  top-level maya engine matches the plan's intent.

### The deferral rationale (§7) and the shipped flow

- arch_setting() saguaro.py:3099 ✓ (the cards' own compute capabilities → CMAKE_CUDA_ARCHITECTURES, never native);
  the gencode carries PTX+SASS for every build dir ✓ — so the shipped flow builds each engine for the card's own
  arch and the B class is cross-build-only exposure ✓ (the report's reasoning holds). The plan says small fixes
  "may be committed" (optional) — the decision not to commit is defensible: the one live crash site is already fixed
  on `saguaro/q1-qsa-tc-sm86` (and release/1.3.5 now contains it), 973a40937 explicitly deferred the "src/ engine
  guard" decision to the manager, and host-gate changes cannot be GPU-verified on this machine (T4 sm_75 / P40 sm_61
  / AMD / Metal only).

## Hygiene

- The brief's code-change checks are N/A with evidence: behaviour with the feature OFF / byte-identical paths — no
  code in the diff (`git diff --stat d4762a34c..HEAD` = the REPORT only); locks / nested acquires / threads /
  stdout line interleaving — no code; generated file serve/qfn_engine.py — untouched by the task's commit, and moot
  in this tree anyway (its header declares "This file is the source: edit it directly"; tools/saguaro/extract_qfn_engine.py
  does not exist here; the range's 58-line serve/qfn_engine.py change is fast-forwarded prior release work, out of
  scope per the f85d416c7 / 973a40937 precedent); tests that exercise the change — no change, and the plan names no
  test modules (read + compile-only; the report's §10 says the same); the compile is the exercise, verified genuine
  above.
- Commit hygiene clean: single commit dede89a5c, single author (Ken Sanislo), named path
  (REPORT-sm80-paths-audit.md), zero trailers (no Co-Authored-By / Assisted-by / Claude lines), the message style
  matches the house; the PLAN and REVIEW-BRIEF stay uncommitted per the shared exclude (the house way), the REPORT
  is tracked; the working tree was clean before this review.
- No paths outside the repo and no secrets in the committed file (the toolchain path /usr/local/cuda-13.1/bin/nvcc
  is fine); the scratch logs carry worktree-absolute paths only.
- This review left temp artifacts under scratch/ (gitignored): review-qsa_select.cu.sm86.o,
  review-qsa_select.cu.sm89.o, review-glm_batch.cu.sm86.o, review-w86.txt, review-w89.txt. No GPU of any kind was
  run: no CUDA/HIP test binary, no engine, no nvidia-smi; the only binaries built were nvcc compile-only object
  files under scratch/.

## Findings by severity

### HIGH-1 — the report's compile-warning claims contradict its own logs: "0 errors; 1 pre-existing host-side warning" / "0 warn" / "compile clean" where the logs record ~317/~318 diagnostics per arch

§0 ("All 107 top-level engine .cu files compile clean for sm_86 and sm_89 (0 errors; 1 pre-existing host-side
warning), and all 95 qfn engine .cu files compile clean for both arches") and §6's table ("0 warn" in 11 of the 18
target/arch cells that do carry warnings; maya-hy4's "1 warn" counting only the gcc host line) state the opposite of
what the report's own logs record: ~317 (sm_86) / ~318 (sm_89) nvcc+gcc diagnostic lines across the 202 files —
215×#128-D "loop is not reachable" (qfn: native_mmvq.cu:1259 ×147, native_bf16.cu:206 ×32, iq_kernels.cu ×22,
qsa_decode_attn.cu ×4, dflash2.cu ×2; maya-mm3: mm3_kernels.cu:1061/1210 ×8), 1×#63-D "shift count is too large" at
qsa_select.cu:2413 (the topk prefix path — the audit's own focal file), 2×#940-D missing-return at hy4_model.cu:8773
(the device-side twin of the one reported warning), 2×#611-D partial override at expert_source.hpp:759/1393,
2×#549-D incl. glm_fast_path.cu:5845 "used before its value is set", 2×#225-D format-string at mm3_tp.cu:1312,
1×arch-dependent #177-D (ik2 float_to_bits, sm_89 only), plus dozens of #177-D/#550-D unused-code ones and the
#3012-D deprecated volatile at mm3_os.hpp:168. Full inventory above. Why blocking: the plan explicitly commissions
"report warnings/errors"; the deliverable's results column is the one thing a reader acts on, and a manager closing
on "compile clean" never sees any of it — dead loops in shipped kernel bodies and a shift-count diagnostic in the
QSA selector are exactly this audit's subject matter, even though every class here is benign and none of it changes
an A/B/C verdict or the fix list (the error side is verified correct: rc=0, 0 errors, everywhere; the compiles are
genuine — independently reproduced above). Cause: scratch/compile_engines.py:41 counts only `warning:` (gcc format),
blind to nvcc's `warning #NNN-D:`; the `warning_lines=0` summaries propagated into §6. Fix (bounded, report-only):
(1) add a warning-inventory section — per target, counts + classes + the notable sites above, the ik2 arch
dependence, and the harness-regex cause; (2) correct §0's parenthetical and §6's table/notes ("0 errors; N
pre-existing nvcc/host diagnostics, all benign classes, inventoried in §X; none on an sm_80+ path-selection
decision"); (3) note the compile_engines.py:41 bug so the next run counts correctly; (4) a triage line for
qsa_select.cu:2413 (#63-D — confirm P's range keeps the shift in-bounds), the #128-D clusters (confirm they are the
NW-1 / wp≥kG dead-instantiation shapes, not a path issue), glm_fast_path.cu:5845 (#549-D) and mm3_tp.cu:1312
(#225-D). No code change is owed by the audit itself.

### MEDIUM-1 — the qsa-tc-sm86 status is stale as of the report's commit: §0 and §7 items 1-3 direct the manager at work already closed on that branch

§0 says the branch's review "is FIX-FIRST on H-1" and §7 item 1 says "Resolve H-1 ... (Blocker for that branch's
merge)" — true of 973a40937's state, but not of the branch tip at writing time: FIX-REPORT 128974084 (2026-12-09
14:12:19 -0800, 66 minutes before dede89a5c's 15:18:23) closed H-1 (the qsa_prompt_attn.cu i8v3 image guard
HIP-guarded with `#if !defined(__HIPCC__)`, the house shape), M-1 (all / all-major expand to the compiler's list
before the qfn arch filter), M-2 (the committed regression test, tools/test_qfn_cmake.py's QfnArchList running the
real block under cmake -P) and the Lows; release/1.3.5 now contains it. Fix-list items 1-3 would have the manager
redo finished work. Fix: note the FIX-REPORT (or check the branch tip before writing) in §0/§7. The report's H-1
premise — cuda_runtime.h's missing cudaFuncAttributes/cudaFuncGetAttributes — remains true on this base and was
correctly stated; only the "still open" framing is stale.

### LOW-1 — §0's central citation misattributes the file: the hardcode is in the top-level CMakeLists.txt, not engines/qfn's

"engines/qfn's CMakeLists.txt:2586 hardcodes set(_qfn_archs 75)" — the hardcode is at top-level CMakeLists.txt:2586
(the qfn_engine ExternalProject block :2560-2654, passed to the sub-build at :2647); engines/qfn/CMakeLists.txt
contains no `_qfn_archs` at all (its own undefined-arch default is 120 at :293-294). The line number is right, the
file is wrong, and a maintainer following the cite lands in the wrong file. Related nuance for §7 item 2: "they
reach set(_qfn_archs ...) verbatim today" holds only on the post-fix qsa-tc-sm86 branch — on this base
"all"/"all-major" is non-numeric → `_qfn_new` ON → no override → becomes 75 (the same bug class, different trigger;
973a40937's M-1 describes the branch's post-fix behaviour). The substance of the claim (qfn built for sm_75 alone on
a 75+ card) is verified and correct.

### LOW-2 — the fused_gr.cu kernel citations are wrong/swapped

§3.1's row "`gr_down_multi`/`gr_down_staged` fused_gr.cu:978/373": actually gr_down_multi_kernel :313 and
gr_down_staged_kernel :979 (:978 is staged's comment line); :373 is gr_up_multi_kernel — a different kernel. The
substance verifies (cp_async16 :931 gated ≥800 with the float4 fallback; multi's 80 KB opt-in-capped + attr
:1086-1118; staged ~10 KB/token + attr past 48 KB :1120-1134; class A holds — the fallback is a real copy, and
stage_htile's cp_async16 serves the staged kernel only). Fix the two line numbers in the amendment.

### LOW-3 — smaller citation drifts (every substance verified; none changes a verdict)

mt_mma is mma.sync m16n8k16 (glm_batch.cu:1489), not the "m16n8k8" of §3.2's mla_attn_mma row; q4k_mv_kernel is
glm_dense_mv.cuh:142 with the trap at :144 (report :151), and the smem opt-in gate + message is in launch_t
(:333-352) while :391 is the major≥8 gate (§4's row cites :391 as the "opt-in gate"); ik2's need_class(75,
"attn_flash") is ik2_kernels.cu:7947 (report :7957 — that line is the cudaFuncSetAttribute) and the attr is :7957
(§4 says :7966); prompt-attn's cc<70 refusal is qsa_prompt_attn.cu:2483 (report :2485); s75_mma :365 (report :366);
block_scores_sm75_kernel :386 (report :387); mma_tf32 :236/trap :238 (report :235); sampler_greedy_cluster_kernel
:219 (report :220); gdn_rec_kh_kernel :758 (report :759); qfn's gemm_iq_f16_grouped_kernel :6176 (report :6175);
mx_set_tc_kernel :1009 (report :1008); §5's "qfn AP 136 halves" — AP = 136 is exl3.cu:1661 / mm3_exl3.cu:1259
(maya/mm3), no AP constant in qfn's qsa_prompt_attn.cu; the ds4 PDL row's path column says ds4_pdl.cuh while
pdl_on()'s device check is ds4_kernels.cu:3937 (the device-side pdl_wait/pdl_trigger are ds4_pdl.cuh:19/:24). All
within the house's known drift pattern (973a40937 itself logged "the report's line references have drifted in five
places"); fold the corrections into the amendment.

### INFO-1 — maya_core's sm86 log records 1 of 2 builds

compile-sm86-maya_core.out shows only pinned.cu built; device.cu.o was up-to-date from an earlier run (the script
opens the .out with "w", truncating per run). Both objects exist under scratch/b-sm86 and scratch/b-sm89 with the
correct flags, and the summary counts 2 ✓ — the report's "2" is artifact-backed. Noted for completeness only.

### INFO-2 — sweep coverage confirmed; open question 1 answered

No sm_80+ path-selection site exists outside the swept directories (see above); src/glm does not exist — the
report's treatment (the top-level maya engine) matches the plan's intent, and the open question can be closed
"confirmed".

### INFO-3 — the deferral rationale verifies; fix-list item 5 should follow HIGH-1's inventory

arch_setting (saguaro.py:3099), the PTX+SASS gencode, the CMakeCache archs and the pin all verify; the
nothing-committed decision is defensible per the plan's "may", 973a40937's deferral and the no-sm_80+-card-here
constraint. Note for the manager: item 5's site list touches files where HIGH-1's unreported diagnostics live
(native_mmvq.cu's #128-D cluster, mm3's) — land the warning triage with or before the belt-and-braces pass.

## Tests run here (CPU only; no GPU of any kind)

The plan names no test modules (read + compile-only audit; the report's §10 says the same), so none were run. What
was done instead: nvcc 13.1 compile-only spot recompiles with the recorded flags (qsa_select.cu sm_86 + sm_89,
glm_batch.cu sm_86; nice -n 19; outputs scratch/review-*.o): rc=0, the logged warnings reproduced, object sizes
byte-identical to the build tree; log/artifact verification (per-file build lines, .o mtimes, flags.make,
CMakeCache, the ggml pin, per-target warning/error recounts); and read-only verification of every citation class
above. Nothing else was built or run; no GPU binary, no engine, no nvidia-smi.

## The manager's list (GPU / card work — left undone here, the report's §8 list carried)

1. On an sm_86 card (3060/3070/3080/3090/A6000): with qfn built for 86, run the qsa/glm/ds4/ik2/ling/hy4/mm3
   parity suites; confirm block_scores_tc, prompt-attn i8/i8v3 and gr_upmix take the TC paths (not fallbacks) and
   match CPU references.
2. Same on an sm_89 card (4090/L40/4090D).
3. Optional cross-build exposure test (documents the B class): build on an sm_75 machine, run the image on an sm_86
   card → pre-fix the B-class sites trap or return garbage; post-item-5 they fall back cleanly.
4. The engines/qfn wave32 HIP build — now covered by `saguaro/q1-qsa-tc-sm86`'s own post-128974084 list (H-1 is
   closed there); carry it from that branch, not this report.
From this review, no new GPU work: HIGH-1's triage items (#63-D qsa_select.cu:2413, the #128-D clusters,
glm_fast_path.cu:5845, mm3_tp.cu:1312) are code-reading, not card work.

## Disposition

FIX-FIRST on HIGH-1 alone: the report's warning claims contradict its own logs, on the plan's explicit
"report warnings/errors" deliverable. MEDIUM-1 and LOW-1..3 fold into the same amendment. The audit's substance —
the path table, the A/B/C classes, §4/§5's criteria, the fix list, the deferral rationale — is verified sound and
needs no rework; the amendment is a bounded REPORT-sm80-paths-audit.md edit (the warning inventory + corrected
§0/§6 wording + the citation corrections + the qsa-tc-sm86 status note + the harness-regex note), no code. Once
amended, MERGE.