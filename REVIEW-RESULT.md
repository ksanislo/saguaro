# REVIEW-RESULT — sm80-paths-audit (re-review of d4762a34..HEAD after the fix round)

**VERDICT: MERGE-WITH-NITS**

Scope: `git diff d4762a34cb13ca43ad08affd9165559795abb1f6..HEAD` — 11 commits: the report (`dede89a5c`), the
previous review (`7552b87db`, FIX-FIRST), the eight per-finding fix commits (`f0ffc2ef5` HIGH-1, `304c9c5cb`
MEDIUM-1, `529fecbb2` LOW-1, `38afe206c` LOW-2, `c8b89b040` LOW-3, `43c9b0c8b` INFO-1, `8e0b4a6bc` INFO-2,
`574f4423a` INFO-3), and the FIX-REPORT (`b5df7f68d`). The diff touches exactly three files —
`REPORT-sm80-paths-audit.md`, `REVIEW-RESULT.md`, `FIX-REPORT.md` — and **no code**. The previous review's
HIGH-1/MEDIUM-1/LOW-1..3/INFO-1..3 are all addressed; the fix round's substance verifies. Two LOW nits remain,
both in the HIGH-1 fix's triage prose (mechanism descriptions that contradict the logs' own quoted source lines;
every count, class and verdict stands). No FIX-FIRST blocker.

## Findings

### LOW-1 — §6.1's triage misattributes the mm3_kernels.cu #128-D sites (REPORT-sm80-paths-audit.md:303; repeated at FIX-REPORT.md:37-38)

The report says: "mm3_kernels.cu:1061/1210 are `for (h = wp; h < kG; h += 4)` unreachable where wp ≥ kG is
provable." The logs quote the flagged lines directly, and they are not the wp loops:

- `scratch/compile-sm86-maya-mm3.out:103-106` quotes `mm3_kernels.cu(1061): for (int h = 0; h < kG; ++h)
  qs[h][tid] = ...` — the qs fill loop (src/mm3/mm3_kernels.cu:1061). The wp loop is at :1063 and draws **no**
  diagnostic.
- `scratch/compile-sm86-maya-mm3.out:96-99` quotes `mm3_kernels.cu(1210): for (int i = 0; i < HV; ++i) {` — the
  HV fill loop (src/mm3/mm3_kernels.cu:1210). The wp loop is at :1215, no diagnostic.

The actual cause is not "wp ≥ kG": the warnings fire exactly on the VF=0 instantiations (KF=0..3 × VF=0, ×4
each — the log's instantiation lines say so). `kKvBf16 = 0` (src/mm3/mm3_kernels.cuh:31), so
`vrot = VF != kKvBf16 && (kq.rot & 2)` (src/mm3/mm3_kernels.cu:954, :1096) folds to a compile-time **false**
when VF=0, `if (!vrot) { ...; return; }` (:1053-1058, :1201-1208) returns unconditionally, and the qs/HV fill
loops plus the wp loops after them are dead. The conclusion in the report — benign dead-instantiation shape,
not a path issue — is unchanged (in fact firmer: the tail is dead for the whole VF=0 tier, including the wp
loops). Fix: correct the two clauses' loop names and cause (one line each in §6.1 and FIX-REPORT.md:37-38).

### LOW-2 — §6.1's "native_bf16.cu:206 likewise" implies the NW-1 loop, which that file does not have (REPORT-sm80-paths-audit.md:301-302)

The sentence reads "native_mmvq.cu:1259 is the `for (l = 0; l < NW - 1; ...)` partials loop, dead at NW=1
(×147 across instantiations); native_bf16.cu:206 likewise." "Likewise" points at the NW-1 partials loop, but
native_bf16.cu contains no `NW - 1` loop (grep: only RPB matches), and the flagged line is
`for (int r = 0; r < RPB; ++r)` (src/kernels/cuda/native_bf16.cu:206 — the mmvf warp-sum loop after the
`if constexpr (TS)` block). The log confirms the real cause: `scratch/compile-sm86q-strata_kernels.out:289+`
fires ×32 per arch on `[with ..., TS=true, ...]` instantiations, where the TS block's early `return`
(native_bf16.cu:203) makes :206 unreachable. Same class (dead instantiation, benign), wrong antecedent. Fix:
name the RPB loop and the TS-block early return (one clause).

## Verified this round (independent re-checks, CPU-only)

**HIGH-1 fix — the warning record now says what the logs say.** Recounted every diagnostic line directly from
the 28 `.out` logs (Remark lines excluded; scratch/review-recount.py, scratch/review-classes2.py):

- Per-target: maya_kernels 24, maya_engine 3, maya_core 0, maya_prefill 0, maya_mmq 0, ik2_kernels 3/4,
  saguaro-ik2 6, maya-ds4 2, maya-hy4 14, saguaro-ling 5, maya-mm3 19 → **76 (sm_86) / 77 (sm_89)** top-level,
  exactly §6's table; strata_kernels 232, strata_engine 4, strata_mmq 4 → **240/240** qfn, exactly §6's table.
- Per class: 215×#128-D, 65/66×#177-D, 4×#549-D, 12×#3012-D, 5×#550-D, 2×#940-D, 4×#611-D, 2×#225-D, 1×#63-D,
  3×#20199-D, 2×#20058-D, 1 gcc -Wreturn-type → **316 (sm_86) / 317 (sm_89)**, every §6.1 class and count
  exact; `\berror\b` sweep: 0 error lines in every log.
- Site spot-checks all reproduce: native_mmvq.cu:1259 ×147/arch (the NW-1 partials loop — the line is the
  second NW-1 loop, src/kernels/cuda/native_mmvq.cu:1259); iq_kernels #128-D :5583 ×10 / :4140 ×4 / :4059 ×4 /
  :3922 ×2 / :3811 ×2 = 22; qsa_decode_attn :127 ×2 / :561 ×2 (the `reduce12_gfx906` loop after
  `if constexpr (G == 8) return`, engines/qfn/src/kernels/cuda/qsa_decode_attn.cu:123-127 ✓); dflash2 :313 ×2;
  exl3.cu:2175 ×11; ik2 `float_to_bits` #177-D 0 hits sm_86 / 1 warning sm_89 (the arch-dependent claim ✓);
  hy4 #177-D ×5 (the previous review's ~317/~318 being one over on its maya-hy4 breakdown — §6.1's recorded
  discrepancy is right).
- Triage of the four review-named sites: **qsa_select.cu:2413** ✓ — the shift `(24 - 8 * (P - 1))` sits inside
  `if (P > 0)` (engines/qfn/src/kernels/cuda/qsa_select.cu:2409-2413) and the kernel is instantiated only for
  P ∈ {0,1,2,3} (:2597-2600); folds to 32 only on the dead P=0 pass. **glm_fast_path.cu:5845** ✓ — `w_rq`
  declared :5841, read by `win_flush` under `w_n > 0`, sole write `w_rq[w_n] = rq` at :6227 with `w_n++` after.
  **glm_fast.cu:6809** ✓ — the atexit lambda reads `prof_h` (src/kernels/cuda/glm_fast.cu:6806-6815); callback
  runs after initialization. **mm3_tp.cu:1312** ✓ — counted: 20 format specifiers (`prompt=0` is hardcoded),
  21 arguments, trailing `(size_t) 0` ignored; the extra `a[kAPrompt]` argument does shift the fields from
  `tp=` on, exactly as §6.1 says.
- The harness bug and fix: scratch/compile_engines.py:41 now reads
  `warning(?::| #[0-9]+-D:)` (the fixed regex), matching §6.1's account; the recount artifacts
  (scratch/recount_warnings.py, scratch/recount-warnings.txt) exist and agree. Not re-run, as stated (re-run
  would truncate the `.out` record).

**MEDIUM-1 fix.** `128974084` exists, dated 2026-12-09 14:12:19 -0800 — 66 minutes before `dede89a5c`
(15:18:23) — is contained in `release/1.3.5` and `saguaro/q1-qsa-tc-sm86`, and is **not** an ancestor of this
base (`d4762a34c` = 1.3.5-rc5, 09:39:49), so the report's "this tree's cuda_runtime.h lacks
cudaFuncAttributes/cudaFuncGetAttributes" premise stands. The closed-status framing in §0/§3/§7/§8/§9 matches
that FIX-REPORT's own content.

**LOW-1 fix.** Top-level CMakeLists.txt:2586 `set(_qfn_archs 75)` ✓, :2622 `if(_qfn_old AND NOT _qfn_new)` ✓,
:2647 the pass ✓; engines/qfn/CMakeLists.txt has no `_qfn_archs`, default 120 at :293-294 ✓; and §7 item 2's
nuance verifies against the loop at :2589-2596 — `all`/`all-major` fail `^[0-9]+$` → `_qfn_new ON` → no
override → 75 on this base.

**LOW-2 fix.** fused_gr.cu:313 `gr_down_multi_kernel` ✓, :979 `gr_down_staged_kernel` ✓, cp_async16 :931 ✓,
attr multi :1086-1118 (opt-in query :1087, `cudaFuncSetAttribute` :1118) ✓, staged :1120-1134 ✓.

**LOW-3 fix.** Every corrected citation re-verified at the line: glm_batch.cu:1489 (`__CUDA_ARCH__ >= 800`
gate) ✓; glm_dense_mv.cuh:142 kernel / :144 trap / :333 `launch_t` region / :391 major≥8 ✓; ik2_kernels.cu:7947
`need_class(75, "attn_flash")` / :7957 the attr ✓; qsa_prompt_attn.cu:2483 cc<70 refusal ✓; qsa_select.cu:236/238
mma_tf32+trap, :365 s75_mma, :386 sm75 kernel ✓; sampler.cu:219 ✓; engines/qfn/src/prefill/kernels.cu:758
gdn_rec_kh_kernel ✓; iq_kernels.cu:6176/:6392 ✓; ds4_gguf.cu:1009/:1401 ✓; exl3.cu:1661 and mm3_exl3.cu:1258
`AP = 136` ✓; ds4_pdl.cuh:19/:24 + ds4_kernels.cu:3937 `pdl_on()` ✓; verify_kernels.cu:1661 kernel / :1731
host gate ✓.

**INFO fixes.** Sweep coverage re-verified: zero `cp.async`/`cp_async`/`mma.sync`/`ldmatrix`/`wgmma` hits in
src/platform, src/spec, src/artifact, src/metal, engines/qfn/metal, bench, tests; the only `__CUDA_ARCH__`
hits outside the swept dirs are src/strata_fmt/sf_codecs.h:80/87 device-compile checks (no arch tier) ✓; src/
listing has no `glm` ✓; §3.2's cross-ref now points at §9 ✓; item 5 carries the triage-first note ✓. The
107 + 95 compiled-file totals reconcile with the build logs (per-target `Building CUDA object` counts: 37/9/2/2/
20/3/2/7/5/10/10 and 59/2/1/6/21/1/5; the mmq targets' fetched sources live under scratch/llamacpp @ pin and
engines/qfn/ggml-tq-overlay — in-tree `find` gives 87 + 89 = 176, the difference being exactly the fetched/
overlay sources).

**Brief checklist.** Correctness bugs: none found — the diff is documentation-only; no code, no behaviour, so
"feature OFF unchanged / byte-identical paths" is vacuously satisfied. Locks / nested acquire / threads /
stdout interleaving: N/A (no code). Generated file: `serve/qfn_engine.py` untouched by the diff (and the
generator tool `tools/saguaro/extract_qfn_engine.py` is absent from this tree, as the previous review and
FIX-REPORT.md:135-137 record — moot). Tests that exercise the change: the plan names no test modules (read +
compile-only audit); the compile logs are the exercise and they verify (above). No paths outside the repo in
any committed file (the only absolute paths are the plan-sanctioned toolchain `/usr/local/cuda-13.1/bin/nvcc`
and the worktree's own scratch log paths); no secrets (token/secret/password/key scan clean; the "KB/token"
hits are bytes-per-token). GPU: none touched this round — no CUDA/HIP binary built or run, no engine, no
nvidia-smi; all verification was log recounting and source reading.

**Hygiene.** Single author (Ken Sanislo), zero trailers on all 11 commits; each fix commit is a named-path
commit of `REPORT-sm80-paths-audit.md` only (one finding per commit, house style); FIX-REPORT.md force-added
past the shared exclude, named-path commit; PLAN uncommitted per the shared exclude (which names
`PLAN-sm80-paths-audit.md`); REVIEW-RESULT.md tracked since `7552b87db`; working tree clean before and after
this review; scratch artifacts (recount scripts, .out logs, build trees) all under the gitignored scratch/.

## GPU tests left to the manager (carried from REPORT §8 / FIX-REPORT — none run here, none new)

1. On an sm_86 card (3060/3070/3080/3090/A6000): with qfn built for 86, run the qsa/glm/ds4/ik2/ling/hy4/mm3
   parity suites; confirm `block_scores_tc`, prompt-attn i8/i8v3 and `gr_upmix` take the TC paths (not
   fallbacks) and match CPU references.
2. Same on an sm_89 card (4090/L40/4090D).
3. Optional cross-build exposure test (documents the B class): build on an sm_75 machine, run the image on an
   sm_86 card → pre-fix the B-class sites trap or return garbage; post-item-5 they fall back cleanly.
4. The engines/qfn wave32 HIP build — covered by `saguaro/q1-qsa-tc-sm86`'s own post-128974084 list; carry it
   from that branch, not this report.

## Disposition

MERGE-WITH-NITS. The two LOWs are one-clause triage-wording corrections in REPORT-sm80-paths-audit.md §6.1
(lines 301-303) and the same mm3 clause in FIX-REPORT.md:37-38 — no count, class, verdict, fix-list item or
code change is affected, and the manager may fold them into any later report pass or take them as a two-line
amendment. The audit's substance (path table, A/B/C classes, §4/§5, fix list, deferral rationale) and the
whole fix round verify; nothing else is owed.