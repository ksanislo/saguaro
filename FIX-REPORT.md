# FIX-REPORT — sm80-paths-audit (answers REVIEW-RESULT.md, 7552b87db)

Review disposition: FIX-FIRST on HIGH-1; MEDIUM-1 and LOW-1..3 fold into the same bounded REPORT amendment; the
audit's substance (path table, A/B/C classes, §4/§5, fix list, deferral rationale) verified sound and needed no
rework. Every finding below is fixed in `REPORT-sm80-paths-audit.md` (one commit per finding, house style) — the
review's disposition holds: **no code change was owed, and none was made.** No GPU of any kind was run (no CUDA/HIP
test binary, no engine, no nvidia-smi); all work here was read-only verification, log recounting and report editing.

## Findings → what changed

### HIGH-1 — the report's compile-warning claims contradicted its own logs (FIX-FIRST) — FIXED, commit `f0ffc2ef5`

- **Warning inventory added** as new §6.1: per-class counts with every site (215×#128-D loop-not-reachable —
  native_mmvq.cu:1259 ×147, native_bf16.cu:206 ×32, iq_kernels.cu ×22, qsa_decode_attn.cu ×4, dflash2.cu ×2,
  mm3_kernels.cu:1061/1210 ×8; 65/66×#177-D incl. the arch-dependent ik2 `float_to_bits` on sm_89 only, consistent
  with §3.4's fp8 row; 4×#549-D; 12×#3012-D mm3_os.hpp:168; 5×#550-D; 2×#940-D hy4_model.cu:8773 — the device twin
  of the one reported gcc line; 4×#611-D expert_source.hpp:759/1393; 2×#225-D mm3_tp.cu:1312; 1×#63-D
  qsa_select.cu:2413; 3×#20199-D; 2×#20058-D; 1 gcc -Wreturn-type), the harness-regex cause, and the ik2 arch
  dependence.
- **§0's parenthetical and §6's table/notes corrected**: "compile clean / 0 errors; 1 pre-existing host-side warning"
  and the eleven "0 warn" cells replaced with the exact per-target recounts — 76 (sm_86) / 77 (sm_89) top-level +
  240 qfn diagnostic lines, 0 errors everywhere (the error side was always right); every class benign, none on an
  sm_80+ path-selection decision, none changing an A/B/C verdict or the fix list.
- **Harness bug noted** (§6.1): `scratch/compile_engines.py:41` counted only `warning:` (gcc format), blind to
  nvcc's `warning #NNN-D:`; the `warning_lines=0` summaries propagated into §6. **The script itself is fixed**
  (regex now `warning(?::| #[0-9]+-D:)`) and verified offline against the existing logs — it reproduces exactly
  76/77 top-level + 240/240 qfn. The harness was **not re-run** (re-running truncates the `.out` logs via the
  script's `open(..., "w")` and the objects are up-to-date, so a re-run would destroy the record it verifies);
  the fix is in `scratch/`, which the shared .gitignore excludes, so **the script fix is not a commit** — noted in
  §6.1 for the next run.
- **Triage lines added** for the four review-named sites (§6.1), each confirmed by reading the code:
  - qsa_select.cu:2413 (#63-D): the shift `24 - 8*(P-1)` is 16/8/0 for the live P ∈ {1,2,3} behind `if (P > 0)`;
    the kernel is instantiated only for P ∈ {0,1,2,3} (:2597-2600); the diagnostic fires only on the dead P=0
    instantiation where the constant folds to 32. In-bounds on every live path; no code change owed.
  - #128-D clusters: confirmed dead-instantiation shapes — native_mmvq.cu:1259 is the `for (l = 0; l < NW - 1; ...)`
    partials loop (dead at NW=1); qsa_decode_attn.cu:127 is the `reduce12_gfx906` body after
    `if constexpr (G == 8) return`; mm3_kernels.cu:1061/1210 are `for (h = wp; h < kG; h += 4)` unreachable where
    wp ≥ kG is provable. Not a path issue.
  - glm_fast_path.cu:5845 (#549-D, `w_rq`): conservative lambda dataflow — the only write (:6227) precedes every
    `win_flush` call at runtime (`w_n` is incremented only after the write). Same class noted for glm_fast.cu:6809
    (`prof_h`, atexit callback runs after initialization).
  - mm3_tp.cu:1312 (#225-D): the VRAM debug dump's snprintf has 20 format specifiers and 21 arguments; the trailing
    `(size_t) 0` is extra and ignored (defined behavior for a variadic function); cosmetic field shift from `tp=`
    on. Debug line only.
- **Count discrepancy with the review, recorded**: the review's approximate totals (~317/~318) differ by one from
  the exact recount (316/317) — the review's maya-hy4 breakdown counted 6×#177-D where the logs carry 5 (its own
  "13 nvcc + 1 gcc" sums to 14). §6.1 states the exact per-log counts and notes the difference.

### MEDIUM-1 — the stale qsa-tc-sm86 status — FIXED, commit `304c9c5cb`

§0, §3's legend, §3.1's i8v3 row, §7's preamble and items 1-3, §8 item 4 and §9 question 2 all framed
`saguaro/q1-qsa-tc-sm86`'s H-1/M-1/M-2 as still open. They were closed on that branch by FIX-REPORT `128974084`
(2026-12-09 14:12:19 -0800, 66 minutes before this report's 15:18:23), and `release/1.3.5` contains them. Each
location now carries the closed status (H-1: the i8v3 image guard HIP-guarded with `#if !defined(__HIPCC__)`;
M-1: all/all-major expand to the compiler's list before the qfn arch filter; M-2: `tools/test_qfn_cmake.py`'s
`QfnArchList` regression test), with the note that this audit's base (`d4762a34c`) predates the fixes — so the
report's H-1 premise (this tree's `cuda_runtime.h` lacks `cudaFuncAttributes`/`cudaFuncGetAttributes`) was correctly
stated and remains true here; only the "still open" framing was stale. §8 item 4 now carries the review's own
manager-list wording (the wave32 HIP build comes from that branch's post-fix list, not this report).

### LOW-1 — the §0 citation misattributed the file — FIXED, commit `529fecbb2`

"engines/qfn's CMakeLists.txt:2586" → the top-level `CMakeLists.txt:2586` (re-verified: the qfn_engine
ExternalProject block seeds 75, overrides only for an all-pre-Turing `_maya_archs` list —
`if(_qfn_old AND NOT _qfn_new)` at :2622 — and passes `-DCMAKE_CUDA_ARCHITECTURES=${_qfn_archs}` at :2647;
engines/qfn/CMakeLists.txt contains no `_qfn_archs`, its undefined-arch default is 120 at :293-294). §7 item 2's
"they reach `set(_qfn_archs ...)` verbatim today" now carries the review's nuance: that holds only on the post-fix
branch; on this base all/all-major is non-numeric → `_qfn_new` ON → no override → qfn builds for 75 (same bug
class, different trigger).

### LOW-2 — the fused_gr.cu kernel citations — FIXED, commit `38afe206c`

§3.1's row cited gr_down_multi/gr_down_staged at :978/373; the kernels are gr_down_multi_kernel :313 and
gr_down_staged_kernel :979 (re-verified; :978 is staged's template line, :373/374 is gr_up_multi_kernel — a
different kernel). The row's smem cell now also carries the review-verified attr sites (multi :1086-1118, staged
:1120-1134). The substance (class A, real float4 fallback) verifies unchanged.

### LOW-3 — the citation drift cluster — FIXED, commit `c8b89b040`

All thirteen review-listed drifts corrected (each re-verified against the source before editing): mt_mma is
mma.sync m16n8k16 not m16n8k8 (glm_batch.cu:1489); q4k_mv_kernel glm_dense_mv.cuh:142 / trap :144 (report :151)
with the opt-in gate + message in `launch_t` :333-352 while :391 is the major≥8 gate (§3.2 row and §4's row);
ik2 `need_class(75, "attn_flash")` :7947 (report :7957 — that line is the cudaFuncSetAttribute) and the attr
:7957 (§3.4 row and §4, report :7966); prompt-attn cc<70 refusal :2483 (report :2485); s75_mma :365 (report
:366); block_scores_sm75_kernel :386 (report :387); mma_tf32 :236 / trap :238 (report :235);
sampler_greedy_cluster_kernel :219 (report :220); gdn_rec_kh_kernel :758 (report :759); qfn
gemm_iq_f16_grouped_kernel :6176 (report :6175); mx_set_tc_kernel :1009 (report :1008); §5's "qfn AP 136 halves"
is maya/mm3's (exl3.cu:1661 / mm3_exl3.cu:1258 — no AP constant in qfn's qsa_prompt_attn.cu); the ds4 PDL row's
path column now cites `pdl_on()`'s device check ds4_kernels.cu:3937 with the device-side pdl_wait/pdl_trigger at
ds4_pdl.cuh:19/:24.

Three self-verified corrections beyond the review's enumerated list (same drift pattern, noted here for the
record): (i) qfn's `gemm_iq_f16_w2_kernel` is at iq_kernels.cu:6392, not the report's :6393; (ii) ds4_gguf's
major gate is at :1401, not the report's :1402 (the review's verified section gave :1401 but LOW-3's list did
not); (iii) §3.1's verify-PDL row cited gpu_stamp_kernel at :1731 — the kernel is at :1661 (:1731 is the host
gate; the review's verified section gives the kernel at :1661). One number differs from the review's: the review
said mm3_exl3.cu:1259 for the AP constant; the constant's line is :1258 (grep-verified), and :1258 is what the
amendment cites.

### INFO-1 — maya_core's sm86 log records 1 of 2 builds — FIXED (noted), commit `43c9b0c8b`

Footnote added under §6's top-level table: `compile-sm86-maya_core.out` shows only pinned.cu because device.cu.o
was up-to-date from an earlier run (the harness truncates each `.out` per run); both objects exist under
`scratch/b-sm86`/`scratch/b-sm89` with the recorded flags, so the "2 files" count is artifact-backed. No count or
verdict change.

### INFO-2 — sweep coverage confirmed; open question 1 — FIXED (closed), commit `8e0b4a6bc`

§9 open question 1 closed "confirmed": src/glm does not exist (src/ re-listed and verified), the top-level maya
treatment matches the plan's intent, and the sweep-coverage finding is folded in — re-verified locally: no
cp.async / mma.sync / ldmatrix / wgmma in src/platform, src/spec, src/artifact, src/metal, engines/qfn/metal,
bench or tests; the only `__CUDA_ARCH__` hits outside the sweep are the device-compile checks at
src/strata_fmt/sf_codecs.h:80/87 (no arch tier). Also fixed §3.2's cross-reference typo ("see §8 open questions"
→ "see §9 open question 1"; §8 is the manager's GPU list — self-evident, not in the review's list).

### INFO-3 — fix-list item 5 should follow HIGH-1's inventory — FIXED (noted), commit `574f4423a`

Item 5 (the B-class image belt) now carries the note: land §6.1's warning triage with or before the
belt-and-braces pass — the sites' files carry the inventoried diagnostics (mm3_exl3.cu's #177-D; mm3_kernels.cu's
#128-D ×8; qfn's iq_kernels.cu — home of `gemm_iq_f16_grouped` in both trees — with its #128-D/#177-D/#20199-D/
#20058-D clusters; native_mmvq.cu's #128-D ×147 if the belt extends to qfn's native paths). The deferral rationale
itself verifies unchanged and is untouched.

## What was NOT changed, and why

- **No code.** The review's disposition: "the fix is a bounded REPORT-sm80-paths-audit.md amendment ... No code
  change is owed." Every warning class is benign; none changes an A/B/C verdict or the fix list. The triage lines
  record the confirmations the review asked for; fixing the #225-D debug-line argument count or silencing the
  dead-instantiation diagnostics would be code changes outside this task's scope (and the plan's "small fixes may
  be committed" clause was exercised by the original report's decision to commit nothing, §7).
- **No re-run of the compile harness.** The logs are the record; the fixed regex was verified against them
  offline (76/77 + 240/240 reproduced exactly). Re-running would truncate the `.out` files and rebuild nothing.
- **The harness script fix is not committed** — `scratch/` is excluded by the shared .gitignore (the house way:
  scratch artifacts stay out of git); §6.1 notes the bug and the fix for the next run.
- **serve/qfn_engine.py / tools/saguaro/extract_qfn_engine.py**: untouched and moot here (the review's Hygiene
  section: the file declares itself the source and the generator tool does not exist in this tree); no code
  changed, so the rule was never in play.

## Tests run (CPU only; no GPU of any kind)

The plan names no test modules (read + compile-only audit), so none were run. What was done: exact per-log
recounts of every diagnostic line (Remark lines excluded) with a per-target class/site inventory
(`scratch/recount_warnings.py`, output in `scratch/recount-warnings.txt`, both gitignored scratch); offline
verification of the fixed harness regex against all 36 logs (76/77/240/240); read-only re-verification of every
citation corrected above (the CMakeLists block, the fused_gr/qsa_select/glm_dense_mv/ik2/ds4/verify_kernels/iq_kernels
lines, the mm3_tp.cu snprintf argument count, the qsa_select.cu P instantiation range, the glm_fast_path.cu
`w_rq` write-before-call order, the INFO-2 sweep directories); and the report edits themselves. Nothing was built;
no GPU binary, no engine, no nvidia-smi.

## The manager's list (GPU / card work — left undone here; the review's list carried, none new)

1. On an sm_86 card (3060/3070/3080/3090/A6000): with qfn built for 86, run the qsa/glm/ds4/ik2/ling/hy4/mm3
   parity suites; confirm `block_scores_tc`, prompt-attn i8/i8v3 and `gr_upmix` take the TC paths (not fallbacks)
   and match CPU references.
2. Same on an sm_89 card (4090/L40/4090D).
3. Optional cross-build exposure test (documents the B class): build on an sm_75 machine, run the image on an
   sm_86 card → pre-fix the B-class sites trap or return garbage; post-item-5 they fall back cleanly.
4. The engines/qfn wave32 HIP build — covered by `saguaro/q1-qsa-tc-sm86`'s own post-128974084 list (H-1 is closed
   there); carry it from that branch, not this report.

No new GPU work from this fix round: HIGH-1's triage items (#63-D qsa_select.cu:2413, the #128-D clusters,
glm_fast_path.cu:5845, mm3_tp.cu:1312) are code-reading, confirmed above, not card work.

## Commits (one per finding, named-path `git add`, no trailers)

| Commit | Finding |
|---|---|
| `f0ffc2ef5` | HIGH-1 — §6 warning recounts + new §6.1 inventory/cause/triage + §0 wording |
| `304c9c5cb` | MEDIUM-1 — qsa-tc-sm86 closed-status notes (§0/§3/§7/§8/§9) |
| `529fecbb2` | LOW-1 — top-level CMakeLists.txt:2586 citation + §7 item 2 nuance |
| `38afe206c` | LOW-2 — fused_gr.cu :313/:979 + attr sites |
| `c8b89b040` | LOW-3 — the drift cluster (+ three self-verified extras, recorded above) |
| `43c9b0c8b` | INFO-1 — maya_core log footnote |
| `8e0b4a6bc` | INFO-2 — open question 1 closed + §3.2 cross-ref typo |
| `574f4423a` | INFO-3 — item 5 warning-triage note |
| (this file) | FIX-REPORT — force-added past the shared exclude that names FIX-REPORT.md, the house way; named-path commit of this file only |

The PLAN stays uncommitted per the shared exclude (the house way); REVIEW-RESULT.md is tracked (force-added past
the exclude in 7552b87db, the house way); the REPORT was already tracked. Working tree clean after each commit.