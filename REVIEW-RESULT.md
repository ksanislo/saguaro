# REVIEW-RESULT - A3: MMQ row-table over-read audit (c8e183ca..HEAD)

Verdict: **MERGE-WITH-NITS**

Reviewed `git diff c8e183ca026ca3856819bafd79c85a1165187a36..HEAD` (4 commits: ea9414aad qfn, 39fabf4ed ds4,
5d4e62ef2 hy4, a8de54e2c report) against PLAN-a3-mmq-overread-audit.md and REPORT-a3-mmq-overread-audit.md.
No correctness bugs found. The fix follows the two shipped precedents exactly (e707df3ed q36, the main tree's
`IDS_PAD = 512` at include/maya/prefill/moe_mmq.hpp:97 with glm_prefill.cu:1608/1717/1785/4913 - both re-read
and confirmed), the audit table's every citation was checked at the line, and the plan's CPU checks were re-run
one at a time. Nits below are non-blocking; none changes an answer or a safety property.

## What was verified (file:line)

**Correctness of the pad itself.**

- The over-read bound and the pad size agree: the tile loader reads `ids_dst[col_low + jt*J + j]` for every
  j < J (engines/qfn/src/prefill/moe_mmq_tab.cuh:290, 385; max index col_high + J - 2, J <= 128) and the
  stream-k fixup reads further (issue #645: ~80 / ~190, documented bound ~two tiles = 256). 512 entries covers
  it with the main tree's 2x margin.
- The pad's values are never consumed - checked in the kernel, not just asserted: write_back skips
  `j > j_max` unconditionally (third_party/ggml/mmq-fused-swiglu.patch:807-830, the `if (j > j_max) continue;`
  sits outside the `fallback` branch), and `tile_y_max_j = col_diff - jt*J - 1` is the expert's own last row
  within the tile (moe_mmq_tab.cuh:304, passed at :313/:405-406). Tile-over-read ids (indices >= the expert's
  rows) are loaded but never written through. The stream-k fixup kernel is upstream's own, guarded by the
  re-sync static_assert at moe_mmq_tab.cuh:63-66, and is the same kernel the main tree's shipped IDS_PAD fix
  protects - the precedent covers it.
- Every alloc site pairs with its fill site, same env (read-once statics, so one value per process):
  prefill.cpp:1805 (alloc, T*K + pad) <-> :3119 (iota, m.T*K + pad); :2095 (carve, (B*g.hc + pad)*4) <->
  :2108 (iota); :2311 P.ident = h.ids_identity with :2342 iota over T*K + pad (same layout as :1805, per the
  :3117-3118 "reused as long as the chunk and the slots are the same" invariant); :2464 (alloc, (Rt + pad)*4,
  Rt == pp->cap_rows at :2443) <-> :2471 (iota, cap_rows + pad); :2692 bytes_needed_impl counts the same
  T*K + pad as :1805 (take<> is element-counted, prefill.cpp:549-550, so the +2 KiB accounting is honest).
  gemm.cu:1271 (bounds_off over up((kRows + pad)*4)), :1273 (alloc bounds_off + 256 - the bounds table and its
  tail unchanged), :1279 (iota kRows + pad); mmq_buf_ is allocated once and freed at :666-667, no second size
  computation. ds4_iq.cu:2215 (alloc nrows + pad) <-> :2301/:2351 (iota sc.rows + pad, sc.rows == the nrows
  the alloc used; the grow-only reuse at :2208 keeps rows >= nrows so the fill never exceeds the alloc);
  hy4 copy identical (2569 <-> 2639/2692; the two files' diff hunks are byte-identical modulo line numbers -
  checked by diffing the two commit patches).
- Product consumers keep rows <= the table's un-padded extent (prefill.cpp:5307/5336 nr <= T*K; :4965/4977/
  5044/5055 via P.ident; ds4 total <= sc.rows at :2297/2314), so the pad only ever covers read past the last
  row - the intended over-read.
- Draft path edge: per_row (prefill.cpp:2069-2071) does not count the fixed 2 KiB ident pad, so a borderline
  region could now decline at :2097 where it previously fit. Safe direction: the carves at :2077-2096 are pure
  pointer arithmetic and the check precedes any write (first write is the iota at :2108), so the worst case is
  the graceful non-batched fallback, never an OOB. See nit 2.

**Audit completeness.** Repo-wide greps for `mul_mat_id` / `mul_mat_q` / `ids_dst` and for `mmq::Product` /
`.ids = ` turn up no MMQ caller beyond the report's table. The cleared rows were spot-checked at the line:
glm_prefill.cu S->iota already IDS_PAD'd (:1608/1717/1785/4913, used :3551/3572) while MoeBufs::ids (:315) and
CalcBufs::ids (:733) are router outputs consumed element-wise by gb::route/expert_count/expert_scatter
(:952-960, :2977-2981, :3274), not Product row tables; the ds4/hy4 MMQ sections sit behind
`#if defined(MAYA_USE_HIP) && !defined(MAYA_DS4_IQ_ONLY)` (src/ds4/ds4_iq.cu:2072) and MAYA_DS4_IQ_ONLY is
defined for maya-mm3 (CMakeLists.txt:1061), maya-hy4 (:1084, sources at :1070), saguaro-ling (:1512, ds4_iq.cu
in the list at :1497) and the ernie rx script (tools/ds4/build_ernie_rx.sh:10); maya-ik2 compiles no
ds4_iq.cu (CMakeLists.txt:189-196); src/metal is ggml_mul_mat_id on ggml-owned tensors (glm_metal.cpp:103-115,
expert_pool.hpp:5); q36ref.cu:571 s.ids is K router ids read per-element with bounds checks in k_gemv
(:158-165, :659-684), not an MMQ tile read; prefill.cpp ident_table (:1688-1692) feeds only the KV staging
pools_of() helpers (:3108, :3449, :3945, :4011, :4024, :4174), never a Product; engines/qfn/src/dsv41 has no
MMQ at all; glm_fast_path.cu's mmq_scratch_reserve is pool reservation only (:1619, :1653) and its ids uses are
guarded per-element (:4717-4721); the library TUs (moe_mmq.cu, mmq_kq_lib.cu, mmq_nvfp4_w4a4/w4a8.cu,
mmq_kq_tab_lib.cu) allocate no ids tables (only a sizeof(int) probe flag at mmq_nvfp4_w4a4.cu:38); q36's
ident/rinv are the e707df3ed pads (q36_engine.cu:3011-3012, used :4046/4055). ling_model.cu:4846 mbufs.ids is
decode router top-k, read with `>= 0 && < n_expert` checks (:3328-3337).

**Feature OFF / byte-identical paths.** With SAGUARO_MMQ_IDS_PAD=0 the qfn sizes revert exactly: take<int32_t>
rounds bytes as ((n*4 + 256 + 255) & ~255) (prefill.cpp:550), so T*K + 0 gives the pre-fix rounding; iota
counts revert; gemm.cu with pad 0 gives the old bounds_off (up(kRows*4)) and old iota count; the two tools
revert their cudaMallocs. With SAGUARO_DS4_MMQ_IDS_PAD=256 the ds4/hy4 allocs and iota counts revert to
(nrows + 256) / (sc.rows + 256). Negative values clamp to 512 (moe_mmq.hpp:46, ds4_iq.cu:2107-2113) - re-run
live: the smoke binary prints 512 default, 0 at =0, 512 at =-3. The default being the safe size (not 0) matches
the engines' switch style (q36's default-4 mask, the main tree's constant), as the plan asked.

**Locks / threads / stdout.** No new locks; ids_pad()/mmq_ids_pad() are function-local statics (thread-safe
magic statics, read-once env - the same idiom as mmq_on() at ds4_iq.cu:2092 and gr_unfused() at
prefill.cpp:532-535), no nested acquire, no thread changes (ds4's thread_local scratch at :2235-2241 untouched),
no new stdout/stderr writes from the changed code (gemm.cu:1280's fprintf is pre-existing).

**Generated file.** serve/qfn_engine.py untouched; the diff is 7 source files + the REPORT.

**Tests / checks re-run (CPU-only, one at a time, no GPU touched).**

- `check_hip_compat.py .` - exit 0 (the tool's own SyntaxWarning is pre-existing).
- `check_pre75.py .` - exit 0, 168 Pascal-tier sources, matching the report.
- nvcc re-run myself on engines/qfn/src/prefill/gemm.cu (correct path): exit 0 - see nit 1 for why this needed
  re-running.
- Coder's logs confirmed at scratch/build-a3: prefill.cpp exit 0 (the host-code edits at the five sites are
  compiled by that pass), ds4_iq.cu exit 0 (374 s), hy4 copy exit 0 (471 s); the HIP-emulation failures are
  the pre-existing `gcnArchName` lines only (ds4_iq.cu:2432; hy4 1966/2265/2770 - none in the new code, which
  the compiler parsed past without error); the two parity/bench tools stop at the missing external ggml.h, as
  the report says.
- Smoke re-run with the env overrides (above).

**Hygiene.** One commit per engine as planned, report committed separately (force-added past the
info/exclude REPORT rule, as its message says); no Co-Authored-By / Claude-Session / Assisted-by trailers
(grep over the range: none); all paths in the diff and in scratch/build-a3/run.sh are repo-relative; no
secrets; worktree clean.

## Findings

### Medium (disclosed in the report; not blocking - the manager's HIP build is the real check)

1. **The HIP-only edits are compile-unverified in this worktree.** src/ds4/ds4_iq.cu:2102-2116 and the hy4
   copy sit behind `MAYA_USE_HIP && !MAYA_DS4_IQ_ONLY` (guard at ds4_iq.cu:2072), so the exit-0 plain-nvcc
   builds do not compile them, and the `-DMAYA_USE_HIP=1` emulation stops at the pre-existing gcnArchName;
   gemm.cu's edited block is likewise HIP-only (`#if defined(SAGUARO_PREFILL_MMQ) && defined(__HIPCC__)`,
   gemm.cu:1246), so the nvcc pass skips it too. Partial mitigation found while reviewing: in the emulation
   attempts the compiler parsed the new mmq_ids_pad() functions without error (only the pre-existing
   gcnArchName errors were reported), and the gemm.cu edits mirror the verified host patterns line for line.
   The report discloses this (open question 1 and the gemm.cu line); card tests 3-4 in the report are the
   acceptance path. No action here beyond keeping the HIP build of maya-ds4 (and a SAGUARO_DENSE_MMQ=1 AMD
   build) on the manager's list.

### Nits (non-blocking)

1. **scratch/build-a3/run.sh:38 names the wrong TU path** (`src/prefill/gemm.cu` instead of
   `engines/qfn/src/prefill/gemm.cu`), so the committed-style run.log records "qfn_gemm.log: exit 1" - which
   reads as contradicting the report's "gemm.cu - compiles, exit 0". The contradiction is an artifact: a later
   manual re-run with the correct path succeeded (qfn_gemm.o timestamped after run.log, qfn_gemm.log truncated
   to empty), and I re-verified exit 0 myself. Scratch-only (uncommitted); worth fixing the path so the script
   reproduces the report if anyone re-runs it.
2. **Draft-path region accounting does not count the fixed 2 KiB ident pad** (per_row at prefill.cpp:2069-2071
   vs the carve at :2095): a borderline scratch region could decline the batched draft at :2097 where it
   previously fit. Graceful (the check precedes any write; fallback to the non-batched pass), safe direction,
   and the same class as the report's open question 3 for the main arena - but that question does not mention
   the draft path. A one-line per_row bump would keep the old fit behaviour; not required.
3. **Report citation drift, cosmetic**: "mmq_ids_pad at 2108" (ds4) - the function starts at 2102 (comment) /
   2107 (definition); the ds4 row's "+256 ... not the documented bound (up to ~2 tiles = 256)" is exactly at
   the bound rather than short of it - "off-by-one prone" is the fair wording, and 512 matches the main tree
   regardless.

## GPU tests for the manager (none run here; the report's list stands)

The report's five card tests are correctly scoped; confirmed against the code: (1) qfn prompt with a >= 1024-row
chunk and a 10,12,11,7-style split, with SAGUARO_MMQ_DIRECT=1 and the peer path, PAD=0 as the crash repro;
(2) the two parity/bench tools + compute-sanitizer memcheck on mmq_expert_bench; (3) maya-ds4 HIP build with
SAGUARO_DS4_EXPERT_MMQ=1 (+ _MIN=1), PAD 512 vs 256 vs 0 bit-identical - this is also the compile check for
medium finding 1; (4) SAGUARO_DENSE_MMQ=1 on the AMD build (the gemm.cu block); (5) hy4 nothing until
MAYA_DS4_IQ_ONLY is dropped. No other GPU work is implied by this diff.