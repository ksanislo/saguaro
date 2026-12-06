# REVIEW-RESULT-bl50-hy4-tp2-kernels

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 22a0c5500..HEAD` (4 commits: 944e5379a #1310, d6a1358ea #1312, bb68c5b36 #1316, e6c6e1ed3 report)
against PLAN-bl50-hy4-tp2-kernels.md and REPORT-bl50-hy4-tp2-kernels.md. One code file changed:
src/hy4/hy4_kernels.cu (+208/-8). No correctness bug found; the two switchable splits' OFF paths are byte-identical
to the old launches; locks, threads and the generated-file rule check out; tests compile and two of the three changes
are exercised in-tree (the third is acknowledged untested and rides the manager's decode batch). The nits below are
disclosed-in-report items plus one real proof gap for #1316 that needs no code change - only a third arm in the
manager's card batch.

## Findings, by severity

### MEDIUM

1. **#1316 (attn_combine staging) ships with no OFF switch, so the card batch cannot prove its same-bits claim in
   this tree** - src/hy4/hy4_kernels.cu:1871-1903. The plan says "keep each split switchable (=0 the old kernel) so
   the card batch can prove it"; the coder reads "each split" as the two two-pass splits (#1310, #1312) and ships
   #1316 unconditional - which is what upstream 9585c635c does and what byte fidelity to it requires (a switch the
   upstream merge does not have would break the report's own byte-identity record). Disclosed in the report (step 3)
   and the commit message, and defensible on the plan's own wording (the plan calls #1316 "staging", not a split).
   Consequence: the report's batch steps 4-5 compare split-on vs split-off with #1316 in BOTH arms, so the bitwise
   logits cmp proves the two splits only; #1316's same-bits claim rests on upstream's V100 measurement alone. Also
   note the else branch (:1893-1903, the old loop, verbatim) now runs with 1 KiB more shared memory allocated -
   s_m/s_l (:1872) are declared unconditionally - a negligible occupancy effect at 512-thread blocks, bits unchanged.
   No code change needed: the manager can give #1316 its own proof by building bb68c5b36^ (= d6a1358ea, or base
   22a0c5500) once and running the --kld-save cmp as a third arm (see the GPU list below).

### NITS

2. **Dead shared array kept for byte fidelity is the one new warning** - src/hy4/hy4_kernels.cu:754-755
   (`__shared__ float sh[kFinSplitW][kMaxM + 1]; (void) sh;`). Verified: nvcc #550-D at :754 in
   scratch/build_obj.log:3 and in my fresh compile of HEAD (rc 0, the same five warnings - this one plus the four
   pre-existing #177-D at :1326/:2942). 272 B of unused shared memory per 128-thread block, no effect on bits.
   Removing the two lines changes nothing observable but breaks step 1's byte-identity with 9d00f2658 - the report
   leaves it to the manager (open question 2). Fine as-is.
3. **No in-tree test exercises the rms split** - no file under tests/ calls rmsnorm (grep-verified);
   hy4_kernels_test covers hc_pre (tests/hy4_kernels_test.cu:80-155, which now takes the hc_fin split by default:
   E=3072, T=3, norm_w set, two-launch path default at src/hy4/hy4_kernels.cu:3357-3359) against a double
   reference with a rel tolerance - not bitwise - and attention through the staged attn_combine
   (tests/hy4_kernels_test.cu:233 -> hy4::k::attention at src/hy4/hy4_kernels.cu:3494 -> the launch at :3531).
   rms_a/rms_b (:529-559) first run in the manager's decode A/B. Upstream's PRs added no test either and the plan
   says port tests upstream touched (none), so this is plan-compliant; acknowledged in the report. The tolerance-
   based test_hc also means bitwise identity of the hc split is proven only by the manager's kld cmp - as the
   report says (open question 1).
4. **The compiled test binary is mtime-stale but content-current** - scratch/build-hy4-sm75's
   hy4_kernels.cu.o (10:26:29) predates the last touch of src/hy4/hy4_kernels.cu (10:34:53; the maya-hy4 object was
   rebuilt after it at 10:35:54, scratch/build_obj.log). I recompiled HEAD with the exact ninja flags into
   scratch/rv-obj/: the object is byte-identical to the build dir's except a 4-byte nvcc temp-filename ID - so the
   hy4_kernels_test the manager runs (report batch step 3) does contain all three ports. A plain
   `ninja -C scratch/build-hy4-sm75 hy4_kernels_test` would clear ninja's staleness flag anyway.
5. **hc_wsum_buf's malloc-failure path mirrors the older buffers, not rms_wsum_buf's** -
   src/hy4/hy4_kernels.cu:873-889: on cudaMalloc failure it does not clear the last CUDA error (rms_wsum_buf does,
   :3312, as upstream bc9c99740 has it) and retries on every call (rms_wsum_buf records nullptr for the device
   permanently). A failed 16-256 KB malloc would surface mislabelled at the next check("hc_pre") (:3373) - but the
   behaviour is identical to the pre-existing hc_part_buf (:855-871) / hc_cnt_buf (:836-853), so not a regression
   and negligible in practice.
6. **Report line refs off by one / one unverifiable claim** - "HY4_RMS_AHEAD :3321" is :3322 and "rmsnorm (:3322)"
   is the function at :3318 (split logic :3323-3333); and the report's house note says REPORT was "force-added past
   the shared info/exclude that names it (line 567)" - git check-ignore shows REPORT-bl50-hy4-tp2-kernels.md matches
   no exclude rule today (PLAN-... matches at :566; REVIEW-RESULT.md at :42). Cosmetic; the force-add itself is
   moot now that the file is tracked.

## What I verified (with anchors)

- **hc split correctness** (944e5379a): hc_fin_a_kernel (:744-801) reproduces hc_fin_body<false, 8> (:651-727) -
  same virtual-thread mapping (vt = w*32 + lane, w in 0..15 over the (4, T) grid of 128-thread blocks, :750-751),
  same xa loads (:760-764 vs :667-673), same s_part load and b-order sum (:765-772 vs :676-684), same mix/pre math
  (:774-785 vs :689-700, mix_out/post written once, by blockIdx.x == 0, :779-784), same fmaf chain and ss order
  (:790-798 vs :705-712) with the un-normed row to cur; per-warp warp_sum (:799) is block_sum's first step
  (:75-85) and hc_fin_b's 16-value zero-padded warp_sum (:805-806) is its second step for the old 512-thread
  block (nw=16); the norm (cur*r)*nw[d] (:810) is the same product order as :722's vals*r*nwv; in-place safe (one
  thread per d, :808-811); q8 only when E % 32 == 0 (hc_pre zeroes q8 otherwise, :3355) and E <= 4096 / hc <= 8
  are already guarded at :3350; wsum index t*16 + w < 16*max(T, 1024) (:878). All __syncthreads unconditional.
- **rms split correctness** (d6a1358ea): rms_a_kernel (:529-545) is rms_kernel's ahead path (:488-512) per warp -
  same i = vt + j*256 mapping, same ss order, warp_sum = block_sum's first step; rms_b_kernel (:546-559)'s 8-value
  zero-padded warp_sum (:550-551) is block_sum's second step (nw=8); scaling/rounding identical to :506/:518 with
  the same element per thread (grid (ceil(n/256), rows), i < n guard) so in place works; bounds rows <= 32 and
  1024 <= n <= kRmsPer*256 (:3324) match the 8*32-float buffer (:3311) and the ahead path's own n bound (:488).
- **attn_combine staging** (bb68c5b36): M over the staged maxima in the same c order (:1881 vs the old loop
  :1894); each chunk's factor made once per block (:1884) - expf is deterministic, so the staged f equals the old
  per-thread f bit for bit; -inf chunks stay -inf and are skipped as before (:1884, :1889) and the ternary avoids
  expf(NaN) when M is -inf (all chunks -inf, no sinks); den/num accumulate in the same per-thread order (:1890-1891
  vs :1900-1901); den is identical across threads in both old and new; the three __syncthreads (:1880/:1883/:1885)
  are correctly placed around the s_m reuse; den/num initialised on both branches (:1874, :1882, :1895); guards
  used <= 128 && blockDim.x >= 128 (:1875) with the only launch at 512 threads (:3531); the else branch (:1894-1902)
  reproduces the removed old loop verbatim (diff-verified, 8 removed lines identical to 9585c635c's).
- **Feature OFF unchanged**: HY4_HC_SPLIT=0 -> hc_part + hc_fin_kernel<false> exactly as before
  (:3363-3364, :3377-3378; the inserted block :3365-3376 is skipped, and a failed hc_wsum_buf also falls through);
  HY4_RMS_SPLIT=0 or HY4_RMS_AHEAD=0 -> rms_kernel unchanged (:3334; the split block :3323-3333 skipped, failed
  rms_wsum_buf falls through). The only OFF-path code that runs is the two `static const bool split` getenv reads
  (:3323, :3365). The one-launch form (hc_pre1_kernel, :3359-3361) and hc_head (:3385-3398, hc_fin_kernel<true>)
  are untouched - the report's claim holds.
- **Locks / threads / stdout**: hc_wsum_buf (:873-889) and rms_wsum_buf (:3302-3317) are function-local non-
  reentrant mutexes over per-device maps, never nested - callers hc_reserve (:3341-3345), hc_pre (:3349, :3358,
  :3367) and rmsnorm (:3325) take and release them sequentially, and no kernel path takes a buffer lock. Same shape
  as hc_part_buf/hc_cnt_buf. hc_reserve(Tc) runs per GPU under cudaSetDevice(gp.dev) at load
  (src/hy4/hy4_model.cu:4963, :5008; Tc is the max chunk rows, :1144), so hc_wsum_buf never grows - and never
  cudaFrees - inside a forward, which is the #1371/pr-take-2 hazard the report claims to follow. rms_wsum_buf is
  fixed-size and made once (a first-call cudaMalloc under the lock cannot deadlock: kernels never take the mutex).
  No new stdout anywhere (kernels print nothing; check() writes stderr, :41-55); no line-interleaving surface added.
- **Generated file**: serve/qfn_engine.py is untouched by the diff (only src/hy4/hy4_kernels.cu and the REPORT
  changed). Side note: in this tree qfn_engine.py's own header (:1-3) says it IS the source, and
  tools/saguaro/extract_qfn_engine.py does not exist here - moot, since nothing engine-side changed.
- **Fidelity to upstream**: each commit's added lines are byte-identical to the upstream-merge extracts the coder
  saved in scratch/ - I re-ran the diffs: 944e5379a vs scratch/up-added.txt (109 lines) and scratch/up-1310-merge.diff
  (identical), d6a1358ea vs scratch/up2.txt (65, the 10ce815e9 merge extract - note up-1312a/b.diff are the two
  sequential PR commits, whose concatenation is NOT the merge state; the merge extract is the right comparator and
  it matches), bb68c5b36 vs scratch/up-1316.diff / up3.diff (34 added + 8 removed, both identical). Caveat: those
  extracts live in this worktree and are coder-supplied; the upstream repo is outside my permitted scope, so I could
  not re-derive them - they are internally consistent (upstream author/date/SHA headers matching the commit
  messages), and the ported code stands on its own correctness review above regardless.
- **Tests**: hy4_kernels_test compiled rc 0 (scratch/build_test.log) and was NOT run - correct, it is a GPU binary.
  The plan names no pytest module, so none was run here (the report says the same; my instructions allow only the
  plan's named modules). I re-verified the report's CPU-only claims instead: fresh nvcc sm_75 compile of HEAD rc 0
  with exactly the five warnings claimed (scratch/rv-obj/compile.log); gates.log shows check_hip_compat rc 0,
  check_pre75 rc 0 over 176 sources (saguaro-ling does compile hy4_kernels.cu - CMakeLists.txt:1476 - so the sm_61
  coverage claim holds), rename_upstream --check rc 0, nvcc sm_61 fatal (CUDA 13 dropped it), and the HIP smoke at
  the same 6 ROCm-only errors at base and HEAD (gcnArchName at :3581-3582 final, :3381-3382 base - verified). The
  manager's batch commands reference real tools with matching interfaces: tools/hip_syntax_check.py,
  bench/hy4/make_prompts.py (out, pack), bench/hy4/kld_seed.py (out, pack, [n_ctx=512], [chunks=8]),
  bench/hy4/run.py (label, --seq, --ids-dir, --exe, --pack, --log, --env append, --clock, rest).
- **House rules**: no attribution lines in any of the four commits (log-range grep); the three ports stack cleanly
  on base 22a0c5500 (parent chain verified); the PLAN file stays uncommitted (excluded), the REPORT committed;
  build dirs, logs and diffs all under scratch/ (untracked); no secrets and no paths outside the repo in the code
  diff (the report's manager commands name /tmp and /opt/rocm for OTHER hosts, which the plan explicitly asks for -
  "write its exact commands into REPORT.md" - and run.py's /tmp/gpu-status claim is the house design).

## GPU tests left for the manager (none run here)

1. HIP build of maya-hy4 + hy4_kernels_test on a ROCm host (report batch step 1; arch flags per the card there).
2. The real HIP syntax check: tools/hip_syntax_check.py on src/hy4/hy4_kernels.cu (report step 2).
3. hy4_kernels_test on the card - the CUDA sm_75 binary scratch/build-hy4-sm75/hy4_kernels_test (content-current,
   finding 4) and/or the HIP-built one (report step 3). Exits non-zero on any differing bit vs the double refs.
4. Decode tok/s A/B on vs =0 with the greedy identity (report step 4) - the two splits' proof; #1316 rides both arms.
5. Logits bitwise cmp with --kld-save (report step 5), plus my addition for finding 1: build d6a1358ea (or base
   22a0c5500) once and run the same cmp as a third arm, so #1316's same-bits claim gets its own in-tree proof.
   Hy4 card tests on mangonel are HELD (PCIe storm resets) - run on mortar 1 GPU and a cleared 2-GPU host, per the
   plan and the report.