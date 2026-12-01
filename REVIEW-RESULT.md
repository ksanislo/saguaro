# Review - L3 (saguaro/q1-l3-ling-cpu-pascal-hip), diff 79c236a..42425b5

**MERGE-WITH-NITS**

Reviewed `git diff 79c236a23bd0c81a315c735bde6ee645b8a344ac..HEAD` (16 files, +577/-115) against
PLAN-l3-ling-cpu-pascal-hip.md and REPORT-l3-ling-cpu-pascal-hip.md. No correctness bug found that
blocks; every deferred risk is one this box cannot run (no CUDA 12.x, no ROCm, no GPU) and each is
already listed as a card item in the report. Re-run by this review (all CPU, one at a time, the
sm_75 tree at HEAD rebuilt first: `ninja -C scratch/l3-cfg saguaro-ling + the six ling test targets`
- "no work to do", i.e. the build is current with the tree): ling_unit_test PASSED,
ling_mv_heads_test PASSED, ling_gu_clamp_test 480/0 with the AVX1-rows line, ds4_iq1_rows_test 36/0,
ds4_mx_rows_test 74,392/0, serve.test_server 197 OK, tools.test_ling_fit 12, tools.test_setup_ling 32,
tools.test_docs_new_engines 7, tools.test_hip_archs 5, tools.test_hip_compat 5, tools.test_maya_hip 64,
tools/check_hip_compat.py clean - all matching the report's numbers. ling_kernels_test was built but
not run (it exercises the wmma kernel; a GPU run is the manager's).

## Verified correct / behaviour-with-feature-OFF unchanged

- **TILE 16 (src/kernels/cuda/glmd_dec.cu:81-225)**: lanes 16..31 clamp their staged-row read
  (`Lc`, :166) and go invalid (:184 - `lane < TILE &&` short-circuits, so the uninitialized
  `s_cell[16..31]` of the tile loop is never read); the -INFINITY weights they contribute are
  already what padding cells do (:188-192), the O loop reads only staged rows `c < TILE` (:199),
  and the smem arithmetic (:90-91) matches `smem_bytes(hpw, tile)` (:486-488). 16+16 online-softmax
  steps are f32-associativity-only apart from TILE 32, as the report claims.
- **Defaults keep the old bits**: `n_splits` with tile=32/min_tiles=1 reduces to the pre-L3
  expression exactly (:56-59); `dev_cfg` tries {2,32} then {1,32} in the old order and only then
  {1,16} (:527-559), so every device that fit before picks the identical form and never reaches the
  log at :562-565; both combine launches pass the split kernel's own tile/min_tiles (:645-646,
  :679 vs :93, :296, :456), so S matches on both sides in all four paths.
- **any_device (#1342) is a CUDA no-op**: `auto_device` returns true on every CUDA device
  (:504-513), so `c.on || (any_device && c.hpw > 0)` (:615) decides identically to `c.on` there;
  the only two callers that pass true are ling's (src/ling/ling_model.cu:2136-2137 and the AMD
  per-row window :4121-4124, the latter inside `#if defined(MAYA_USE_HIP)` at :4118), matching
  upstream d0969995a's ling hunks byte for byte (scratch/pr1342-ling.diff).
- **#1346 port is faithful**: mla_dec_rdna_kernel, rdna_lat_h8, rd::wmma/row_of, the non-gfx11 trap
  arm and rdna_dec_cfg compared line by line against scratch/pr1346.diff - identical except the five
  documented `MAYA_`->`SAGUARO_` env/log renames (:585, :594-595, :602; SETTINGS.md table) and the
  merged `n_splits(n, s_max, kTile, min_tiles)` / combine-tile signatures, which pass kTile where
  upstream had no tile arg (same value). The only `MAYA_GLMD_MLA_DEC_RDNA` left in the diff is the
  report's own OQ3 line. Kernel grid/part layout matches mla_dec_kernel's (pb at
  (b*n_head+h0)*kPart, :425-435 vs :217-222; combine :462/:481 reads the same), s_max clamped to
  kMaxSplits=64 (:596) against the kMaxSplits-sized part buffer (:625, ling_model.cu:823). All
  device code sits under `MAYA_USE_HIP`/`__HIP_DEVICE_COMPILE__` (:241-251, :248, :445, :572, :635),
  so the CUDA build - and every CUDA device's behaviour - is untouched.
- **Step 1 claim is real, not hoped for**: CMake's saguaro-ling line compiles
  src/hy4/ds4/ds4_iq_cpu.cpp (CMakeLists.txt:1158), which includes iq_avx1_kern.inc (:956), routes
  own_rows through avx1::rows (:963) and gates own() on avx1::supported (:1358); the check line is
  the pre-existing saguaro.py:1434-1453 (`cpu_avx1_rows` / `note_no_avx2`), whose body is unchanged.
  `ling_avx2_available` is gone with no dangling reader, and the only `LINGF.unsupported` caller in
  the tree is saguaro.py:10213 (serve/models.py imports ling_fit only for the planner). The
  CMake arch filter now keeps >= 61 and still drops 60, which is deliberate (DP4A is a 6.1
  instruction; refusal names 6.1 - tools/ling_fit.py:61-64, :325-328).
- **Generated file**: the diff touches nothing under serve/ (zero lines), so serve/qfn_engine.py
  stayed untouched; no generator needed. No secrets, no out-of-repo paths in the diff.
- **Locks / stdout**: no mutex exists or is nested in glmd_dec.cu (the per-device caches were
  already lock-free statics); the three new log lines are one single `std::fprintf(stderr, ...)`
  each (:563, :599, :602), the same mechanism and single-line discipline as the file's existing
  `launch_ok` stderr line (:37) - no stdout writes, no interleaving.

## Findings by severity

1. (Medium, accepted-deferred) No host test covers the new code paths: TILE 16 never runs
   numerically anywhere before a P40 (tests/ling_kernels_test.cu still only exercises the wmma
   kernel and was not touched), `mla_dec_ok(any_device=true)` has no test on any device, and the
   RDNA kernel does not even *compile* in a CUDA build (MAYA_USE_HIP gate), so its only syntax
   gate is a future ROCm pass. The report owns all of this (items 1-6 of "What a card test must
   check"); RDNA is off by default, so the exposure until a card runs it is the P40 decode only.
   No change requested - just confirm the manager actually runs card items 1-5 before P40/AMD
   users are pointed at this branch.
2. (Low, inherited) `rdna_dec_cfg()` writes `c.state/s_max/min_tiles` and prints without
   synchronisation (glmd_dec.cu:578-606); two threads racing through the first `mla_dec` on one
   GPU could duplicate the log line or observe a half-written config. This mirrors the pre-existing
   `dev_cfg` pattern (:514-519) and comes from upstream; the values written are always identical
   (env + device), so it is benign in practice. Worth one note in the next upstream sync, not a fix.
3. (Low) tools/test_ling_fit.py:207 asserts the cc-60 refusal contains "Pascal", which every
   CUDA refusal message now contains (tools/ling_fit.py:326-328) - the assertion would also pass
   for a 5.2 refusal. Assert on the cc value ("6.0") or "6.1" instead to pin the "6.0 refused by
   name" claim the step-2 commit message makes.
4. (Nit) README.md:55 nests a parenthetical inside the Pascal sentence ("...and Ling-3.2-air with
   its own kernels (Ling takes 6.1 cards: P40 / GTX 10, not the P100) (Qwen on a P40: ...)");
   cosmetic. The report's own "36 and 54 divided by 1024" log-line follow-up (1d20b8910) is
   consistent with the code as committed (`%zu B` at glmd_dec.cu:563-565).
5. (Note) The sm_61 compile itself is unverifiable here (this box only has CUDA 13.1, which dropped
   Pascal - CMakeLists.txt:1098-1103 says so); likewise `tools/hip_syntax_check.py` cannot run
   without ROCm and still lacks L2's src/ling flags arm (03bb04ada, sibling branch). Both are
   listed in the report's card section; nothing to do on this branch.

## GPU tests left to the manager (this review ran none)

All card-box items of the report, unchanged and endorsed: (1) CUDA 12.x sm_61 build + P40 run,
expecting exactly one "takes 16-cell tiles (37056 B ...)" line and no "refused shape"; (2) longer
greedy answer + prefill on the P40; (3) RX 7900 XTX without env must now decode (the #1342
regression); (4) same card with SAGUARO_GLMD_MLA_DEC_RDNA=1 (log line, correctness, drafting
acceptance, speed) and the "ignored (not gfx11)" line on gfx1201; (5) ROCm hip_syntax_check of
src/kernels/cuda/glmd_dec.cu at --arch gfx1100 and gfx1201 (needs L2's src/ling arm); (6) the
TILE 32 vs TILE 16 max-|difference| comparison nothing else covers.
