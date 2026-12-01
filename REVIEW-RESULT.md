# REVIEW-RESULT (round 2) - G14 SAGUARO_GDN_CHUNK on sm_61: the (cc, optin) arch gate - MERGE-WITH-NITS

Review of `git diff f5a1fee43be699a1af634b8cb0946799b41b8212..HEAD` (7 code/doc commits, the round-2
re-check fix included) against PLAN-g14-gdn-chunk-sm61.md, REPORT-g14-gdn-chunk-sm61.md and
FIX-REPORT.md. Verdict: MERGE-WITH-NITS - nothing blocks; the gate follows the hardware now, the cc-70
numbers are provably untouched, and the CPU gate test is green fresh. Findings by severity below; the
manager's GPU list stands at the bottom.

## Findings

**M (must-fix): none.**

**L1 (low) - the second lock is a silent no-op** (engines/qfn/src/prefill/gdn_chunk.cu:606): a
`gdn_chunk_path_of(...) == 0` return leaves `state`/`oc` untouched - a caller that ever reached it
would get wrong numbers with no message, where the same function's HIP branch (gdn_chunk.cu:583-586)
prints before it refuses. Today unreachable: the only production caller is the dispatch
(engines/qfn/src/prefill/kernels.cu:2740, gated at :2726) and gdn_chunk_parity skips non-Volta via
`gdn_chunk_available()` (engines/qfn/src/kernels/gdn_chunk_parity.cpp:269,272). Suggest a one-line
stderr note in the guard whenever this file is next touched; not worth a commit now.

**L2 (low, docs) - the REPORT's §2 keeps line citations that are now dead** (the SP template at
":80", the `kkt_sp` table at ":586-604"/":633-640"): the round-2 revert removed the template
(`SP = S + 1` is plain again at gdn_chunk.cu:89, `grep kkt_sp` is empty), and the SUPERSEDED banner
(REPORT-g14-gdn-chunk-sm61.md:39-44) labels the §2 text "the round-1 report as reviewed" - correct in
substance, but a reader chasing those §2 citations into the current tree finds nothing there either.

**I1 (informational) - the OFF path now issues one more device query per call** in a PRE75 build:
`gdn_chunk_path()` runs unconditionally at kernels.cu:2715 (cudaGetDevice + the two per-device cached
attribute lookups). Read-only, no output, and the same class of no-context query the pre-existing
`volta` static already makes at first call (kernels.cu:2707); behaviour stays byte-identical (see
checklist). A per-call `chunk_env != 0` short-circuit would skip it - cost is nil, change not asked.

**I2 (informational) - the new `optin[64]` cache** (gdn_chunk.cu:529-541) repeats the pre-existing
unsynchronized-`cc[64]` idiom (:510): concurrent first calls on one device may both query and store
the same int. Same exposure the house accepted for cc[64]; noted, as the FIX-REPORT itself notes.

**I3 (informational) - one refusal line per process** (kernels.cu:2717-2718, `exchange`): a sweep
that flips the switch between launches in one engine logs the line only at the first refusal -
as designed (round-1 L3), keep for log-reading.

**I4 (informational) - dead branch left**: the `#if !defined(__HIPCC__)` / `#else` around `wmma_ok`
(gdn_chunk.cu:607-611) sits inside the function's own CUDA-only `#else` (started at :587), so the
`wmma_ok = false` arm can never compile; pre-existing, untouched by this diff.

## The checklist, item by item

- **Correctness.** The rule `gdn_chunk_path_of(cc, optin)` (engines/qfn/include/strata/prefill/
  gdn_chunk.hpp:98-103) is cc==70 first, then the card's own ceiling: >= 86016 path 1, >= 66048 path
  2, anything else (smaller ceiling, failed query = 0) refuse. The bytes the rule tests are the bytes
  used everywhere: kkt opt-in (gdn_chunk.cu:625-627) == kkt launch (:663) == `kGdnChunkKktSmem`
  (hpp:76, 2*64*129*4 = 66048); wmma opt-in (:628-629) == wmma launch (:659) == `kGdnChunkWmmaSmem`
  (hpp:77-79, 86016 - formula equals the old `WMMA_SMEM`, gdn_chunk.cu:38). `use_wmma` additionally
  requires the wmma opt-in to have SUCCEEDED (:636 `wmma_attr[dev]`), so even a hypothetical cc-70
  reporting a ceiling in [66048, 86016) falls to the FMA path - within its ceiling by the rule -
  instead of dying in a refused wmma launch. A failed cc or optin query returns 0 from the caches
  (:514-516, :534-536) and the forced switch meets path 0: refused, never launched. The dev clamp
  (:602) closes the pre-fix OOB table index. Refusing cc != 70 also covers the latent cc-75 case
  (64 KB ceiling, pre-fix the force died there too).
- **OFF byte-identical.** Env unset: `chunked` is false exactly as pre-fix (kernels.cu:2726 vs
  f5a1fee kernels.cu:2708); the message block needs `chunk_env != 0` (:2716), so OFF prints nothing.
  `=0` unchanged. cc-70 `=1/=2`: the kkt kernel body is byte-identical to f5a1fee (SP = S + 1 at
  :89, same staging/dots), and pre-fix opt-in/launch were already 2*CH*(S+1)*4 = 66048 = the new
  constant - same instantiation, same opt-in, same launch bytes. Verified in the source, not only
  in the report.
- **Locks / threads / stdout.** `attr_mu` acquired exactly once (gdn_chunk.cu:617-635) and nothing
  under it takes another std::mutex; the optin/cc queries run OUTSIDE the lock (:606 precedes
  :621). The refusal is one newline-terminated `fprintf(stderr, ...)` guarded by a single
  `std::atomic<bool>::exchange` (kernels.cu:2716-2725) - one line, no interleaved partial writes.
  The `cc >= 10` branch prints "this device" rather than "sm_00" when the cc query itself failed
  (:2720-2723) - the L2 nit of the previous round, applied.
- **Generated file.** `serve/qfn_engine.py` is not in the diff; `grep SAGUARO_GDN_CHUNK --include=*.py`
  is empty, so no serve/server.py edit and no extract_qfn_engine run was owed - the FIX-REPORT's
  "no Python" claim holds.
- **Tests exercise the change.** gdn_chunk_arch_gate_test takes the sizes from the header constants
  the kernels/launch read (:27-33, static_assert-ed past the 49152 pre-Volta ceiling - the L4 root
  fix), and pins the rule's edges: Pascal-with-49152 refuse (:38-41), wmma tier incl. exactly-at-
  ceiling (:45-47), FMA band incl. 86015 (:51-53), Volta refused by its OWN small ceiling or a
  failed query (:57-61), every non-70 cc whatever it reports (:66-76). CPU cannot cover: the
  exchange guard/message text, the runtime optin cache, and cc-70 bit-identity - those are the GPU
  list; the guard wiring at least compiles here (below).
- **No paths outside the repo, no secrets.** The only absolute path anywhere is the REPORT's text
  mention of the host toolkit (/usr/local/cuda-13.1); code is path-free; no secrets.

## The round-1 nit dispute, adjudicated (round 2 declined two of the previous review's L1 slips)

Checked independently: the pre-fix kkt launch IS at `git show 776675dfd~1:...gdn_chunk.cu` line 606
(the nit's :605 is the `} else {` above it) and round-1's second-lock return IS at 776675dfd
gdn_chunk.cu:570 (the nit's :571 is the `#if !defined(__HIPCC__)` below it). The coder was right not
to "fix" those; the :244-245 citation nit was applied (CMakeLists.txt:244-245 does carry the CUDA-
12.x note). FIX-REPORT's own citations check out too (kernels.cu:2719-2723; the "check() at 39-45"
citation names the round-1 tree the P40 ran, where it is 39-45).

## What ran here (all CPU; no card touched, no engine, no nvidia-smi)

- `gdn_chunk_arch_gate_test` fresh: `g++ -std=c++17 -Wall -Wextra -Iengines/qfn/include` direct ->
  "gdn_chunk_arch_gate_test: ok", rc 0 (scratch/review-arch-gate-test); and
  `ctest --test-dir scratch/b-qfn2 -R gdn_chunk_arch_gate_test` -> test #33 Passed.
- nvcc compile-only, `-arch=sm_75 -DSAGUARO_PRE75_BUILD=1`, of BOTH changed .cu at -std=c++17 and
  c++20: all rc 0, warning-free (scratch/rev-gdn_chunk_pre75*.o, rev-kernels_pre75*.o, .log). `nm`:
  single `gdn_chunk_kkt_kernel` stub (round-1 instantiations gone), `gdn_chunk_cc()` /
  `gdn_chunk_path()` exported (T) - the round-2 symbol shape as claimed.
- `ninja -n -C scratch/b-qfn2 strata_prefill`: no work to do - the changed GPU code is built at HEAD
  in the round-2 tree (build.sh's full 180-target log stands in scratch/b-qfn2.build.log). The
  interrupted first `cmake --build scratch/b-qfn2` was left mid a batch of 17 UNRELATED stale dsv41
  vendor targets; completed them (rc 0, scratch/review-build-finish.log) so the tree is "no work to
  do" again. sm_61 itself remains uncompilable here (CUDA 13.1 drops Pascal) - manager item 1.

## Left to the manager (GPU) - unchanged from the FIX-REPORT, endorsed

1. CUDA 12.x host: `-DCMAKE_CUDA_ARCHITECTURES=61` (turns on SAGUARO_PRE75_BUILD) and build -
   `gdn_chunk.cu` must compile at sm_61; the wmma body is already sm_70-guarded
   (gdn_chunk.cu:243) and the fwd kernel's static smem is 43520 B (red/dlt/As/Ps/ex at :144) under
   the 48 KB static limit - the hpp:86 claim verified by arithmetic.
2. Paul's P40, `SAGUARO_GDN_CHUNK=1` and `=2`: exactly ONE
   `SAGUARO_GDN_CHUNK is not available on sm_61: ignored` per process, a normally answered request,
   no "gdn_chunk kkt: invalid argument", no EngineDied; the sweep's KL row vs the default run
   (tools/card_tests/p40_sweep.sh:145-146, :835) is now an identity check.
3. V100: `ctest -R gdn_chunk_parity` + `gdn_chunk_bench` A/B - the only runtime proof the cc-70
   paths (wmma default, =2 FMA at 66048 B) are bit- and speed-identical to pre-G14.
4. If any non-Volta pre-sm_75-build card appears (e.g. cc 72): one refusal line naming its OWN cc,
   normal answer; the V100 log must show NO refusal line with =1/=2.
5. Full `tools/card_tests/p40_sweep.sh` rerun (both switch rows).

No CHANGELOG line written (house way - the manager's call, carried from both rounds' open questions).
Review writes REVIEW-RESULT.md only.
