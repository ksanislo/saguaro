# CARD RESULT (Ken's M2-family MacBook, 32 GB, tested by the Mac's Claude session 12-01) - FIX-FIRST

FIX-FIRST

Tested saguaro/q1-mp5-metal-yarn @ c5642ed0a. First `git merge saguaro/saguaro/qfn-first` (dev) into this branch: dev
already has the Apple libc++ fix for engines/qfn/src/core/expert_source.cpp:262 (std::atomic_ref<uint64_t>(const_cast
<uint64_t&>(...)) - the Mac build failed on the old atomic_ref<const uint64_t> form). Then fix:

1. `./saguaro.sh --parallel 2` on a QFN config fails to start: the start path (saguaro.py ~5209-5214, from mp4's
   31d0bf9ec) writes "--parallel 2" into the engine args and saguaro-qfn says "unknown argument: --parallel" (it takes
   --batch, derived by serve/qfn_engine.py parallel_args from the config's "parallel" key). For is_qfn_config(cfg): no
   --parallel in args; set cfg["parallel"]=N (pop it at 1). This condition is not Metal-only - check the CUDA/HIP QFN
   start the same way and test both in tools/test_setup*.py.
2. --parallel 2 at the default 262144 context SEGFAULTS on the first two requests (signal 11 at 0x0). Faulting frame:
   the adaptive-tier `adapt` lambda (engines/qfn/src/program/generate.cpp ~12619-12634) at r[e], r = host_res.data()
   + l*n_expert with host_res EMPTY. Why: on Metal, --batch 2 still carves the CUDA-style slot sessions ("2 slot
   sessions on CUDA0 (6.56 GiB each); 0.36 GiB free") and the expert cache ends at 0 slots, so host_res is never sized.
   (a) adapt() must return when the cache has no slots / host_res is empty; (b) on Metal the per-slot session carve
   must not be the CUDA one (the window's own slot state sets are 122 MB each with lazy K/V) - or at least the fit
   must refuse/clamp the batch instead of starving the cache to 0. Unit-test the fit arithmetic.
3. YaRN 1M fails to start on the 32 GB Mac: "saguaro generate: session state allocation failed". The solo session's
   device carve (generate.cpp, "ring, state, tables") scales with --max-context: 6.56 GiB at 262K, 13.00 GiB at 512K,
   ~26 GiB at 1M (> the ~25 GiB Metal budget), so "the load's line at 1M IS the line at 262144" is false here. Either
   make that carve grow with the conversation on Metal, or the setup menu must offer only contexts whose carve fits
   (measured: 512K loads and works on 32 GB: yarn factor 2, short Q&A + an 11.4K recall prompt right).
4. docs/METAL.md: BADM / BT lines are NOT in the engine log or ./saguaro.sh --report (they ride the engine-server
   pipe); name the visible proof instead ("strata metal: 2 batch slots answer from their own state sets ...",
   "saguaro batch: N windows, avg R rows").
PASS as-is: --parallel 2 at --max-context 32768 (both streams together, correct, ~2.5 tok/s each); --context 999999
refused; --context 1048576 writes --rope-scaling yarn / --rope-scale 4 / --yarn-orig-ctx 262144. A 300K needle run at
512K is still going on the Mac (result to follow). No GPU here; the Mac test is Ken's machine.

## Update (the Mac session's FINAL, 12-01 ~23:40 PST)
- The 300K needle at 512K PASSED (tools/needle_bench.py --lengths 300k --depths 90: FOUND, 299,013 prompt tokens, answer
  exact, 2979 s, no crash) - the Metal window's YaRN table is coherent past 262144. 1M could not load on 32 GB (item 3).
- The Mac's own local fixes for items "atomic_ref" (already on dev - take dev's) and 1 ("--parallel" -> cfg["parallel"])
  are in ./MAC-FIXES.patch in this worktree: use it as a reference for item 1 (apply or re-implement; test it).
