# P125u merge review (local agent, no GPU) - diff d210adc7..a53228f1f against PLAN-p125u-ik2-elastic-3.md and the coder's report. Verdict: FIX-FIRST.

Note: the brief's REPORT-p125u-ik2-elastic-3.md again does not exist in this tree; the report reviewed is
FIX-REPORT.md (both P125u FIX-FIRST rounds live there, card round 3 + merge review 11-29). The last round's
CRITICAL 1, MEDIUM 2 and all three nits plus INFO 1 are verified fixed (below). One new MEDIUM, found in the
give-back's bookkeeping the last round's INFO waved through.

## MEDIUM 1 - a partially refused give-back leaves buffers mapped below the shared chunk count, and the next grow never remaps them: a later request writes into unmapped VA
kv_give_back shrinks every range to the same byte target and re-derives the shared counter from what ANY buffer
still maps (ik2_main.cu:1991-2002: `still = max(mapped)`, `g_kvc.used = ceil(still / g_kv_chunk_b)` when
`still > bytes`). The buffer(s) whose unmap the driver refused keep their higher `mapped` (ik2_vmm.hpp:233-249 CUDA,
380-396 HIP), so the count is right for them - but the buffers whose unmaps LANDED now stand at
`keep * chunk_b < used * chunk_b`: chunks counted committed, unmapped in those ranges.
kv_grow then early-returns on the count (ik2_main.cu:584-585: `if (need <= g_kvc.used) return true;`) - commit_all
never runs, so the lagging ranges are never remapped. The next request whose rows reach those positions writes
them absolutely (the write epilog's `write_kv_cap`/`wcap` at ik2_main.cu:2465, 3785, 4903) into unmapped VA of the
landed buffers: kernel fault, engine down. That is the manager's rule from the other side - the VA a kernel is
about to read and write must hold pages - and the 1.2.4-pre crash's class.
The last round's acceptance does not cover this direction: FIX-REPORT.md:190-191 says a refusal "self-heals on the
next commit remap", which is true for a buffer left ABOVE the count (kv_grow's fire-and-forget rollback at 595-598,
a grow past `used` runs commit_all from each range's own `mapped` and reconciles) and false for one left BELOW it,
because the early return at 584-585 skips the commit entirely.
Reachability: only after a give-back the driver partially refused - precisely the failure class the 11-28 MEDIUM
(076260270) added the status/witness machinery for, on the ROCm whose refusals this diff has already seen
(d443fd23f). Nothing on the NVIDIA path refuses today, so no card row has met it; the invariant is still broken.
Fix (cheap, host-side, between requests): in kv_give_back, when `still > bytes` re-commit the ranges that landed
back up to `still` in the same loop (Range::commit is idempotent from its own `mapped`, so the refused ones are
no-ops); or drop kv_grow's count-only early return and let every commit reconcile, which also fixes the sub-case
below. Sub-case, same root: kv_grow's memset starts at `old` (636-638), so on a grow PAST `used` a lagging range
remaps [its `mapped`, old) as fresh pages that are not zeroed - a SAGUARO_IK2_DEPTH read there sees garbage, not
zeros; start each range's memset from that range's own pre-commit `mapped`.
Test note: the unit tests hold the list's arithmetic (tests/ik2_plan_test.cpp:128-171) but nothing pins the
kv_give_back / kv_grow pairing, and the card probe only greps log lines (tools/card_tests/ik2_kv_start.sh:188-193) -
a card row cannot catch this either, only a refusal does.

## INFOs
- kv_give_back / kv_take say they "wait for every GPU's streams" (ik2_main.cu:1977-1979, 2044-2045) but wait
  `D.s` and `g_kv_cs` only, never the per-device copy stream `D.cs`; mm3's ctx_take device-syncs instead
  (src/mm3/mm3_model.cu:602). Unreachable on this start (cs copies exist at load - warm/preload - and
  EC.pools_vmm / elastic_start exclude the offload and streaming starts, 9778, ik2_plan.hpp:40-44), but a
  cudaDeviceSynchronize or adding `.cs` would make the comment true.
- kv_take returns true after freeing less than asked (walk ends at the floor, 2140; return 2183); kv_grow then
  retries the commit short and the request-top NOTE says the expert tier "had none left to give" (11346-11349)
  after it did give some. The stderr line's figures tell the truth (2170-2173); wording only.
- That NOTE also says the tier "was asked" when short_of() saw enough free and only the commit failed - kv_take
  runs there only when the measured free was short (606-611).

## Verified - manager's checks and the last round's seven
1. No unmap while a kernel can still read: kv_take's compaction copies (ik2_main.cu:2095-2103) are waited for by
   the per-pool `cudaStreamSynchronize(g_s)` at 2114-2119 before that pool's shrink at 2124, the final wait 2157 -
   mm3's proven shape (mm3_model.cu:629-633: sync, then the shrink loop); ik2_main.cu now has that line.
   kv_give_back syncs the streams at 1978-1979 before any shrink (1991-1998) and runs only with the request over.
   The commit-rollback unmaps stay fire-and-forget, as accepted ("that path is already dying"). No fourth unmap
   site. The 1.2.4-pre trim's pattern - repeated.
2. Floor fix (MEDIUM 2): Pool::n_load (1098) set at both load paths (1308, 1473); floor `max(P.n_load/4, 1)`
   (2061-2063); `got` is the mapped delta and `progress = got > 0` (2130-2137); a refusal breaks the walk and
   bars the while (2053, 2126, 2138); freed == 0 names the stop that happened (2159-2164). The request-top NOTE
   dropped its fixed floor clause (11346-11349).
3. NITs taken: g_kv_taken_experts printed (2170-2173, and experts_demoted= on the KVVRAM line 10838-10842);
   kv_take's NOTE gated on `note` like give_back's (567-570, 580, 608, 618; decode_greedy's kv_note 7516/7530,
   trial passes serve_maya 10760; CLI keeps the default); the CUDA branch takes the HIP pairings -
   granule_rounding's `rec >= g && power-of-two` check starting from granule() (ik2_vmm.hpp:125-136) and the
   recommended-aligned reservation with cap rounded to it (147-177; HIP mirror 284-292, 302-329).
4. INFO 1 taken at the walk (2064-2067); INFO 2/3 left exactly as reviewed.
5. HIP parity for every VMM call, both branches plus the no-API stub (ik2_vmm.hpp:23-256 CUDA, 258-403 HIP,
   405-426 stub): attribute/granularity x2, AddressReserve/Free, Create/Release, Map/Unmap, SetAccess - pairs at
   86-97/270-278, 147-177/302-329, 181-227/334-376, 233-249/380-396, 250-255/397-402; the configure gate
   SAGUARO_IK2_HIP_VMM in CMakeLists.txt (check_cxx_source_compiles).
6. OFF path byte-identical: SAGUARO_IK2_KV_START=0 (or any non-elastic card) leaves g_kv_run == g_kv_commit == ctx,
   and every touched print reduces to its old bytes (INFO ctx= 10810, READY 10846, @READY 10848, GEN guard
   11322, STAT kv_cap 10911, CLI die text restored 11866, Vi.kv_cap 8904, write caps = Ly.kv_cap 2465/3785/4903,
   spec_rows true 11468); kv_grow / kv_give_back / kv_take / load_mem / the drafter try lines return at their top
   (581, 1973, 2038, 1722, 9683/9692/9726). pools_vmm false keeps the plain cudaMalloc pools (1316, 1481).
7. Locks / threads / stdout: the diff adds no mutex, no thread; the kv code runs on the request thread only,
   between requests - kv_grow call sites 7530, 10518, 10730, 11344, 11871, 11988 and give-back sites 10775, 11437,
   11628, 11850, none inside a token's path (grep over the decode/forward loops). NOTE lines printf+fflush on
   stdout from that one thread, gated on serve_maya; the always-on witnesses are stderr; the stdin reader thread
   prints nothing and only sets g_cancel. No nested lock - there is no lock.
8. Generated file: serve/qfn_engine.py is not in the diff; it is generated from engines/qfn/serve/server.py by
   tools/saguaro/extract_qfn_engine.py (its SRC line), and neither it nor engines/qfn/ changed - nothing to
   regenerate. Last touch to the generated file predates the range (4e4265202).
9. Paths / secrets: the 13 changed files are all in-repo; the card test drops the api_key from its config copy
   (tools/card_tests/ik2_kv_start.sh, `cfg.pop("api_key", None)`) and writes only under its --out folder.
10. The plan's a4 shape is there: the high-water across the slots (kv_live 10544-10548 on ik2_plan.hpp:87-92), the
    free-chunk list (ik2_plan.hpp:100-120), give-back at request end / cancelled read / grow-failure end / the
    pre-READY trials, stats line beside the VRAM map (KVVRAM dev= at 10832-10842). The counters become the free
    list (g_kvc, 562) and re-committed chunks are memset (625-641).
11. The tests really exercise the change: tests/ik2_plan_test.cpp's 100 checks include the a4 high-water and
    free-list block (112-171: the 262144 walk, the early-stop slack, reset gives all) and the b4 take_plan block
    (173-239: the mortar pool's 400/401-slot figures, the floor walk, the lazy-copy skip, the order).

## Ran (the plan's named modules only, one at a time; no GPU)
- `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_review3 tests/ik2_plan_test.cpp &&
   ./scratch/ik2_plan_test_review3` -> `ik2_plan_test: ok`, exit 0.
- Fresh `scratch/build-ik2-elastic-3h` (CUDA 13.1.115, arch 75, Release):
  `cmake --build scratch/build-ik2-elastic-3h --target saguaro-ik2 -j 8` -> exit 0, only the three pre-existing
  warnings (kFaRawQ4, Shards::num, g_apu); log scratch/build3h.log.
- Both HIP branches of ik2_vmm.hpp syntax-checked against the stub headers (scratch/tx/stub, MAYA_USE_HIP with
  and without SAGUARO_IK2_HIP_VMM) with open / commit / shrink(bytes,&code) / the default-arg rollback call /
  granule_rounding / close instantiated - clean.
- The plan names ik2_plan_test and the saguaro-ik2 sm_75 build in a new scratch dir; exactly those were run.
