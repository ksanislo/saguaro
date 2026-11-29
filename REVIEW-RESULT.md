# P125u card batch 6 (mortar, HIP) FAIL + ROOT CAUSE (manager's escalated diagnosis) - FIX-FIRST
The 262K growth read still fails: "hipMemSetAccess failed - the expert tier was asked and had no room left to give",
3072 experts resident, experts_demoted=0. Logs: ref/card-mortar-c6/. Root cause and fix spec below - implement it.

## Root cause
A. The give-way never runs: kv_take (ik2_main.cu:2094-2100) exits early because EC.pools_vmm is false - the expert
   pools fell back to plain hipMalloc at load: pool_vmm_open (1111-1119, called 1337-1342, 1502-1507) failed, its verr was
   dropped, nothing logged, and ONE failed pool turned pools_vmm off for every pool. kv_take's err (terr) is dropped too
   (kv_grow 617-619, 628-633), so only the generic "no room left to give" (646) was printed.
B. Why pool_vmm_open failed: ik2's HIP Range (ik2_vmm.hpp:298-404) commits a multi-chunk hipMemCreate + one hipMemMap +
   hipMemSetAccess per step into one reservation; on this ROCm only the step at offset 0 lands (load + the first K/V
   commit), every later step fails (the K/V grows in card-mortar-c3/c6, SetAccess). The hip error codes are dropped
   (366-367). QFN's HIP VMM grows fine on the SAME card (engines/qfn/src/core/vmm.cpp:228-320: one hipMemCreate per unit
   mapped at its own offset, reservation alignment fallback 0, unmap per unit).
C. Even with A+B fixed HIP returns nothing: Range::shrink (381-394) unmaps [round(bytes), mapped) in ONE hipMemUnmap that
   starts mid-mapping / spans several mappings -> ROCm refuses (log lines 52, 57: "refused the give-back on 16 of 16
   buffers (code 1)" = hipErrorInvalidValue). On ROCm one mapping = one allocation: memory returns only in whole allocations.
Platform-independent: (i) terr/verr dropped; (ii) a refused commit only asks the tier when short_of() > 0 (628-629) - the
39108 case never asked although the tier had 11 GiB; (iii) one failed pool disables the whole tier. CUDA, quieter: physical
memory frees only when every mapping of a handle is gone, so a give-back of part of a commit span frees no VRAM and kv_take's
straddling 64 MiB unit frees nothing yet freed/got count it.

## Fix specification (in order; commit each)
1. Log the driver codes in every err: HIP (hipMemCreate 337, hipMemMap 343, hipMemSetAccess 366-367, hipMemAddressReserve)
   with the hipError code + hipGetErrorString; CUDA branch with the CUresult.
2. HIP Range = one allocation per unit (QFN's shape): size_t unit (set in open, a multiple of granule_rounding(dev));
   std::vector<hipMemGenericAllocationHandle_t> h (one per unit; 0 = unmapped). open(d, bytes, unit, err): cap =
   round_up(bytes, unit); hipMemAddressReserve with alignment granule_rounding(d) - if SetAccess still fails, retry the
   reservation with alignment 0 as QFN does. commit(bytes): for units i from mapped/unit to ceil(bytes/unit):
   hipMemCreate(unit) -> hipMemMap(base + i*unit, unit, 0, handle) -> hipMemRelease(handle); then ONE hipMemSetAccess over
   the newly mapped span; on failure unmap only this call's units, one by one. shrink(bytes): round bytes UP to unit,
   hipMemUnmap one unit at a time from the top down; stop at the first refusal, keep `mapped` honest, return the code.
   close(): unmap every unit, then hipMemAddressFree.
3. CUDA Range: the same unit shape (one cuMemCreate per unit, its granules mapped inside it if simpler) so shrink stops
   only at unit boundaries and VRAM is really returned per unit.
4. Callers pass the unit: K/V (ik2_main.cu:9056-9057) unit = g_kv_chunk_b; pools (pool_vmm_open 1111-1119) open(dev,
   bytes, 64 MiB) + one commit(cap) (no loop); take_plan (2122-2124) uses P.resv.unit (not .gran) so plan.freed counts whole
   units only; shrink to round_up(n1*slot_bytes, unit).
5. Pool open failures (1337-1342, 1502-1507): log verr ("saguaro ik2: expert pool %zu not reclaimable (%s): plain
   allocation"); mark only THAT pool (resv.base stays 0), never clear pools_vmm for all; kv_take's guard (2097) becomes
   "no pool has resv.base"; close() after a failed open (with step 2 it really unmaps).
6. kv_grow (608-647): print terr whenever kv_take returns false ("saguaro ik2 kv: the expert tier did not give way:
   <terr>"); on a refused commit (629) ask the tier for max(short_of(), need_b + floor_b) even when short_of() is 0.
7. Invariants: kv_take's all-streams sync (2102-2106) and the g_s sync before shrink (2181) stay before every unmap; the
   table rewrite (2199-2213) after the moves, before the next launch; floor max(P.n_load/4, 1) from the load-time count;
   the K/V give-back/repair (2025-2058) unchanged but per unit; kv_grow's memset from each range's own pre-commit mapped.
8. Tests: tests/ik2_plan_test.cpp:176-188 - take_plan/pool_mapped with a 64 MiB unit (whole units only; the straddling
   unit counts nothing); restore the dropped not-`--parallel` case from round 3's NIT.

## Log lines to add (the next card run must show the give-way)
- load per pool: "saguaro ik2: expert pool %zu on VMM: %zu MiB in %zu units of %zu MiB (reclaimable)" or step 5's line;
- load K/V: "saguaro ik2 kv: %zu buffers, unit %zu MiB, %zu units committed each";
- kv_take per pool after shrink: "saguaro ik2 kv: pool %d gave %d experts, unmapped %zu of %zu units (%.2f GiB), free %.2f
  -> %.2f GiB" (mem_info before/after - free rising is the proof); the existing "expert tier gave way" line (2232) also
  prints "asked %.2f GiB";
- kv_grow success after a take: "saguaro ik2 kv: grew to %d chunks (%d positions) after the tier gave %.2f GiB; free %.2f GiB";
- refusals: "... unmap refused at unit %zu (hip %d %s)", "... commit refused at unit %zu: hipMemSetAccess (hip %d %s)";
- KVVRAM (10899): add pools_vmm=%d units_returned=%zu.
Pass on the next card row: the 60K read answers 200, experts_demoted > 0, free rises after "pool N gave".
Build saguaro-ik2 for CUDA sm_75 in a NEW dir under scratch/ + a HIP syntax check; run tests/ik2_plan_test and the ik2
tests. Do not start servers or touch GPUs. FIX-REPORT.md: step -> what changed (file:line).
