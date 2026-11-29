# FIX-REPORT - P125u card-test round 2 (FIX-FIRST) - the elastic commit's maps are what this ROCm refuses

The review (REVIEW-RESULT.md, 11-28 round 2, mortar RX 9070 XT 16 GB, logs `ref/card-mortar-c2/`): after the
fix round, `--max-context 32768` loads (every expert in VRAM, K / V 1.31 GiB) but `--max-context 262144`
STILL fails to load. Read `engine-262144.log` to the line it exits on: which allocation is still sized by the
ceiling, and why the fix round's change did not take on this path (HIP? the drafter path? a second buffer?).
The bar is unchanged: 262144 loads with the same expert placement as 32768, the drafter left out or in exactly
as at 32768. FIX-FIRST 2: if the load still takes minutes before failing, make the failed fit fail fast.

Two FIX-FIRSTs; the first is fixed in `d443fd23f`, the second needed no change (it already holds - said below).
The merge review's (c380b5afb) still-open MEDIUM and nits are cheap, so they are fixed too (`d443fd23f`,
`c775b6797`). No GPU was touched (none on this box), no server started; the fixes rest on the two card rows,
the plan's host-side test, a CUDA sm_75 rebuild in the NEW dir `scratch/build-ik2-elastic-3c`, and a HIP
syntax check against the stub. `serve/qfn_engine.py` is untouched - no Python changed, so
`extract_qfn_engine.py` had nothing to regenerate.

## Finding -> fix

1. **FIX-FIRST 1 - 262144 still fails to load** - **fixed** (`d443fd23f`).
   - **Where it exits** (`ref/card-mortar-c2/engine-262144.log`, 0.4 s after the dense weights, before the
     drafter try or the expert cache): `elastic K / V: the committed 64 MiB of the global layers' cache did
     not land: hipMemMap failed`. The first range's commit dies in `hipMemMap` - so the drafter path and a
     second buffer are ruled out by the log itself (the engine never reached them), and the answer is the
     HIP path's commit.
   - **Which allocation is still sized by the ceiling:** the elastic range's **address reservation** -
     `open()` reserves the ceiling's cap (262144 rows x 2 KiB = 512 MiB a range, 16 ranges, 8 GiB of VA).
     That is by design (the base pointer must never move, and the round-1 row proves the reservation
     itself lands: the old per-granule code mapped into the same 512 MiB reservations). What does NOT land
     is the round-1 fix's **map pattern**.
   - **Why the fix round's change did not take on this path:** it did take effect - one `hipMemCreate` per
     commit instead of ~512 per-granule objects, which is why this row dies in half a second instead of
     five minutes - but the pattern it introduced, granule-sized `hipMemMap`s at increasing **offsets**
     into one big allocation, is what this ROCm (7.1, RDNA4) refuses. The card has only ever landed
     whole-allocation maps at offset 0: every offset-0 map of the 11-28 per-granule row succeeded, and this
     row's first offset map failed.
   - **The fix:** the HIP `Range::commit` now maps its one allocation **whole, at offset 0** - the
     object-count win stands (16 creates + 16 maps at the start commit, not ~500 objects). A chunk stays
     individually unmappable because `hipMemUnmap` takes a granule-aligned *range*, not a whole mapping:
     `shrink()` gives back its chunk-aligned span in one unmap (the old granule-by-granule loop cost a
     driver call per granule for the same pages), and the failure unwind unmaps what this call mapped in
     one call. The reservation is aligned to the **recommended** granularity where the driver reports one
     (the minimum can be finer than an allocation's backing pages, and a whole allocation lands only on a
     VA those pages agree with - the belt for the other way this row could have been failing). The create
     error now carries its code instead of always claiming OOM (the merge review's INFO), and the map
     error names the size and offset for the next card row.
   - **Why the bar should hold at 262144:** the start commit is 16 objects - at the round-1 row's measured
     ~22 MiB fee an object, ~0.35 GiB instead of the ~12 GiB the 512 granule objects ate - over 1.0 GiB
     mapped; dense 0.79 + K / V 1.0 + fee + work buffers 0.85 leaves ~12.2 GiB free, the drafter try
     (sized by the committed 32768 rows, 0.73 GiB) beside the experts' 11.73 GiB `keep` is skipped, and
     the expert cache takes its 11.45 GiB: every expert stays in VRAM, the same placement as the 32768
     row, the drafter left out exactly as there (0.23 GiB short).
   - **CUDA branch unchanged:** `cuMemMap`'s offset maps are NVIDIA's documented pattern (the finding is
     this ROCm's `hipMemMap`); the CUDA path compiles as before.

2. **FIX-FIRST 2 - a failed fit must fail fast** - **no change needed; it already holds.**
   - The round-2 row fails 0.4 s after the engine starts (`hipMemMap` returns at once and the load dies),
     not five minutes: the round-1 commits killed both long paths - the ~512 per-granule driver round-trips
     and the two doomed drafter attempts (a try that cannot fit is recorded short and skipped, 610d11aa2).
     After this round's fix a still-failing commit dies at the same first call, now with the size and
     offset in its message; nothing else in the load runs before it.

3. **Merge review (c380b5afb) MEDIUM - the drafter try-skip decides on the estimate** - **fixed**
   (`c775b6797`). The skip is gated on the elastic start (`g_kv_vmm`) and a local drafter: the estimate
   decides only where the doomed ceiling-row tries were the five minutes, never for a
   `SAGUARO_IK2_DRAFT_GPU=N` drafter whose VRAM is GPU N's while the measured free is GPU 0's; everywhere
   else the measurement stays the decider, as P125e had it.

4. **Merge review NITs** - **fixed** (`c775b6797`): the `load mem` lines and the per-try drafter lines
   print only on a VMM-backed start (they are the elastic feature's instrumentation; an OFF-path load
   keeps its quiet log); the KVVRAM comment says what READY can show after the auto-drafting trial's
   give-back to 0 - committed below the start step, the first conversation's `kv_grow` taking those
   chunks again. The INFO (the HIP create error always claiming OOM) rode in with `d443fd23f`.

## Manager checks

- **No GPU was run and none exists here**; no server started. `ref/card-mortar-c2/` logs read-only.
- **Build**: `cmake -B scratch/build-ik2-elastic-3c` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA-only;
  the new dir the review asked for), `--target saguaro-ik2 ik2_plan_test`: exit 0, only the three
  pre-existing unused-declaration warnings (`g_apu`, `kFaRawQ4`, `Shards::num`).
- **The plan's module, run alone**: `ik2_plan_test` -> `ok` (the high-water and free-chunk-list
  arithmetic, untouched this round). No other test module is named by PLAN-p125u-ik2-elastic-3.md.
- **HIP**: the ROCm headers do not exist on this box, so the `ik2_vmm.hpp` HIP branch was syntax-checked
  against the minimal stub (`scratch/tx/`, extended with `hipMemAllocationGranularityRecommended` and
  `hipErrorOutOfMemory`); the CUDA branch compiles under CUDA 13.1 headers in the build above.
- **Generated files**: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and
  `tools/saguaro/extract_qfn_engine.py` appear in no commit of this round.
- **Behaviour when the elastic start is NOT taken**: unchanged except the logging - no `Range` is opened,
  the load mem / try lines go quiet (nit 4), and the drafter try loop measures as P125e did (finding 3).
