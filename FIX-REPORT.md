# FIX-REPORT - P125u card-test review (FIX-FIRST) - the 262144 start still costs the experts their VRAM

The review (REVIEW-RESULT.md, 11-28, mortar RX 9070 XT, logs ref/card-20261128/) says the elastic start is
announced at `--max-context 262144` (global K / V committed for 32768, "the experts keep the freed 7.0 GiB") yet
the load still exhausts the card: the drafter is left out 11.73 GiB short and `ExpertCache::init` dies on
`--cache-gb too small: need at least 547 MiB` - five minutes after the engine started, where 32768 loads in nine
seconds. Two FIX-FIRSTs and one nit, each fixed in its own commit; one pending tree change was verified and
committed too. No GPU was touched (none on this box) and no Inkling weights exist here, so the fixes rest on the
card logs, a code audit of every candidate the review named, the plan's host-side test, and rebuilds of
`saguaro-ik2` for CUDA sm_75 in the NEW dir `scratch/build-ik2-elastic-3b`. `serve/qfn_engine.py` is untouched -
no Python changed, so `extract_qfn_engine.py` had nothing to regenerate.

The two card numbers bracket the fault tightly: the shortfall grew 0.21 -> 11.73 GiB between the 32768 and the
262144 row (the 11.45 GiB `keep` figure says the card was empty when the drafter's fit was measured), and the
whole difference arrives with the elastic start, since at 32768 (start = ceiling) `g_kv_vmm` never engages and no
virtual-memory call runs at all.

## Finding -> fix

1. **FIX-FIRST 1 (HIGH) - something besides the global layers' K / V still costs the ceiling at the load** -
   **fixed** (a42977260), **measured** (a0f4ab25d).
   - **The commit's own objects are the answer the review's first candidate was pointing at.** The committed
     *bytes* do follow the start step - but `ik2::vmm::Range::commit` (src/ik2/ik2_vmm.hpp) put VRAM behind them
     **one `cuMemCreate` / `hipMemCreate` per granule**: the load's commit is 16 ranges (8 full visits x K and V)
     x the commit's granules - ~512 separate physical allocations on a 2 MiB granule, at the exact load step the
     timing places the stall. On the tested driver each object carries a fee above the bytes it maps (and its
     minutes): 512 objects x an order-N page rounding is the 11.4 GiB the two rows differ by, and the driver
     round-trips are the five minutes. Fix: **one allocation per commit call** for the whole committed span, with
     the maps kept one a granule at increasing offsets into it - a chunk stays a whole, individually unmappable
     mapping, so `Range::shrink`, a4's give-back, the access grant, the failure unwind (unmap what this call
     mapped, the earlier commit stands) and every caller are byte-unchanged in behaviour. CUDA and HIP alike, in
     the same symmetric shape; the commit's later callers (`kv_grow`, one call per request, one chunk span or a
     few) take the same single-object path, so a grow is no longer hundreds of objects either.
   - **Every candidate the review named, audited and where it stands:**
     - *the drafter's context rows* - committed, not ceiling: `ik2::draft::load` is called with `g_kv_commit`
       (ik2_main.cu's try loop; `context_rows(32768)` = 32768 rows = 128 MiB FP16), and past those rows a
       request runs undrafted (`ik2_draft.hpp`'s `context_rows` contract, guards at ik2_main.cu:7245 / :11111 /
       :11518). No change needed.
     - *anything the try allocates that `destroy()` / `cudaFree(g_taps)` does not give back* - audited clean:
       every load allocation is tracked into `d->mem` (the `Track` at `load()`'s top), the fold's kept tables
       (`fold_w` / `fold_q`, `base`, shortlist) sit in their own `Track kept(&d->mem)` scopes and its temporaries
       are explicitly freed (ik2_draft.cu:844-849, 877, 896-910), `destroy` frees the tracked set, both pinned
       host buffers and any recorded graphs, and the loop frees `g_taps`. Nothing escapes; no change.
     - *the prompt-lookup window / room* - the suffix drafter (src/spec/suffix_drafter) is host-side;
       `g_lookup_room` only reserves from the expert cache's budget on the dynamic offload layout (never taken
       with the elastic start). Nothing device-side is ctx-sized. No change.
     - *the sliding / local layers* - `Vi.kv_cap = min(ctx, window + max(chunk, kBlock))`: window-bounded
       (~2048 rows for this model's 20 sliding layers), identical at both ceilings. No change.
     - *RoPE / position tables* - none exists: RoPE is computed in-kernel, and every position buffer is
       block-sized (`W.pos` at T_buf, the drafter's `d->pos` at kBlock). No change.
     - *per-position logits / scratch* - the logits buffer is rows-fixed (16); `W.kv_tmp` is min(ctx, 32768) and
         only on the fp8 / q4 layouts. The one genuinely ceiling-sized buffer is `W.lg`, the non-flash
         attention's logits scratch: `8 x H` floats a position = ~46 MiB at 262144 (the P125e review round
         already carried it as an INFO). Left ceiling-sized on purpose: attention must scratch any position the
         announced ceiling can read up to, and the pointer is baked into recorded CUDA graphs, so growing it with
         the commit means growing the graphs' world too - and 46 MiB neither explains 11.4 GiB nor moves expert
         placement. The new measurement line says its exact bytes per run.
   - **The measurement the review asked for** (a0f4ab25d): the load prints `saguaro ik2: load mem <step>: X GiB
     (free Y of Z)` to stderr after each step - `plan` (the baseline), `dense weights`, `K / V` (extra: the
     elastic ranges, their committed GiB and the ceiling's reserved address space), `work buffers`, `expert
     cache` - plus the per-try lines of fix 2. A 32768-vs-262144 rerun now names, in GiB, exactly which step
     followed the ceiling; a step that prints 0.00 is one the ceiling costs nothing. Lines are the log's (stderr),
     never the protocol's, and they stand in a load that dies partway - the `--cache-gb too small` die will no
     longer be the engine's last word.
   - The bar ("262144 loads with the same expert placement as 32768") cannot be declared met from a box with no
     card; the fix removes the only load-time cost the two rows were shown to differ by, and the printed lines
     will show the next card row either meeting the bar or naming what still does not.

2. **FIX-FIRST 2 (MEDIUM) - the failing load took ~5 min; make a failed fit fail fast** - **fixed**, two
   commits: the per-granule allocation loop above (a42977260) is what ran that long between the elastic NOTE
   (12:51:08.640) and the drafter's NOTE (12:56:23.905) - the load's other steps took ~1.7 s on the 32768 row of
   the same build; and the drafter try loop (610d11aa2) no longer spends a load: a try whose drafter bytes (the
   plan's own `draft_room` at the committed context rows) beside the experts' `keep` do not fit the measured free
   by more than a 64 MiB tolerance is recorded short and skipped - no file read, no fold, no destroy - which is
   what both of the 262144 row's tries would have done in well under a second. What does run is still decided by
   the post-load measurement (that is how 32768's 0.21 GiB was right-sized), and the `!g_fast_want` path, which
   never measures against `keep`, loads as before.

3. **NIT - the try loop logs nothing while it tries; one line per attempt (kv8 0/1, bytes short)** - **fixed**
   (610d11aa2). Each try now prints before and after: `drafter try kv8=0: loading ~X GiB beside the experts' Y
   GiB, Z GiB free`, then either the skip or `left it out, ... (Y GiB free, S GiB short)` - to stderr, per fix
   1's logging rule.

4. **Pending tree change, committed as found** (5b3a95a5f) - `kv_give_back`'s a4 line: always to the log
   (stderr), stdout keeps the NOTE only where the Monitor reads it (`serve_maya`; `--serve-ik2`'s @-reader gets
   its lines only). Already in the worktree at this session's start, verified self-consistent (all four call
   sites pass `serve_maya`, the default keeps the old shape elsewhere), and it is the same logging rule fix 3's
   lines are written under.

## Manager checks

- **No GPU was run and none exists here**; nothing was started. `ref/card-20261128/` logs, read-only.
- **Build**: `cmake -B scratch/build-ik2-elastic-3b` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA-only; the
  new dir the review asked for), `--target saguaro-ik2 ik2_plan_test`: exit 0, only the three pre-existing
  unused-declaration warnings (`g_apu`, `kFaRawQ4`, `Shards::num`).
- **The plan's module, run one at a time**: `ik2_plan_test` -> `ok` (the high-water and free-chunk-list tests,
  arithmetic untouched). No other test module is named by PLAN-p125u-ik2-elastic-3.md.
- **HIP**: the ROCm headers do not exist on this box, so the `ik2_vmm.hpp` HIP branch was syntax-checked against
  a minimal stub header (maps with the offset argument, the create span) and written signature-identical to the
  CUDA branch; the CUDA branch compiles under CUDA 13.1 headers directly. `ik2_main.cu` compiles clean for
  sm_75 by the exact ninja flags of the build dir.
- **Generated files**: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and
  `tools/saguaro/extract_qfn_engine.py` appear in no commit of this round.
- **Behaviour when the elastic start is NOT taken** (no VMM, every other layout): untouched - `load_mem` lines
  and try lines print, `Range` is never opened, and the try loop's skip uses the same figure the plan's
  `room_ok` already gates on.
