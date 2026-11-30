# FIX-REPORT - P125u card-test round 3 (FIX-FIRST) - the grow takes the room from the expert tier

The review (REVIEW-RESULT.md, card batch 3, mortar RX 9070 XT 16 GB / 96 GB RAM, logs `ref/card-mortar-c3/`):
`--max-context 262144` now loads with the same placement as 32768 - but the growth read past the committed
start step (GROW=60000) fails with HTTP 400 "the GPU ran out of memory growing the context cache". Every
expert is resident, so growing the K / V needs VRAM the card no longer has; the bar is that the 60K read
answers at 262144 - "a conversation that grows past the start step takes VRAM from the experts", not fails.

One FIX-FIRST, fixed here as the plan's step b4 (`ref/REPORT-p125b-ik2-vram.md`), plus the merge review's
still-open MEDIUM and its cheap nits and infos. No GPU was touched (none on this box), no server started; the
fixes rest on the card row, the plan's named host-side test (`ik2_plan_test`, run alone), a CUDA sm_75 rebuild
in the NEW dir `scratch/build-ik2-elastic-3e`, and HIP stub syntax checks of both VMM branches.
`serve/qfn_engine.py` is untouched - no Python changed, so `extract_qfn_engine.py` had nothing to regenerate.

## Diagnosis - where the grow is refused and why the tier did not give way

* **Where** (`ref/card-mortar-c3/engine-262144.log:56`): at the request top, the serve loop's
  `kv_grow(ids + max_new)` for the 71479-position request fails with `hipMemSetAccess failed` inside
  `Range::commit`, and the engine answers the 400 (line 57); the retry at 39108 positions fails the same way
  (line 59). The refusal is clean - the engine stays up, every earlier request passed.
* **Why it cannot get the pages**: this start put all 3072 experts in VRAM (11.4 GiB, lines 15/38), plus dense
  weights 1.1 GiB and the grown K / V; the commit for 71479 positions wants 12 more chunks of 8 MiB across the
  16 K / V buffers - ~1.15 GiB - and `hipMemSetAccess` is this driver's voice for "no physical pages": the free
  VRAM by then is under what even the first granule of that needs. The 32832/39108-position retries
  (~0.5-0.75 GiB) fail for the same reason; the card has room for neither tier's growth.
* **Why the tier did not give way**: b4 was never implemented - the engine's own text says so ("the experts
  keep their VRAM until the demotion step"). `ExpertCache::Pool::data` was one plain `dalloc` (cudaMalloc):
  individual pool slots are not unmappable, so a grow had nothing to take from. That is what this round
  builds.

## FIX-FIRST 1 -> fixed: the expert tier now gives way to a growing conversation

Commit `4ab4bb71a` (the plan arithmetic - `ik2plan::pool_mapped` / `take_plan` and their tests - is `2a46b59ef`).
The sibling engine's `ctx_take` (`src/mm3/mm3_model.cu`, proven on this card class by the P125m row) is the
shape; b4's spec (victim order, keep floor, host copies) is the rule. Between requests only, host-side:

* **The pools stand on ranges now** (b3-lite for the tier): on an elastic VMM start
  (`EC.pools_vmm`, set at the load only for `g_kv_vmm && !offload && !dual() && !g_tp`), each pool's VRAM is an
  `ik2::vmm::Range` - the same flat bytes as before (`data = resv.ptr()`, so kernels', tables' and `where()`'s
  addressing never moves) but committed in 64 MiB steps (the whole-allocation map this ROCm lands, the
  `d443fd23f` lesson) and returnable chunk by chunk. A refused open or commit falls back to the plain
  allocation and simply disables the take - the grow then behaves exactly as on this card row.
* **`kv_take(M, bytes, err)`**: waits for every stream (nothing may read a slot while pages move), then per
  pool `ik2plan::take_plan` picks the coldest slots (freq, then used, then slot; a slot with a lazy copy in
  flight never gives way; each pool keeps a quarter of its slots so every layer keeps a resident share). The
  victims' bytes go to a freshly pinned `cudaHostAlloc(portable|mapped)` run in the slot layout they hold -
  no reassembly; the survivors above the keep line compact down one device-to-device copy each with their
  metadata (owner / used / sseq / freq / loc), the queue and free-list state resets around the new geometry,
  and the pool's tail chunks `shrink()` back to the driver. Freed short of the need walks the next pool;
  every pool at its floor or a host that will not pin becomes the grow's error text.
* **The tables, which is what makes it answer instead of crash**: every layer's expert-pointer table is
  rewritten in place - survivors at their new slots, demoted experts at their pinned RAM copies. The routing
  kernels take the expert addresses from `Ly.tab_blob` *in device memory* on every launch, so a CUDA graph
  re-reads the new addresses without any re-record; the host mirror `tab_h` moves with it (the short-prompt
  group tables read it). A demoted expert's bytes are read over the bus - the mechanism this card already
  runs on in production shape: the offload path's fetch kernel (`src/ik2/ik2_off.cu`) reads host-registered
  expert memory the same way, and the offload row's tokens were bit-identical. Same bytes, same bits; the
  trade b4 always named: a prompt whose picks hit demoted experts pays the PCIe read until the tier is
  reloaded with the model.
* **`kv_grow` asks first, retries once**: before committing it reads the card's measured free
  (`mem_info`, so the APU-emulation cap is honoured); when free cannot cover the chunks plus a 64 MiB floor it
  takes the shortfall from the tier first; a commit the driver refuses anyway takes the shortfall as the card
  reports it then and retries once. Only when there is nothing left to take does the old rollback run and the
  request fail - the failure text now says the tier was asked and is at its keep floor (the same ERR line the
  server passes on; the a4 give-back NOTEs are unchanged apart from the free-VRAM field below).
* **Witness lines**: `kv_take` prints `saguaro ik2 kv: the expert tier gave way: N experts moved to host RAM,
  X GiB of VRAM returned to the card (free now Y GiB, ...)` to the log and `NOTE kv: the expert tier gave way:
  ...` to the server's Monitor, and `g_kv_taken_experts` counts for the stats.

On the card row's terms: at 262144 the 60K read asks for ~1.2 GiB beside a tier of 11.4 GiB, the pre-check
takes it (the card's `take_plan` figure for that pool is 400 slots of 3 MiB for 1.2 GiB - a thirteenth of the
tier, every layer keeping 96 slots), the commit lands, the read runs - tokens routing to a demoted expert
read those experts through the bus, and the verdict check (first word `alpha`) is untouched by that.

## The merge review's open items - all cheap, all fixed

* **MEDIUM - `Range::shrink` discarded the unmap's answer** (`076260270`, both branches, parity kept): it now
  returns bool and the driver's code (CUDA: stops the walk at the first refused granule and keeps `mapped`
  honest; HIP: one span unmap, `mapped` stays on refusal). `kv_give_back` reads it - a buffer the driver would
  not unmap keeps its chunks counted (the free-list counter is re-derived from what any buffer still maps),
  the refusal prints its code, and both the log line and the NOTE now close with `free %.2f GiB` measured
  after the unmaps: the counts moving is no longer the give-back's proof, the card's own free figure is. The
  failure-rollback unmaps in `commit()` stay fire-and-forget (that path is already dying and says so).
* **INFO - recommended-vs-minimum granularity split** (`076260270`): `ik2::vmm::granule_rounding()` answers
  the recommended granularity where the driver reports one (both branches; stub 0 = no elastic start); the
  HIP `open()` cap rounds to the same alignment its reservation is aligned to, and the chunk bytes
  (`g_kv_rpc`, ik2_main.cu) round to `granule_rounding` - commit and give-back boundaries now sit where the
  backing pages agree, the split `d443fd23f` fought.
* **INFO - no witness for the give-back on the card row** (`cb0647fc3`): the engine's side is the free field
  above; the script greps the engine log per context for `kv: gave back` / `expert tier gave way` (last three
  lines) and the summary carries "the expert tier gave way to the grow on $BIG (b4): yes/no". The
  `GROWABLE` grep's substring is untouched.
* **NITs** (`cb0647fc3`): the unpark OOM's ERR+DONE gets the `serve_maya` gate its request-top sibling has
  (`@END error out_of_memory` on the other protocol); the CLI die text is restored to "prompt + gen past
  --ctx"; the drafter tries' `S.info("output.weight")`, `draft_room` estimate and per-try `mem_info` run only
  on the elastic start that reads them; the card script's stop and cleanup kills are `|| true` (under
  `set -eu` a copy that died early must not take the script down before the summary), and `ask()` catches
  `URLError` so a server that died mid-read prints `HTTP down - ...` instead of a traceback.

## Verification

* `tests/ik2_plan_test.cpp` - the plan's named module - run alone:
  `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_p125u3 tests/ik2_plan_test.cpp && ./scratch/ik2_plan_test_p125u3`
  -> `ik2_plan_test: ok` (the b4 cases: the card pool's exact geometry - 1536 x 3 MiB at a 2 MiB granule needs
  1200 MiB -> 400 slots / exactly 1200 MiB freed, 1201 MiB -> 401 - the floor walk to 1152 slots with
  `enough` false, the freq/used/slot ordering, lazy-copy and free-slot skips).
* CUDA sm_75: fresh `scratch/build-ik2-elastic-3e` (configure log `scratch/build3e-configure.log`),
  `cmake --build ... --target saguaro-ik2` -> clean, twice (after the engine step and after the nits).
* HIP syntax checks against the stub (`scratch/tx/stub`, the review pattern): the VMM branch
  (`SAGUARO_IK2_HIP_VMM`) and the no-VMM-API stub branch both compile clean with the new `shrink(bytes,
  int*)`, `granule_rounding`, and the default-argument rollback calls.
* `bash -n tools/card_tests/ik2_kv_start.sh` and a compile of `ask()`'s embedded Python: clean.

## For the next card row

Run `ik2_kv_start.sh` as before. On 262144 the 60K read should answer 200 / `alpha`, with the engine log
carrying `the expert tier gave way: ... GiB of VRAM returned` (one line per grow that needed it) before the
committed chunk counts rise, and the give-back lines now ending in their `free X GiB` witness. If a read ever
fails after the tier is at its floor, the NOTE says so in those words. The demotion is one-way until the
model reloads (b4 as scoped) - a long session of growth reads keeps the demoted share; decode tokens of later
requests pay the bus only when they route to demoted experts.

---

# FIX-REPORT - P125u merge review 11-29 (FIX-FIRST) - kv_take's race, the floor slide, the parity nits

The review (`REVIEW-RESULT.md`, local, no GPU, diff `d210adc7..10d7cdebd`): FIX-FIRST - one CRITICAL and one
MEDIUM in `kv_take`, three nits. Every finding below to its own commit; nothing else touched. No GPU (none on
this box), no server; `serve/qfn_engine.py` and `engines/qfn/` appear nowhere in the diff - no Python changed,
so `extract_qfn_engine.py` had nothing to regenerate.

## CRITICAL 1 -> fixed (`4a4f4ad80`): the unmap waits for the copies kv_take itself queued

`kv_take` queued the survivors' compaction D2D copies on `g_s` (their sources: the slots at or above the keep
line) and unmapped exactly that tail in the same iteration - the opening all-streams sync covered only work
that predated `kv_take`, and the `g_s` wait sat after every pool. A queued copy running after
`cuMemUnmap` / `hipMemUnmap` reads unmapped VA: engine fault or corrupted survivor experts - the manager's
no-unmap-while-reading rule, the 1.2.4-pre trim crash's class. Fix: `CU(cudaStreamSynchronize(g_s))` per pool,
between the compaction and that pool's `shrink` - mm3's `ctx_take` shape (it waits `d.s` at
`mm3_model.cu:630` before its shrink loop; ik2 had copied everything but that line). The final `g_s` wait
stays as belt and braces. It fires on the card row's own bar (victims are coldest-first, so survivors
routinely sit above `n1` and get moved) - the next card row is the witness that it never faults.

## MEDIUM 2 -> fixed (`990b112e2`): the floor is the load-time quarter; progress means bytes back

Two slides, one walk: (a) `keep_floor` was `P.n_slots / 4` re-read per pass while `n_slots` steps down to
`n1` - every pass honest inside its own shrinking floor, the call as a whole not: a need past ~3/4 of a pool
demoted geometrically toward zero, one-way, no reload path, past the documented quarter. (b) On a refused
unmap `freed += before - mapped` added 0 but `progress = true` held - the loop re-entered, demoted another
3/4 of what was left while zero VRAM returned, until the final error claimed "every pool is at its floor",
which was not what happened. Fix: `Pool::n_load` (the slot count at the load, set on both init paths) is the
floor's base; `progress = got > 0` where `got = before - P.resv.mapped`; a refusal stops the walk (break +
the `while` refuses to re-enter once one happened); and `freed == 0` now says which stopped it - the driver
refused the give-back, or the floor did. The request-top NOTE in `kv_grow` dropped its fixed "at its keep
floor" clause for the same reason: the err string carries the real reason now. The card script's greps
("kv: gave back" / "expert tier gave way") are untouched.

## NIT 1 -> fixed (`c40a3a970`): g_kv_taken_experts gets its print

`4ab4bb71a` added the counter "for the stats" and never printed it. The KVVRAM map line carries an
`experts_demoted=%d` field (the b4 counter beside the a4 chunk map, where the plan wanted its stats line),
and the "the expert tier gave way" log line closes with the running since-the-load total - the pre-READY
drafting trials can already have demoted experts by READY, and every later take reports its own.

## NIT 2 -> fixed (`8e2e299ed`): the take's NOTE rides a caller flag, as give_back's

The take printed its NOTE to stdout unconditionally - serve and CLI/measure alike - while `kv_give_back`
gates its NOTE on the caller's flag. `kv_take` takes `note` (default false), `kv_grow` forwards its own
`note` to both takes, and `decode_greedy` passes a `kv_note` through to the trial's commit; the serve-side
grows (kept-conversation rows, the drafting trial, the request-top commit) pass `serve_maya`, the CLI /
measure grows keep the default. The stderr log line stays the always-on witness; the @-reader and the OFF
path see exactly what they saw before.

## NIT 3 -> fixed (`22c8cf7e8`): the CUDA branch takes the HIP branch's half-pairings

`granule_rounding`'s CUDA branch lacked the HIP branch's `rec >= g && power-of-two` sanity check (and now
starts from `granule()`, so it carries the VMM-support gate too), and `Range::open` still called
`reserve(cap, 0, ...)` unaligned while the chunk bytes round coarser - 076260270's recommended-alignment
pairing stopped at HIP. Both now match the HIP branch: recommended when usable, cap rounded to the same
alignment, reservation asked to keep it. On NVIDIA drivers recommended is a multiple of minimum (usually
equal), so a working driver sees the shape it saw before - parity taken, as the review's note asked.

## INFO 1 -> the one line of awareness taken (`5766ea3da`)

`init_packed`'s one-slot packs can never give way (`take_plan`'s floor is never below one) - said now where
it happens, at `plan.slots.empty()` in the walk. Graceful as the review judged it.

## INFO 2, INFO 3 -> not changed, as reviewed

* The give-back's max-across-buffers refusal count: conservative by design (one refused buffer keeps the
  shared count up although siblings returned; self-heals on the next commit remap). Left as stated.
* The kv_grow rollback unmaps stay fire-and-forget - accepted by the last round ("that path is already
  dying"), and the next commit's `mapped >= bytes` short-circuit absorbs a refused rollback. Left.

## Verification (plan's named test, one module at a time; no GPU)

* `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_fix4 tests/ik2_plan_test.cpp && ./scratch/ik2_plan_test_fix4`
  -> `ik2_plan_test: ok`, exit 0 (the a4 high-water / free-list and b4 arithmetic cases; unchanged here -
  `take_plan`'s floor is a parameter, its walk untouched).
* Fresh `scratch/build-ik2-elastic-3g` (CUDA 13.1.115, `sm_75`, Release),
  `cmake --build ... --target saguaro-ik2` -> clean, exit 0, only the three pre-existing warnings
  (`kFaRawQ4`, `Shards::num`, `g_apu`); recompiled once more after the last comment-only commit, clean.
* Both HIP branches of `ik2_vmm.hpp` syntax-checked against the stub (`scratch/tx/stub`, MAYA_USE_HIP with
  and without `SAGUARO_IK2_HIP_VMM`), with `open` / `commit` / `shrink(bytes, &code)` / the default-arg
  rollback call / `granule_rounding` / `close` instantiated -> both clean.
* No GPU, no server, no generated file touched; the card probe script untouched.

## For the next card row

The 60K read should answer as before, and the take's NOTE now arrives only through the maya protocol's
Monitor. The CRITICAL 1 sync is one the card row can prove negatively: no faults, no corrupted answers on
262144 while survivors above the keep line move (the row's shape - coldest victims - guarantees they do).
If a driver ever refuses a pool's tail, the row now sees the refusal printed, the walk stopped at the first
one, and the grow's error naming the refusal instead of the floor.

# FIX-REPORT - P125u merge review 11-29 round 2 (FIX-FIRST) - the give-back keeps every counted chunk mapped

The review (`REVIEW-RESULT.md`, committed `5c4c1b646`, diff `d210adc7..a53228f1f`): FIX-FIRST - one new MEDIUM
(and its sub-case) in the give-back's bookkeeping, three INFOs, all cheap. Every finding below to its own
commit; only `src/ik2/ik2_main.cu` changed. No GPU (none on this box), no server; nothing under `engines/qfn/`
or `serve/` appears in any diff - no Python changed, so `extract_qfn_engine.py` had nothing to regenerate.

## MEDIUM 1 -> fixed (`b3ca7f58c`): a counted chunk holds pages in EVERY buffer, or it is not counted

The last round's give-back derived the refusal count from `max(mapped)` - right for the buffers whose unmap was
refused, wrong for the ones whose unmap LANDED: they stood at `keep * chunk_b` while the count said `used >
keep`, chunks counted committed with nothing mapped under them. `kv_grow`'s count-only early return
(`ik2_main.cu:584-585`) never re-ran the commit for them, and the next request whose rows reached those
positions wrote them absolutely into unmapped VA of the landed ranges: kernel fault, engine down - the
manager's rule (the VA about to be written must hold pages) from the other side, the 1.2.4-pre class. The last
round's "self-heals on the next commit remap" holds only for a buffer left ABOVE the count; below it the early
return skips the commit entirely (the review's own reading, confirmed).

Fix, host-side between requests, the review's first option: after the shrink loop, when any range still maps
above the give-back target (`still > bytes`), every range `commit`s back up to `still` in the same pass -
`Range::commit` is idempotent from its own `mapped`, so the refused ranges no-op and the lockstep the shared
count assumes is restored before the count is set. The count is then the *floored min* over what every range
fully backs, not the `ceil` of the max, for two reasons: if the repair's own `commit` is refused too (another
process took the VRAM), the chunks no lockstep covers go free rather than stay counted - safety first; and a
CUDA refusal mid-granule-walk leaves `still` granule-aligned but not chunk-aligned, where the old
`ceil(still / chunk_b)` could count one chunk above what even the refused buffer maps. A repair failure gets
its own stderr witness (`remap_fail` line, `2064-2067`) beside the refusal line; the give-back's two lines and
the card probe's greps (`gave back`, `expert tier gave way`) are untouched. On a driver that refuses nothing
`still == bytes` and the whole repair block, as the old `still > bytes` block, does not run - byte-identical.

`kv_grow`'s early return stays: with the give-back's invariant restored it is exactly the sound fast path it
always meant to be. (The review's second option - dropping it so every grow reconciles - would run
`short_of()` on grows that need zero bytes and could ask the expert tier to give way for nothing.)

## MEDIUM 1 sub-case -> fixed (`644a75a24`): the zeroing starts at each range's own pre-commit mapping

`kv_grow`'s memset of the fresh span started at `old` (the count's byte line), so on a grow past a count left
high by a partially refused give-back - or by the repair itself failing - a lagging range remapped
[its `mapped`, old) with fresh pages that stood outside the memset: a `SAGUARO_IK2_DEPTH` read there sees
garbage, not the zeros the unwritten-row semantics promise. Each range's `k.mapped` / `v.mapped` is snapshotted
before any commit of the call (`was`, `593-595`) and its memset starts at `min(that, old)` (`664-665`) - the
fresh-remap span included, byte-identical zeroing for every range in lockstep, which is every range after a
give-back the driver fully accepted or fully repaired. One `cudaMemsetAsync` pair a chunk on `g_s`, as before;
nothing on the token path.

## INFO 1 -> taken (`7b5f189dd`): cs is waited for, so the comment is true

`kv_give_back` and `kv_take` said they wait for every GPU's streams but waited `D.s` and `g_kv_cs` only, never
the per-device copy stream `D.cs` (`DevCtx::cs` - the load's offload / preload copies; mm3's `ctx_take`
device-syncs instead). Both loops now sync `D.cs` per device too (`2010-2013`, `2102-2105`). Unreachable on
this start - `cs` carries load-time copies only and `EC.pools_vmm` / `elastic_start` exclude the offload and
streaming starts that queue them - but the sync is cheap, between requests, and the OFF path never reaches
these loops. (The first attempt comma-chained the two `CU()` calls; nvcc refused - the macro expands to a
`do/while` statement - the committed shape is a two-statement loop body, caught by the incremental build.)

## INFO 2, INFO 3 -> taken (`98175082e`): the grow-failure sentence says what the tier did

`kv_take` returns true after freeing less than asked (its walk ends at the floor), and the request-top NOTE
still said the tier "was asked ... and had none left to give" - after it HAD given some room; and the NOTE said
"was asked" even where `short_of()` saw enough free and the tier was never asked at all (the driver simply
refused the commit). `kv_grow` now tracks `asked` / `gave` at both take sites and, on failure, appends the
true clause to the err the callers print: "the expert tier gave way once and the room it freed still did not
fit" / "the expert tier was asked and had no room left to give" / no tier clause at all when the tier was
never asked (err is then the driver's own why). The request-top NOTE dropped its hardcoded clause and prints
that err; the serve ERR line, `full_rows`' note, the drafting-measure NOTE and the CLI `die` carry the same
sentence. Wording only: same asks, same one retry, same failure; `kv_take`'s stderr figures unchanged.

## Not changed, on purpose

* `ik2_vmm.hpp`: untouched - the fix is host-side bookkeeping; `commit` / `shrink` already keep `mapped`
  honest and idempotent, which is what the repair leans on.
* `kv_grow`'s count-only early return: kept (see MEDIUM 1 - both of the review's options repair the
  invariant; the review's first was taken, the second would ask the tier for zero-byte rooms).
* The commit-rollback unmaps stay fire-and-forget, as accepted ("that path is already dying").
* The card probe script and the tests: untouched (the review's test note stands - the `kv_give_back` /
  `kv_grow` pairing cannot be pinned without a driver that refuses, and none on this box).

## Verification (the plan's named modules, one at a time; no GPU)

* `g++ -std=c++17 -Wall -O1 -o scratch/ik2_plan_test_fix5 tests/ik2_plan_test.cpp &&
  ./scratch/ik2_plan_test_fix5` -> `ik2_plan_test: ok`, exit 0 (the a4 / b4 arithmetic - unchanged here;
  nothing in the plan layer moved).
* Fresh `scratch/build-ik2-elastic-3i` (CUDA 13.1.115, `sm_75`, Release; the first configure dropped CUDA -
  reconfigured with `-DMAYA_ENABLE_CUDA=ON`, as the 3h dir had it),
  `cmake --build ... --target saguaro-ik2 -j 8` at HEAD with all four fixes -> exit 0, only the three
  pre-existing warnings (`kFaRawQ4`, `Shards::num`, `g_apu`); logs `scratch/build3i-configure.log`,
  `scratch/build3i.log`.
* Each numbered fix additionally incremental-built `scratch/build-ik2-elastic-3h` (`saguaro-ik2`, exit 0)
  before its commit - which is where the INFO 1 comma-chain error was caught.
* No GPU, no server; the generated file and `engines/qfn/` untouched - nothing to regenerate.

## For the next card row

On NVIDIA (no refusals today) every give-back ends where it did before: `still == bytes`, no repair, same
counts. On a ROCm that partially refuses a chunk unmap, the row should now see - and stay up through - the
refusal line, then either the repair working silently or its `remap_fail` witness, and the next grow either
answering with pages under every counted chunk or failing the request cleanly; never a fault writing counted
positions. The free-VRAM figures on the give-back's two lines remain the physical witness.

# FIX-REPORT - P125u card batch 6 (mortar, HIP) FAIL (FIX-FIRST) - the give-way runs, and memory leaves whole

The review (`REVIEW-RESULT.md`, the manager's escalated diagnosis of `ref/card-mortar-c6/`): the 262K growth
read still fails - `hipMemSetAccess failed - the expert tier was asked and had no room left to give`, 3072
experts resident, `experts_demoted=0`. Root causes A (the give-way never ran: `pool_vmm_open` failed at the
load, its `verr` dropped, ONE failed pool cleared `pools_vmm` for all, `kv_take`'s `terr` dropped), B (ik2's
HIP Range committed a multi-chunk `hipMemCreate` + one map + one `SetAccess` per step into one reservation,
and this ROCm lands only the offset-0 step - QFN's one-allocation-per-unit shape grows fine on the same
card), C (one straddling `hipMemUnmap` is refused whole - code 1 on 16 of 16 give-back buffers: on ROCm one
mapping IS one allocation), plus the platform-independent trio (dropped `terr`/`verr`; a refused commit asked
the tier only when `short_of() > 0`, so the 39108 case never asked although 11 GiB sat in the tier; one
failed pool disabled the whole tier) and the CUDA note (a partial-span give-back frees no VRAM yet counted
as freed). The fix spec's eight numbered steps, in order, one commit each; `131914fde` records the review
itself. Verification (the plan's named module alone, no GPU) is at the bottom.

## Step 1 -> `f94db338c`: the driver codes ride every err

Every err the Ranges produce now carries the code the card row was missing: the HIP branch appends `hip` +
the number + `hipGetErrorString` (`err_str`, `ik2_vmm.hpp:347`) on the `hipMemAddressReserve`,
`hipMemCreate`, `hipMemMap` and `hipMemSetAccess` failures - the review's B: "the hip error codes are dropped
(366-367)" is why the c6 row said only "hipMemSetAccess failed"; the CUDA branch appends `(cu N)` - the
CUresult - on its reserve / map / SetAccess failures (`create` already carried it). No behavior change;
`shrink` already handed the code up to the give-back / take lines.

## Step 2 -> `300474b59`: the HIP Range is one allocation per unit (QFN's shape)

`ik2_vmm.hpp:356-516`. `size_t unit` set at `open` (`:368`) - the caller's figure rounded up to
`granule_rounding(dev)`, and `cap = round_up(bytes, unit)`; `std::vector<hipMemGenericAllocationHandle_t> h`
(one per unit, `0 = unmapped`, `:360`); the reservation asks `granule_rounding(d)` alignment and the FIRST
commit retries it at 0 - the engine's own `vmm.cpp` shape - where a fresh range's `hipMemSetAccess` says no
(`commit` `:390-414`, `reserve_span` `:449`): the base pointer no kernel or table has seen can still move
while nothing is mapped, and once anything is mapped it never does. `commit` maps units `mapped/unit ..
ceil(bytes/unit)` - `hipMemCreate(unit) -> hipMemMap(base + i*unit, ...) -> hipMemRelease(handle)` a unit,
then ONE `hipMemSetAccess` over the freshly mapped span; a failure unmaps only this call's units, one by
one (`map_units` `:464`). `shrink` (`:416`) rounds its target UP to a unit and unmaps whole units top down -
"on ROCm one mapping = one allocation: memory returns only in whole allocations" - stopping at the first
refusal with `mapped` honest at a unit line and the code out. `close` (`:438`) unmaps every unit, then
`hipMemAddressFree`. Refusals print the spec's lines (`:425`, `:495`). A shared
`ik2::vmm::units_returned()` counter (`:33`) counts landed unit unmaps; the no-VMM fallback carries the
same signatures.

## Step 3 -> `c43fd3b6f`: the CUDA Range takes the same unit shape

`ik2_vmm.hpp:147-306`. One `cuMemCreate` PER UNIT with the unit's granules mapped inside it at increasing
offsets (`open` `:159`, `commit` `:204`), so `shrink` (`:271`) stops only at unit boundaries (target rounded
UP; a straddling unit stays whole) and its granule-by-granule walk returns a unit's physical memory in full
once its last mapping is gone - the review's CUDA note: a partial-span give-back of a commit-sized
allocation "frees no VRAM yet freed/got count it" - each landed unit counted into `units_returned`. The
refusal lines print `CUDA%d unmap refused at unit %zu (cu %d)` / `commit refused at unit %zu:
cuMemSetAccess` (`:285`, `:251`).

## Step 4 -> `77af267c9`: the callers pass the unit

K / V: `r.k / r.v open(dev, cap, g_kv_chunk_b, ...)` (`ik2_main.cu:9119-9120`) - a chunk IS an allocation
now. Pools: `pool_vmm_open` (`:1129`) opens with the 64 MiB unit and makes ONE `commit(cap)`, no per-step
loop (the step shape was what this ROCm refused past offset 0). `kv_take`'s `take_plan` rounds on
`P.resv.unit`, not `P.resv.gran` (`:2174`) - `plan.freed` counts whole units only, and `shrink` rounds its
target to the same unit, so the plan's figure is exactly what the tail unmap returns; `P.resv.base == 0`
pools are skipped as before (now reachable per pool). The load prints `saguaro ik2 kv: %zu buffers, unit
%zu MiB, %zu units committed each` (`:9218`) and the KVVRAM map line gained `pools_vmm=%d
units_returned=%zu` (`:10968`). The 3-arg `open` overloads went with their last callers.

## Step 5 -> `ca41ec719`: one failed pool falls back ALONE

Root cause A's tier-wide switch-off is gone. Both load loops (`:1365-1372` packed, `:1538-1545` init) name
every pool's outcome with the driver's `verr` - `expert pool %zu on VMM: %zu MiB in %zu units of %zu MiB
(reclaimable)` / `expert pool %zu not reclaimable (%s): plain allocation` - mark ONLY that pool (its
`resv.base` stays 0, its data comes from `dalloc` as before) and never clear `pools_vmm` for the others;
`kv_take`'s guard (`:2139-2142`) is "no pool has `resv.base`". The `pools_vmm` declaration's comment and the
per-pool skip's comment say what changed. `close()` after a failed commit in `pool_vmm_open` really unmaps
since step 2's shape.

## Step 6 -> `490dc3596`: the tier's no is printed, and a refused commit asks anyway

`kv_grow`: prints `saguaro ik2 kv: the expert tier did not give way: <terr>` the moment either `kv_take`
call comes back false (`:627`, `:643` - terr used to die in a local string, root cause A's second half),
and the post-refusal ask is `max(short_of(), need_b + floor_b)` UNCONDITIONALLY (`:637`) - the 39108 case:
`short_of()` saw enough free, the driver refused anyway and the tier with its 11 GiB was never asked. On
success after a take that gave: `grew to %d chunks (%d positions) after the tier gave %.2f GiB; free %.2f
GiB` (`:683`, via `kv_take`'s new `gave_b` out-param, `:567`). `kv_take`: per pool after its shrink -
`pool %zu gave %d experts, unmapped %zu of %zu units (%.2f GiB), free %.2f -> %.2f GiB` (`:2247`, `mem_info`
before/after the unmap - free rising is the proof) - and the `expert tier gave way` line prints `asked %.2f
GiB` (`:2292`).

## Step 7 -> verified, nothing to change

Re-read against the rule, all standing: the all-streams sync at the `kv_take` top (`ik2_main.cu:2147-2151`)
and the per-pool `g_s` sync (`:2231`) sit before every pool's `shrink`; the tables are rewritten after the
moves and before anything launches (`:2272-2277`, then `kv_take` returns synchronously); the floor is
`max(P.n_load / 4, 1)` from the load-time count (`:2175`); `kv_give_back`'s body is untouched and now works
per unit through the Ranges (its repair `commit(still)` stays idempotent - the CUDA refusal case leaves
`mapped` mid-unit, `least / g_kv_chunk_b` floors below it, and `roll_back` rounds only UP, so no counted
chunk ever stands unmapped); `kv_grow`'s memset still starts at each range's own pre-commit `mapped`
(`was[i]`).

## Step 8 -> `35a46888d`: the tests take the unit, and the gate case comes back

`tests/ik2_plan_test.cpp:179-205` - `pool_mapped` at the 64 MiB unit (30 MiB of slots behind ONE mapped unit
`:183`, 66 MiB needing two - the straddling unit lands whole `:184`), the 60K-read `take_plan` walk: one
slot out frees NOTHING - the straddling unit stays mapped, it pays at 22 slots (`:197`); 406 slots pay the
1.2 GiB read in 19 whole units, 1216 MiB not 1200 (`:200`); the floor walk frees exactly the whole-unit tail,
54 of 72 units with the kept 1152 MiB whole. And the round-3 NIT: `expect(!elastic_start(..., true, false),
"not --parallel")` is back at `:65-68` (`de8a5d9bb`'s silent deletion). `ik2_plan.hpp`: the `pool_mapped` /
`take_plan` comments now say the rounding figure is the pool range's unit.

## Not changed, on purpose

* `kv_give_back` / the repair's shape: untouched (step 7 - they inherit the unit behavior through the
  Ranges).
* Round 3's INFO 1 (the repaired span recounting unzeroed): stays as reviewed - unreachable today (DEPTH is
  CLI-only, the give-back serve-only) and not part of this spec; a grow that could read those rows zeroes
  from each range's own `mapped` anyway.
* `engines/qfn/` and `serve/qfn_engine.py`: untouched - nothing to regenerate (`vmm.cpp` was the reference
  shape, not a target).
* The alignment-0 retry is gated to the FRESH range (nothing mapped yet): the base pointer kernels and the
  CUDA graphs hold never moves, which is the whole a2 design. A grow refused on a stale alignment is
  reported with its code rather than silently re-based.

## Verification (the plan's named modules, one at a time; no GPU, no server)

* `g++ -std=c++17 -Wall -Wextra -O1 -o scratch/ik2_plan_test_batch6 tests/ik2_plan_test.cpp` and ran it
  alone -> `ik2_plan_test: ok`, exit 0 (the unit arithmetic and the restored `--parallel` case included).
* Fresh `scratch/build-ik2-elastic-3j` (CUDA 13.1.115, `sm_75`, Release - configured with
  `-DMAYA_ENABLE_CUDA=ON` and the toolkit's nvcc explicitly, as the 3i dir had it),
  `cmake --build ... --target saguaro-ik2 -j 8` at HEAD -> exit 0, only the three standing warnings
  (`kFaRawQ4`, `Shards::num`, `g_apu`); logs `scratch/build3j-configure.log`, `scratch/build3j.log`. Steps
  4-6 (the ones that touch `ik2_main.cu`) additionally incremental-built `scratch/build-ik2-elastic-3i`
  before their commit (`build3i-step{4,5,6}.log`, exit 0 each); steps 1-3 rode the header-only checks above,
  step 8 the test compile.
* HIP syntax checks (no ROCm here): both branches of `ik2_vmm.hpp` stub-compile clean with `-Wall -Wextra`
  (`scratch/review_hip_vmm.cpp` with `SAGUARO_IK2_HIP_VMM` - the unit shape's methods instantiated - and
  `scratch/review_hip_novmm.cpp` without); the CUDA header TU clean against the real toolkit. The stub gained
  `hipError_t` / `hipGetErrorString` (scratch files only).

## For the next card row

The 60K read at 262144 must now ANSWER: the pools report `expert pool N on VMM: ... (reclaimable)` at the
load (or name the driver's `verr` if a pool alone falls back), the give-way prints `pool N gave ... free
X -> Y GiB` with Y > X and `the expert tier gave way: ... (asked ... GiB ...)`, the grow closes with `grew to
N chunks ... after the tier gave ... GiB`, and `experts_demoted > 0` / `units_returned > 0` on the KVVRAM
line at the next READY. If a driver still refuses anything, the refusal lines carry the hip code and string
so the next diagnosis starts from a number, not a sentence.


# FIX-REPORT - P125u merge review 11-29 round 4 (FIX-FIRST) + card batch 8 (the manager's addendum) - CUDA's mapped holds its unit line, and the give-way's bytes move on the GPU

Reviewed: `REVIEW-RESULT.md` (round 4, verdict FIX-FIRST: one MEDIUM CUDA-only, two nits, four infos) and the
manager's line at its top, 13:05 - `CARD-RESULT-batch8.md` is ALSO FIX-FIRST, the same round: SIGSEGV in
kv_take's HIP copy on the 60K grow. Four commits, one per finding that needed code: `b64c96b10` (round-4
FIX-FIRST 1), `e9225cc7e` (batch 8), `b918f74b8` (round-4 NIT 1), `700f9c053` (round-4 NIT 2). Everything the
review verified - the eight steps of batch 6, the manager's seven standing checks - was left alone.

## Round-4 FIX-FIRST 1 -> fixed (`b64c96b10`): CUDA `mapped` never leaves a unit line

Where (ik2_vmm.hpp, CUDA branch): `shrink` indexed its walk at `mapped / unit - 1` while `commit` advanced
`mapped` one GRANULE per map, and a refused unmap inside `shrink` left it at `u0 + o + gran` - mid-unit. From
there the next give-back's shrink unmaps the whole unit BELOW its own target (a counted chunk a live
conversation reads - the 1.2.4-pre trim's class, from the index side), `mapped` then sits below the truth and
every later `commit` early-returns true on `mapped >= bytes`; with `0 < mapped < unit` the index underflows to
SIZE_MAX and `close()` frees VA that still holds mappings.

Changed (CUDA branch only, HIP untouched - it moves whole units and was immune):
- `commit`: a unit's granules are mapped under a LOCAL cursor (`next`); `mapped` steps by `unit` only when the
  unit's last granule lands. Any failure inside a unit unmaps this call's granules back down to the unit line
  and `mapped` goes back to it even when the driver refuses one of those unmaps - the code is printed instead,
  as `shrink` does it. Leftover granules then leave the range mapped BELOW its own figure, which the caller's
  `least`/`used` floor already accounts for.
- `shrink`: the walk starts at `mapped`'s unit-aligned floor (`top = mapped / unit * unit`, `mapped = top`
  first), so a stray mid-unit figure can neither point at the unit under the line nor underflow. With the
  commit fix this floor is dead code - kept as the invariant's witness, per the review. A refused granule unmap
  now lands `mapped` on the unit line (the code still prints) instead of mid-unit.
- The invariant rides `commit`'s doc comment and the pin comment at `shrink`'s walk. The arming test needs a
  driver, so the CUDA header check (`scratch/tx/vmm_tx.cpp`, `-fsyntax-only`) keeps instantiating
  open/commit/shrink/close; both HIP stub branches stay clean.

Why no test: exactly the review's ruling - arming this needs a refusal from a real driver. What the next card
row proves instead: on NVIDIA a refusal never moves `mapped` off a unit line, so a partly failed CUDA
give-back shows `still > bytes` plus its refusal line and stays up.

## Card batch 8 -> fixed (`e9225cc7e`): the give-way's copies move on the GPU, not through the runtime

Where (ik2_main.cu, kv_take): the 60K growth read died signal 11 with `libc memmove` under nine
`libamdhip64` frames - the HIP runtime ran a demotion copy on the CPU, and the host-side access to its
RANGE-SIDE operand - the pool's device-only VA from hipMemAddressReserve/hipMemMap, which no cudaMalloc table
knows - faulted. The card's reading (the copy's host side is the bad pointer) is the same fact from the stack.
kv_take was the first code in this build to cudaMemcpy FROM a range's VA: every pattern this ROCm had proven
either WRITES one (the load's 3072 HtoD copies into the pools land - c6 and c8 loaded and the 20K read
answered) or READS one with a KERNEL (the resident path, 100% hit); the mm3 sibling whose give-way shipped
never copies out of a range at all - it drops experts and re-reads them from the mmap.

Changed: `ik2::k::copy_span` (ik2_kernels.cuh / .cu) - a GPU copy, grid-stride uint4 with a byte tail and a
byte-loop belt for an unaligned end. kv_take step 1 (victims -> pinned host RAM: the crashing DtoH) and step 3
(the survivors' compaction: a DtoD with the range's VA on BOTH ends - the same misroute one step later) launch
it on `g_s` instead. The stream's wait that already stands before each pool's shrink is what makes the card's
second check true - the RAM copy exists before the VRAM is unmapped. The step-6 tables' HtoD stays a runtime
copy: host end a fresh vector, device end a plain cudaMalloc - the shape the load proves every start.

Not the unit layout: `hr` was sized and indexed correctly against the round-4 unit figures (rb =
slots x slot_bytes, one unit line per slot, the RAM copy before the unmap) - the check the card asked for
holds unchanged; what was wrong was WHO moves the bytes. The kernel uses this file's own idioms (uint4, <<< >>>
launches, its kBlk), so the HIP TU needs nothing special.

## Round-4 NIT 1 -> fixed (`b918f74b8`): `unit % gran == 0` is pinned at each `open`

Nothing pinned the figure the CUDA commit's per-granule walk inside a unit and the "a chunk IS an allocation"
identity both lean on: open rounds the unit to the RECOMMENDED granularity, commit maps in MINIMUM-granularity
steps - the plan's own 3 MiB granule case (tests/ik2_plan_test.cpp) would map past the unit's end and refuse
every commit. Both branches now say `if (unit % gran) unit = std::lcm(unit, gran)` (an lcm of a multiple of
align stays a multiple of align, so the unit lines, the reservation's alignment and the granule steps all
hold); a pin, not a change of figure on any driver today. Needs <numeric>.

## Round-4 NIT 2 -> fixed (`700f9c053`): header hygiene

`<algorithm>` added (std::max at both opens was on a transitive include); the dead `Range::round()` dropped
with a comment where it stood (`.round(` in the tree is only mm3's own Range); the HIP branch's per-unit `h`
vector dropped - written at open/map/unmap, never read, the mapped state is `mapped` alone. No behaviour
change; CUDA header and both HIP stub branches clean, full CUDA build clean.

## Round-4 INFOs 1-4 -> not changed

All four are notes on cost or wording, not defects, and the review priced them the same way ("cheap but
pointless", "a note or a smaller unit ... closes it", "would read true", "the card row will want"):
- INFO 1 (kv_take pays a one-way demotion for `got == 0` near a pool's unit floor): a `plan.freed == 0` skip
  is a policy change one driver observation away - what the unit-floor pools actually do on the card is exactly
  what the next mortar row shows, and this round already changes what happens inside those pools (the copies).
  Better one card row from evidence than two guesses now.
- INFO 2 (the 64 MiB pool unit rounds each pool's committed bytes up): the give-way arithmetic is consistent
  today (take_plan and the shrink round on the SAME figure - step 4, and the step-8 tests pin it); shrinking
  the unit for small pools is the sizing decision the fit page and `tools/ik2_fit.py` mirror - it wants its own
  card figure, not a side-door here.
- INFO 3 (the repair's wording hides a cuMemMap refusal): the same root as FIX-FIRST 1 - a repair refused on
  VA the driver never gave back should now be impossible (a refused unmap leaves `mapped` on the unit line, so
  the repair re-maps only units it really lost); if it still happens it is honest wording already. Left for a
  row that sees one.
- INFO 4 (KVVRAM per device; the card script parses none of the new figures): card-tooling work - the script's
  greps are the NEXT row's pass/fail bar (the batch-8 card itself reads them by eye), and the KVVRAM loop's
  shape predates this diff's findings. Noted for the next card row, as the review filed it.

## Verification (this round's changes, one module at a time; no GPU)

- `tests/ik2_plan_test.cpp` alone (`g++ -std=c++17 -Wall -Wextra -O1`) -> `ik2_plan_test: ok`, exit 0 - before
  and after every commit that could touch it; the batch-8 fix changes no plan arithmetic, and it stays ok.
- CUDA header `g++ -std=c++17 -Wall -Wextra -fsyntax-only -I. -I/usr/local/cuda/include scratch/tx/vmm_tx.cpp`
  and both HIP stub branches (`-I scratch/tx/stub`, the unit shape's open/commit/shrink/close instantiated) ->
  all clean after each ik2_vmm.hpp commit.
- FRESH `scratch/build-ik2-elastic-3l` (CUDA 13.1, sm_75, Release, `-DMAYA_ENABLE_CUDA=ON` - this host's nvcc
  is not on PATH: `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`), `cmake --build ... --target
  saguaro-ik2 -j 8` -> exit 0, `saguaro-ik2` linked, only the three standing warnings (`kFaRawQ4`,
  `Shards::num`, `g_apu`). Build3l.log, build3l-b8fix.log, build3l-configure.log in scratch/.
- serve/qfn_engine.py and engines/qfn/: still untouched by every commit of this round - no Python changed,
  nothing for extract_qfn_engine.py to regenerate.

## For the next card row (mortar rerun of the batch-8 test)

`test/p125-card8`, CONTEXTS="32768 262144" READ=20000 GROW=60000: the 60K read must ANSWER `alpha`,
`experts_demoted > 0` and free VRAM rise at the next READY, and the log should now carry
`pool N gave ... free X -> Y GiB` (Y > X), `the expert tier gave way: ... (asked ...)` and the grow's
`... after the tier gave ... GiB` - the demotion's slot bytes move on the GPU now, so nothing should reach
the runtime's copy path over a range VA at all. If anything still refuses, the line carries the driver's code;
and after FIX-FIRST 1, a CUDA give-back that partly fails must show `still > bytes` plus its refusal line and
stay up - never a wrong unit unmapped.


# FIX-REPORT - P125u merge review 11-29 round 5 (FIX-FIRST) - the park stops reading the ranges through the runtime

Reviewed: `REVIEW-RESULT.md` (round 5, verdict FIX-FIRST: one HIGH AMD-only finding, two INFOs, no new nits;
the four round-4 fixes verified as ordered). Two commits: `213888146` (FIX-FIRST 1, the only code defect) and
`af5829e6a` (the review's next-row item (a) taken in the card script, cheap as promised). Nothing else the
review verified or filed as an INFO was touched.

## Round-5 FIX-FIRST 1 -> fixed (`213888146`): the park's rows leave the elastic K / V through pinned RAM

Where (ik2_main.cu, full_rows' save direction): `cudaMemcpyAsync(cv.fk[l].data(), dk, b, DtoH)` with
`dk = Ly.kc` - the full visits' base is `r.k.ptr()`, a reserved range's VA (the load's `g_kv_vmm && !sliding`
branch) - the operand shape batch 8 died on, one function after the function that fixed batch 8. Not a missing
wait: the ENGINE. The keep feature is default-on (`conv_ok` gates only on `--parallel` / streaming / q4,
`keep_n` 4), so the first request that serves a DIFFERENT conversation parks the active one (park_active at the
request start, the later-turn rewind and the folder park at engine end) and the runtime memmoves over a
device-only VA between requests. Benign on CUDA; the shipping card SIGSEGVs in its core multi-conversation flow.

Changed, the review's first shape - park through a pinned staging run, the vector never a kernel's target:
- `save && g_kv_vmm` allocates ONE pinned run of 2*b (`cudaHostAllocPortable | cudaHostAllocMapped`, the
  kv_take :2185 shape) per full_rows call; every other layout - and the unpark direction, a write INTO a
  range, which has landed since the load - keeps the runtime copies line for line as they were.
- Per full visit (the same `!Ly.sliding` predicate the load used to put that visit's K / V on a range; the
  sliding ones hold plain dalloc'd VRAM even on an elastic start): `k::copy_span` lands K and V on the staging
  run on `g_s` (the kernel-writes-mapped-host-RAM shape both stacks prove daily), one `cudaStreamSynchronize`
  closes each reuse, and two plain `std::memcpy`s move them into the (pageable) vectors.
- Ordering, the manager's rule, for free: the per-visit waits plus the kept all-`D.s` wait before returning mean
  no park read stands when the request's `reset()` or the request-end `kv_give_back` unmaps; the staging is
  freed after the loop, before the final wait.
- A staging allocation failure `die`s with the pinned-RAM sentence (the load's KV-streaming die is the
  precedent): the only alternative - falling back to the runtime copy - re-arms the very fault this commit
  removes, on exactly the stack that faults, and the die prints its remedy (`SAGUARO_IK2_KEEP=0`).
  (The sentence's original ground - "the park has already committed 2*b*nlayers of pageable RAM by then (the
  resizes)" - had its order backwards, round-6 INFO 1: the die site runs BEFORE the loop and the resizes, so
  the vectors hold nothing at the die; the conclusion stands on the re-arm argument above. Wording fixed when
  the report was next touched, no code change.)
- Re-checked the review's bar ("nothing should reach the runtime's copy path over a range VA at all") across the
  file: `snap_copy`'s runtime copies touch only RINGED visits (their K / V is dalloc'd even on elastic) and the
  HtoD loads write; `full_rows` was the last copy OUT of a range. Pinned-not-pageable (option 2) means making
  `Conv::fk/fv` pinned runs - `bytes()`, `conv_write`, `trim_parked` all follow - for no behavior the staging
  shape does not give; not taken.

## Round-5 INFO 1 -> not changed (the card carries it now): the runtime MEMSET over a range wants its first evidence

kv_grow's zeroing (`cudaMemsetAsync` over the freshly committed span) and the DEPTH memset are unproven on this
ROCm exactly as filed - and a fill dispatches differently from a copy and probably lands as a device-side
kernel. Replacing a memset no card has faulted on with a fill kernel now would spend the one change budget the
round has on a guess, and the review priced it the same way ("the burden is on the card, not on the
assumption"). The next row is its first evidence either way; what changed is that the row will READ the evidence
right: ik2_kv_start.sh's grow-failure note (`af5829e6a`) now says a growth read that dies AFTER the log's
`pool N gave` line is that memset, not the copy class. `CU()` at :673 prints the refusing line itself.

## Round-5 INFO 2 -> not changed: recorded as owned, per its own filing

The refused-rollback-disarms-the-range note is the direct consequence of the shape the round-4 review
prescribed, driver-refusal-only, everything in the safe direction and every event printed; "the tidy follow-up
is to remember the dirty unit line... today nothing arms it." Nothing observed has armed it, and a repair for
an unobserved refusal is exactly what round-4's INFO 1 reasoning declined. If a card row ever prints
`commit rollback unmap refused`, the repair is that row's follow-up with its code in hand - ik2_vmm.hpp is
untouched this round, so the round-4 verification of that file stands untouched too.

## The review's other items

- The four verified fixes (`b64c96b10`, `b918f74b8`, `700f9c053`, `e9225cc7e`) and round-4 INFOs 1-4: no change -
  round 5 confirmed them correct / accepted-as-declined, and nothing here re-raises them.
- Next-card-row (a) - the row cannot see the park fix unless its asks switch conversations - TAKEN
  (`af5829e6a`): after the growth read the script asks one prompt that continues nothing ("Reply with the single
  word: ok" - no shared token with the reference conversation, so `reach` hits 0 and park_active fires), prints
  its answer and greps the engine log for the park's `set aside` witness. The verdict: grown-and-answered, then
  the switch must answer 200 (unfixed: the server dies in full_rows, `ask` prints its HTTP-down line, the row
  FAILs naming this class) AND the log must hold `set aside` (a silent non-park FAILs too - the path was not
  exercised). The header tells the row why the switch exists.
- Next-card-row (b), the memset watch: taken, inside the same commit (above). The CUDA give-back watch (a
  partly failed CUDA unmap shows `still > bytes` plus its refusal line, never a wrong unit unmapped) is an
  operator check on a row's log, not a script assertion - left as the review worded it.

## Verification (this round's changes, one module at a time; no GPU, no server)

- `tests/ik2_plan_test.cpp` alone (`g++ -std=c++17 -Wall -Wextra -O1 -o scratch/ik2_plan_test_r6b`) ->
  `ik2_plan_test: ok`, exit 0 - run before the code commit and again on the final tree; the plan's arithmetic
  is untouched by either commit.
- FRESH `scratch/build-ik2-elastic-3n` (CUDA 13.1, sm_75, Release, `-DMAYA_ENABLE_CUDA=ON`,
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` - nvcc is not on PATH here), `cmake --build ... --target
  saguaro-ik2 -j 8` -> exit 0, linked, only the three standing warnings (`kFaRawQ4`, `Shards::num`, `g_apu`);
  no warning touches full_rows or copy_span. `scratch/build3n-configure.log`, `scratch/build3n.log`.
- `ik2_vmm.hpp` untouched this round: the round-5 CUDA-header and both HIP-branch `-fsyntax-only` results stand
  verbatim. The new code uses only what this file already does on both stacks: `copy_span` (common CUDA/HIP
  code per batch 8), `cudaHostAlloc` / `cudaFreeHost` / `cudaStreamSynchronize` (kv_take, the load),
  `std::memcpy` (<cstring> already in), no new VMM call, no lock, no new stdout.
- Card script: `bash -n` clean; the final verdict python extracted and run standalone over every branch -
  switch 200 + witness PASSes, `HTTP down` FAILs, missing witness FAILs, unset switch answer FAILs (exit 1 each).
- Generated file and the standing checks: `git log --oneline 37c7523ca..HEAD -- engines serve/qfn_engine.py
  tools/saguaro` is empty - no Python changed, nothing for extract_qfn_engine.py to regenerate; tests/ byte-
  identical since the review commit; no path, key or host string in either diff.
- No GPU here: the driver-side proof is the next mortar row - the 60K read answers `alpha`, the switched
  conversation parks with its `set aside` line and answers, and the grow's zeroing is seen to land (or its line
  prints its refusal).


# FIX-REPORT - P125u 11-29 round 6 fixes - the card batch-12 illegal access, and the round-6 review's two INFOs

Reviewed: `REVIEW-RESULT.md` line 1 (the manager's card batch 12: GPU illegal access in kv_take on the grow,
`CARD-RESULT-batch12.md`) and the two INFOs under the review's MERGE verdict. Three commits: `483e59c63`
(the card's FIX-FIRST, the only code defect, plus the manager's asked-for `SAGUARO_DEBUG_VA` witness),
`1d6d522ec` (a plan-test pin for the input class that faulted) and `f6659932e` (INFO 1, report wording).
INFO 2 not changed - reason below.

## Card batch 12's FIX-FIRST -> fixed (`483e59c63`): the demotion frees the victim slot before the compaction

The card: batch 8's host-side SIGSEGV is gone, and the 60K grow read now dies as a DEVICE fault -
`cudaStreamSynchronize(g_s)` (the pre-shrink wait) reports an illegal access, kernel log an amdgpu page fault
WRITE (`RW: 0x1`) with `MAPPING_ERROR` at an address outside any mapped unit, `experts_demoted` still 0. The
ops kv_take queues before that wait are only the two copy_span classes, and their slot arithmetic was checked
against the pool's extent (a pool's cap is committed whole at the open, `pool_vmm_open`, so every slot below
`n0` sits inside `mapped`): the only way to name an address past the mapped units was a GARBAGE destination
index. It came from step 2: `ExpertCache::unlink()` touches only the LRU queues, and the old line cleared
`EC.loc` but not `P.owner[s]` - only step 3's source line cleared owner, and only for slots it moved. A victim
AT or ABOVE the keep line `n1 = n0 - k` therefore still read as a survivor in `above`; `take_plan` picks the
COLDEST slots, not the topmost, and the pool was fully occupied at the load, so every slot at or above `n1`
landed in `above` while `below` held only the victims below the line plus empties - with ANY victim below `n1`,
`above.size() > below.size()`, `below[i]` read past its end, `d` was heap garbage, and
`P.data + (size_t) d * P.slot_bytes` walked a queued copy_span out past the reservation - the faulting write,
surfacing exactly at the first wait after the queue. The same root carried a second fault class that would
have followed the unmap: step 3 set `EC.loc` back for a victim idx, and step 6 would point a demoted expert at
a device slot the shrink had just taken.

The fix is lend()'s free-out (`:1638`) applied at step 2: unlink, drop the index, `owner = -1`, zero
`used / sseq / freq`. After it: only true survivors move, `below.size() - above.size()` is the pool's free-slot
count (so `below[i]` can no longer run over), a demoted `loc` stays -1 so the step-6 table falls to
`host_at[idx]`, and freed victim slots below the line rejoin `rebuild_free` - they used to orphan (loc -1,
owner stale), silently shrinking the tier's usable slots even where no fault happened. Ordering is untouched:
the same pre-shrink `cudaStreamSynchronize(g_s)` and the manager's rule as verified in round 6; the faulting
op class simply cannot name an out-of-range address any more.

The manager's ask, same commit: under `SAGUARO_DEBUG_VA` (stderr, one line per queued copy, env-gated so the
normal paths print nothing new) kv_take prints each op's dst / src spans and the pool range's base / cap /
mapped - a faulting row reads WHERE next time, not only that the GPU faulted.

## The plan-test pin (`1d6d522ec`): the victim set can straddle the keep line

`tests/ik2_plan_test.cpp` gains one case in the existing take_plan block: coldest expert in the TOP slot, next
coldest in slot 0 -> the victim set straddles `n0 - k`, which is exactly the state that made the old step 2
count a top victim as a survivor. The plan's arithmetic is unchanged (the freed figure stays the tail
unmap's); the test pins the INPUT the driver fix must handle. The fault itself needs a driver and lives in
kv_take, so the driver-side proof is the mortar rerun (same class as batch 8 and the park fix).

## Round-6 INFO 1 -> changed (`f6659932e`): the die-rationale sentence, in place as prescribed

The round-5 section's staging-allocation `die` sentence claimed the park "has already committed 2*b*nlayers of
pageable RAM by then (the resizes)" - the die site (ik2_main.cu:10673-10677) runs BEFORE the loop and its
resizes (:10684), so at the die the vectors hold nothing. Rewritten to the conclusion's real ground (the
fallback re-arms the exact fault on the exact stack that faults; the die prints its remedy,
`SAGUARO_IK2_KEEP=0`), with a parenthetical that the wording was fixed per this INFO. Documentation only,
exactly as the review priced it ("Fix it whenever the report is next touched; no code change" - this is that
touch).

## Round-6 INFO 2 -> not changed: recorded as owned, per its own filing

On CUDA a pinned-allocation refusal now ends the server where the old runtime copy worked; on the shipping
ROCm the die is the only safe answer. `MAYA_USE_HIP` splitting the park into two paths buys CUDA's old
behaviour against a refusal nobody has ever observed - the same not-observed-refusal reasoning round 4 INFO 1
and round 5 INFO 2 declined repairs on - and the review filed it owned, printed, remedy named, "the named
repair belongs to a row that prints the line". Nothing in this round changes that: if a row ever prints the
pinned-RAM die line, INFO 2 arrives with its repair in hand. The passing note that kv_take clears the sticky
error at its host-alloc bail because it continues, while the park dies, needs nothing: the die ends the
process.

## Verified-and-not-reopened

The MERGE verdict and its point-by-point verification of the park fix (`213888146`), the card row
(`af5829e6a`), the four round-4 fixes and the round-4/5 INFOs: untouched, nothing here re-raises them.
`ik2_vmm.hpp` untouched since `700f9c053` and `ik2_kernels.cu/.cuh` untouched this round: the standing
header / branch / `copy_span` verifications stand verbatim.

## Verification (this round's changes, one module at a time; no GPU, no server)

- `tests/ik2_plan_test.cpp` alone (`g++ -std=c++17 -Wall -Wextra -O1`) -> `ik2_plan_test: ok`, exit 0; run
  before the code commit (`scratch/ik2_plan_test_r7`) and after the test pin (`scratch/ik2_plan_test_r7b`).
- FRESH `scratch/build-ik2-elastic-3p` (CUDA 13.1, sm_75, Release, `-DMAYA_ENABLE_CUDA=ON`,
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`), `cmake --build ... --target saguaro-ik2 -j 8` ->
  exit 0, only the three standing warnings (`Shards::num`, `g_apu`, `kFaRawQ4`), none near kv_take.
  `scratch/build3p-configure.log`, `scratch/build3p.log`.
- `git log --oneline 94fe359b6..HEAD -- engines serve/qfn_engine.py tools/saguaro` is empty - no Python,
  nothing for extract_qfn_engine.py to regenerate; the round's diff names only `src/ik2/ik2_main.cu`,
  `tests/ik2_plan_test.cpp` and `FIX-REPORT.md`.
- The added lines name no path, key or host string; no new lock; no new stdout (the debug witness is
  `fprintf(stderr,:) like its neighbours, env-gated).
- No GPU here: the driver-side proof is the next mortar row - the 60K read answers `alpha`,
  `experts_demoted > 0`, free VRAM rises with the `pool N gave ... free X -> Y` line, and the conversation
  switch parks with its `set aside` witness; with `SAGUARO_DEBUG_VA=1` the row's log also carries every
  queued copy's spans against the mapped extent.

# FIX-REPORT - P125u round 8 fixes - the card batch-14 "no slot free": a demoted pick reads its RAM copy, and the round-7 INFO 3's one line

The review (REVIEW-RESULT.md, round 7): MERGE holds, but the manager's FIX-FIRST rides on the mortar's card
batch 14 (`CARD-RESULT-batch14.md`): the give-way works now - 299 experts moved, 1.00 GiB returned, no fault -
and then 46 s into the 60K growth read the engine prints `saguaro ik2: expert cache: no slot free` and exits 1
(HTTP 503). The card's asks: find the die; the cache must still evict after the take; check the shrunk pools'
bookkeeping (free list / owner / used / n_slots / n_active, no double count); and a working set larger than the
remaining slots must stream over the bus - "as the give-way line says" - instead of needing a VRAM slot.

## FIX-FIRST (card batch 14) -> fixed (`5ef9b1673`): the pick of a demoted expert takes no slot

* **The die**: `alloc_slot` (`ik2_main.cu:1336`) - reached from `get()`'s miss path for an expert with
  `loc[idx] < 0`. After a give-way that state is exactly a DEMOTED expert: `kv_take` step 2 leaves its `loc`
  at -1 (by design, batch 12), and the first read token routed to one of the 299 asks the cache for a slot.
  It cannot get one: step 4 resets the queues - and the compaction leaves the free list holding no more free
  slots than the pool had before the take (the survivors move into the victims' place; the freed VRAM is the
  tail ABOVE the keep line, which is unmapped, not a slot) - so `alloc_slot` saw neither a free slot nor an
  evictable one and died. The read ran 46 s because the demoted experts were the COLDEST of the tier: the
  growth read's first 37.9 K tokens routed only to residents (pure hits need no slot), and the die came with
  the first pick of a cold one near the chunk's end.
* **Why "the cache must still evict" is not the fix, and the check the card asked for**: the card's own last
  clause names the right behaviour, and the middle checks come back clean: after the rebuild `n_slots ==
  n_active == n1` with the metadata resized to n1 (`:2287-2288`), `rebuild_free` gives every slot below the
  line with `owner < 0 && qid == 0` to the free list exactly once (`:1652-1656`), and a demoted expert's old
  slot counts once as free (its `owner` went -1 in step 2, batch 12's fix) while survivors count zero times
  there and zero times in the queues. Survivors are deliberately invisible to eviction: their slot addresses
  stand in every layer's `tab_blob` - the CUDA graphs read those pointers per token and NOTHING after a
  kv_take rewrites them - so evicting a survivor into a reload would leave its table entry (and every graph
  using it) on the wrong expert, silently. b4's one-way rule ("on this start nothing refills") was the right
  invariant; the bug was that the miss path did not honour it. That invariant now says its own witness
  (step 4's comment, `:2274-2283`).
* **The fix - the give-way line's own promise**: `host_at[idx]` is the pinned RAM run the demoted bytes rest
  in, and kv_take step 6 already pointed the device tables at it - the tokens the graph runs stream over the
  bus already. The eager paths must do the same instead of demanding a slot. `ExpertCache::ram_at(l, e)`
  (`:1195`) names that copy; `get()` hands it to a demoted miss BEFORE `alloc_slot` (`:1604-1618`, no slot,
  no copy - the bytes were written once by kv_take before its stream wait, and nothing may queue a write
  over a bus-read), `last_handle` goes -1 so no caller mistakes the pick for a slot. The three eager callers
  that batch misses are met where they branch, so no copy_in is ever queued onto these bytes and no lazy
  bookkeeping sees a slot handle: the prefill `exec` serves the pick straight from RAM (`:3081-3083`),
  `prefetch_layer` does not prefetch demoted experts back (`:2936`), and the g_mv verify loop classifies the
  pick as ready-at-once (`late = 0`, `:7240-7243`). `alloc_slot`'s die stays exactly where the review left
  it - the honest end of a resident-start miss with neither room nor victim.
* **OFF path**: one already-null array load per miss (`host_at` stands assigned-null for every non-elastic
  start, so `ram_at` returns null and every path runs byte-identical); kv_grow, kv_take, the queues, the
  frees and every gate are untouched by this fix.
* **The row's witness**: the batch's FAIL note in `ik2_kv_start.sh` now names this class beside the memset
  watch - a `tier gave way` line followed by a last log line of `expert cache: no slot free` says
  `alloc_slot`'s die, the batch-14 class. `bash -n` clean.

## NIT 1 -> done in the worktree: the brief repointed at the report that exists

`REVIEW-BRIEF.md` (the manager's untracked input file - it is not in git and was never committed, nor is the
plan it names) now spells the chain out where it said "PLAN-*.md, REPORT-*.md here": the plan is
`PLAN-p125u-ik2-elastic-3.md`, the coder's report is the committed `FIX-REPORT.md` (this section is the
round), whose sections chain back through `REPORT-p125e-ik2-elastic-1.md` and
`REPORT-p125o-ik2-elastic-2.md`, and a fresh reader is told there is no `REPORT-p125u-ik2-elastic-3.md`.
No code change; nothing committable (the file is deliberately untracked - committing the manager's brief into
the branch is not the "rename or repoint" the review priced).

## INFO 1 -> not changed, as filed

kv_take demoting before a refusal is known (victims already copied out and freed while `freed == 0` returns
false) is one-way by design and said twice: the refusal's stderr line (`:2306-2310`) and `err`
(`:2347-2349`), with the batch-6 progress rule (`:2322-2323`) keeping the walk from demoting further. The
tables stay consistent either way - step 6 runs on `n_taken`, not on `freed`. No change asked, none made.

## INFO 2 -> not changed, as owned

A CUDA mid-unit `shrink` refusal stranding that unit's granules below `mapped`'s floor is the prescribed
rollback shape's cost, printed as it happens (`:318-319` of `ik2_vmm.hpp`'s account), always in the safe
direction (the count never exceeds what is mapped, so no kernel is pointed at an unmapped VA), and its
disarming was already owned in round 5. The row's witness (units_returned moves while free does not) is the
review's, unchanged. A repair for an unobserved refusal is the class rounds 4/5 declined.

## INFO 3 -> taken (`9e2c89d53`): the success return clears err

`commit_all` writes the driver's sentence into the caller's `err` on every attempt, so a grow that refused,
asked the tier and committed true carried the refused attempt's text out beside a `true`. Every caller reads
`err` only on false, so no behaviour changed; the review's one-line close (`err.clear()` before the success
return, `ik2_main.cu:691`) is in, with the why.

## Verification (the plan's named module, one at a time; no GPU, no server)

- `tests/ik2_plan_test.cpp` built fresh (`g++ -std=c++17 -Wall`, `scratch/ik2_plan_test_r8`) and run: **ok**,
  no warnings; run again after both commits. The plan arithmetic and the straddle pin are untouched - the
  fix is all in `ik2_main.cu`'s eager paths, and the round changes no `ik2_plan.hpp` figure.
- Fresh build dir `scratch/build-ik2-elastic-3r` (CUDA 13.1, `CMAKE_CUDA_COMPILER` pinned, sm_75, Release):
  configure exit 0, `--target saguaro-ik2` exit 0 with exactly the three standing warnings (`kFaRawQ4`,
  `Shards::num`, `g_apu`), none near the change; `scratch/build3r-configure.log`, `scratch/build3r.log`.
  The INFO 3 line rebuilt incrementally in the same dir: exit 0, same warnings (`scratch/build3r-info3.log`).
- `bash -n tools/card_tests/ik2_kv_start.sh` clean; its gates unchanged (answer 200 + `alpha`, switch 200,
  `set aside`), one FAIL-note clause added.
- `git log --oneline 37c7523ca..HEAD -- engines serve/qfn_engine.py tools/saguaro` is empty - no Python,
  nothing for extract_qfn_engine.py to regenerate; the round's diff names only `src/ik2/ik2_main.cu`,
  `tools/card_tests/ik2_kv_start.sh` and `FIX-REPORT.md`. The added lines name no path, key or host string;
  no new lock, no new stdout (the class watch rides the FAIL note's own stderr).
- No GPU here: the driver-side proof is the mortar rerun - the same row passes when the 60K growth read
  answers `alpha` after the give-way (the demoted picks' bus reads are its expected cost until the tier is
  reloaded); the `no slot free` line must not appear after a `tier gave way` line.
