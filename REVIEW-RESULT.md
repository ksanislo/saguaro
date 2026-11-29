> **Manager, 13:05 PST: ALSO FIX-FIRST from mortar card batch 8 - SIGSEGV in kv_take's HIP copy on the 60K grow. See CARD-RESULT-batch8.md (committed). Fix it in this same round.**

# P125u merge review round 4 (local agent, no GPU) - diff 37c7523ca..HEAD against PLAN-p125u-ik2-elastic-3.md and the coder's report. Verdict: FIX-FIRST.

Note on the inputs: the brief's `REPORT-p125u-ik2-elastic-3.md` again does not exist in this tree; the report is
`FIX-REPORT.md`, whose fourth section (315-457) is this round (card batch 6, the eight numbered steps). The work
reviewed is `131914fde..HEAD` - `f94db338c` (step 1), `300474b59` (2), `c43fd3b6f` (3), `77af267c9` (4),
`ca41ec719` (5), `490dc3596` (6), step 7 (verified, no change), `35a46888d` (8) and the FIX-REPORT itself; it
touches `src/ik2/ik2_vmm.hpp`, `src/ik2/ik2_main.cu`, `src/ik2/ik2_plan.hpp`, `tests/ik2_plan_test.cpp` and
`FIX-REPORT.md` only, so the items the last three rounds verified stand. All eight steps are in place as
specified (checked below). One new MEDIUM in step 3's CUDA branch, two nits, four infos.

## FIX-FIRST 1 (MEDIUM, CUDA only) - step 3's `shrink` indexes the unit from `mapped`, and CUDA `mapped` can sit mid-unit

`Range::shrink` (ik2_vmm.hpp:271-300) starts its walk at `const size_t i = mapped / unit - 1` (:276) - right only
while `mapped` stands on a unit line. `commit` does not keep it there: it advances `mapped` one **granule** per map
(:230-239), and a failure leaves it where the granules stopped - mid-unit, either after a `cuMemMap` refusal whose
own rollback (:256-261) then failed, or - the realistic one - after `shrink` itself refused: its refusal path sets
`mapped = u0 + o + gran` (:283), i.e. mid-unit, and returns false. From then on the buffer is poisoned:

* the next `kv_give_back`'s repair cannot fix it - `commit(still)` (:204, ik2_main.cu:2080-2086) starts at
  `i = from / unit` (:217), the partial unit itself, and `cuMemMap` on already-mapped VA fails, so the range only
  earns its `remap_fail` line (ik2_main.cu:2084-2085, 2102-2105) while `least`/`used` floor one chunk below it
  (:2089-2092, sound so far);
* the next `kv_grow` on that buffer (commit refused, `roll_back` -> `shrink(old)`, ik2_main.cu:605-608) with
  `bytes == round_unit(old) == u0` computes `i = u0/unit - 1` and unmaps the **whole unit below the give-back
  line** - a chunk `g_kvc.used` still counts and the running conversation's rows still sit in. It then sets
  `mapped = u0` (:295) while the partial unit's granules above it stay mapped, so `mapped` is below the truth:
  every later `commit` early-returns true on `mapped >= bytes` (:208), counting chunks nothing backs. That is the
  manager's rule read backwards - an unmap of VA a kernel still reads/writes, the 1.2.4-pre trim's class - and it
   refutes the round-3 item that was verified as closed here ("`roll_back` shrinks only to `old` = used*chunk_b,
   never below the count", and "every `mapped` move is a granule", ik2_vmm.hpp:206-214/237-245 of that round);
* with `0 < mapped < unit` the same line underflows: `i = 0 - 1 = SIZE_MAX`, `u0 = -unit` (mod 2^64), the unmap is
  refused and `mapped` (:283) becomes enormous - the range then reports itself fully mapped for the rest of the
  session, and `close()` (:301-306) `addr_free`s a range still holding mappings.

HIP is immune and needs nothing: every HIP move is a whole unit (`map_units` :470-488 and its rollback :501-507,
`shrink` :420-434), so its `mapped` is always a unit line and its `mapped/unit - 1` is the unit it means. This is
new in `c43fd3b6f`: the shape step 3 replaced walked granules *relative to `mapped`* and its `commit` rollback set
`mapped = from` unconditionally, so a refusal left the figure honest at granule granularity.

Fix (host-side, the CUDA branch only, keeps the unit shape): make CUDA `mapped` unit-aligned like HIP's - map a
unit's granules with a local cursor and add `unit` to `mapped` only when its last granule lands; on any failure
inside a unit unmap this call's granules back down to the unit line and leave `mapped` at a unit line (never
mid-unit, even when one of those unmaps is refused - report the code instead, as `shrink` does). Belt on
`shrink`: walk from the unit-aligned floor of `mapped` (`top = mapped / unit * unit`, `mapped = top` before the
walk, the loop on `top > bytes` with `i = top / unit - 1`), so a stray mid-unit value can neither point at the unit
below the line nor underflow - its leftover granules stay mapped, which the `least`/`used` floor already accounts
for. With the fix above the belt is dead code; keep it as the invariant's witness. Test that arming needs a driver,
so the pin is a comment at :276 plus the invariant in `commit`'s doc; the CUDA header check must keep instantiating
`open`/`commit`/`shrink`/`close`.

## NIT 1 - nothing pins `unit % gran == 0`, which CUDA's per-granule walk inside a unit needs

`open` rounds the unit to the *recommended* granularity (`align`, ik2_vmm.hpp:172-187) while `commit` maps it in
steps of the *minimum* one (`for (o = 0; o < unit; o += gran)`, :230). Both are powers of two on every NVIDIA and
AMD driver, so `gran | align | unit` today - but the plan's own test contemplates a 3 MiB granule
(tests/ik2_plan_test.cpp:77), and there `unit = align_up(6 MiB, 4 MiB) = 8 MiB` is not a multiple of `gran`, so the
walk maps past the unit's handle end and every commit fails. Same figure carries the "a chunk IS an allocation"
identity the step-4 comment claims (ik2_main.cu:9117-9120) and which the load line (`unit %zu MiB`,
`%zu units committed each`, :9215-9219) and `KVVRAM chunk_mib=` (:10967) print as fact: `g_kv_chunk_b` is rounded
to `granule_rounding` (:9107-9109) and `open` rounds it again to the same figure, so `unit == g_kv_chunk_b` today
by arithmetic nobody checks. One line at each `open` (`if (unit % gran) unit = lcm(...)`, or refuse to the caller's
fallback) pins both.

## NIT 2 - header hygiene in the file every branch compiles

`std::max` is used at ik2_vmm.hpp:187 and :379 with no `<algorithm>` in the include list (:16-27) - it compiles on
the transitive include (and on `ik2_plan.hpp`'s, in this TU). `Range::round()` (:156) has no caller left after
step 3/4 (`grep '\.round('` finds none), and the HIP branch's `h` vector (:360, written at :382/:431/:486/:505) is
never read - the mapped state is `mapped` alone, so the "0 = unmapped marker" comment describes decoration. Drop
or use them; add the include.

## INFO 1 - `kv_take` pays the demotion before it knows whether any VRAM comes back

`take_plan` rounds its `freed` to whole units (ik2_plan.hpp:133-139, 147-180), so for a pool standing within one
unit of its floor the walk demotes up to 21 three-MiB experts, `shrink` returns `got == 0`
(ik2_main.cu:2235-2246), `freed == 0` fails the grow with "every pool is at its floor" (:2279-2285) - and the
one-way move has already happened: those experts are pinned-host and bus-speed until the model reloads
(:2264-2276). One-way work for zero VRAM is cheap but pointless; `plan.slots.empty() || plan.freed == 0` should
skip the pool's demotion for the pass (the pool is at its whole-unit floor as far as the driver is concerned).

## INFO 2 - the pool unit rounds each pool's COMMITTED bytes up to 64 MiB

`pool_vmm_open` (ik2_main.cu:1129-1136) opens with the 64 MiB unit and commits the whole `cap`, and `cap` is
`round_up(bytes, unit)` (ik2_vmm.hpp:188 CUDA, :380 HIP) - so a pool of 12 MiB of experts holds one 64 MiB
allocation, and `init_packed` groups by slot size (ik2_main.cu:1330-1351) so a pack with many distinct expert
sizes has many pools and pays up to a unit each. `EC.total_bytes()` (:1565-1569) and the fits figures still say
`n_slots * slot_bytes`, so the load's plan line under-reports by that much (the `load mem` delta and the new
per-pool line :1367-1372 do show it, and step 5 falls back per pool if the rounding is what did not fit).
`take_plan` counts the same rounded figure, so the give-way arithmetic stays consistent; a note or a smaller unit
for small pools (`unit = min(64 MiB, granule_rounding figure * ceil(...))`) closes it.

## INFO 3 - the CUDA refusal is now also the give-back's *repair* witness wording

With 1 armed, `remap_fail` (ik2_main.cu:2084-2085) prints "the give-back's repair could not take the VRAM back on
N buffers" (:2102-2105) for what is actually our own re-map being refused on VA the driver never gave back
(`cuMemMap` on a mapped range). Same root as 1; one extra clause naming the code the repair got would read true.

## INFO 4 - two prints the card row will want and does not extract

`KVVRAM` sits inside the per-device `for` (ik2_main.cu:10945, 10966-10975), so a start whose loop runs over more
than one device prints the identical map once per device. And `tools/card_tests/ik2_kv_start.sh` still judges the
row by the answer plus the two log greps (:189-191, :202-206): `experts_demoted`, `units_returned` and the
`free X -> Y` figures this round added (:2247-2250, ik2_vmm.hpp:33-36) are the batch-6 bar in the report's own
words but nothing parses them, so PASS/FAIL stays quiet about a give-way that returned nothing.

## The batch 6's eight steps - verified in place
1. `f94db338c`: every err carries the driver's code - HIP `err_str` (ik2_vmm.hpp:347) on
   AddressReserve/Create/Map/SetAccess (:453-454, :474-476, :482-483, :493-494), the CUresult on CUDA's reserve /
   map / SetAccess (:191-192, :233-234, :249-250); no zero-size grant (both SetAccess calls sit behind a
   this-call-mapped test, :246/:490). No behaviour change.
2. `300474b59`: HIP one allocation per unit - `unit` at :379, `cap` :380, the fresh-range alignment-0 retry at
   :395-409 (only while `from == 0`, so the base no kernel or graph holds never moves once anything is mapped),
   `map_units` :464-509 (create/map/release a unit, ONE `SetAccess` over the span, its own units back one by
   one), `shrink` :416-437 (target rounded UP, whole units top down, stops at the first refusal with `mapped` on
   a unit line and the code out), `close` :438-446. Matches the spec and QFN's shape.
3. `c43fd3b6f`: CUDA takes the unit shape (:187-188, :204-264, :271-300) - present as specified, and the source of
   FIX-FIRST 1: the shape is right, the mid-unit bookkeeping is not.
4. `77af267c9`: callers pass the unit - K/V `open(dev, cap, g_kv_chunk_b)` (ik2_main.cu:9119-9120), pools
   `open(..., 64 MiB)` + one `commit(cap)` and no step loop (:1130-1131), `take_plan` on `P.resv.unit` (:2174) with
   the same rounding figure as the shrink below (:2239), so `plan.freed` is what the tail unmap returns; the load
   line :9215-9219 and `pools_vmm=`/`units_returned=` on `KVVRAM` (:10967-10975). The 3-arg overloads are gone and
   nothing still calls them.
5. `ca41ec719`: both load loops name every pool's outcome with `verr` and mark only that pool (:1361-1372 packed,
   :1535-1546 init); `pools_vmm` stays true for the rest, and `kv_take`'s guard is "some pool has `resv.base`"
   (:2139-2145) with the per-pool skip (:2164) now reachable.
6. `490dc3596`: `terr` printed at both take sites (:627, :643); the post-refusal ask is
   `max(short_of(), need_b + floor_b)` unconditionally (:636-639) - the 39108 case now asks; the per-pool
   `pool %zu gave ... free %.2f -> %.2f GiB` line with `mem_info` around the unmap (:2247-2250) and the grow's
   `after the tier gave %.2f GiB` close (:678-686, via the new `gave_b`).
7. Verified, nothing to change: the all-streams sync at `kv_take`'s top (:2147-2151) and the per-pool `g_s` wait
   (:2231) still precede every `shrink` (:2239); the tables are rewritten after the moves, synchronously, before
   `kv_take` returns (:2264-2277); the floor is `max(P.n_load / 4, 1)` from the load-time count (:2175, `n_load`
   set on both init paths at :1355/:1531); `kv_grow`'s zeroing still starts at each range's own pre-commit
   `mapped` (:595-597, :672-674) and its `used` advance (:677) follows a commit that landed; the give-back's
   repair stays idempotent and its recount the floored min (:2080-2092) - all true on HIP's unit-aligned moves,
   which is exactly why FIX-FIRST 1 is CUDA-only.
8. `35a46888d`: the tests take the unit (tests/ik2_plan_test.cpp:181-206 - 30 MiB behind one unit, 66 MiB needs
   two, pool 0 exactly 72 units, one slot out frees nothing and pays at 22, 406 slots pay 1216 MiB not 1200, the
   floor walk frees 54 of 72 with the kept 1152 MiB whole) and the round-3 NIT is closed: `!parallel` is pinned
   again (:66-68, and it fails if the clause at ik2_plan.hpp:40-44 goes).

## Verified - manager's checks and the standing items
1. No unmap while a kernel can read: `kv_give_back` waits every `D.s`, every `D.cs` and `g_kv_cs`
   (ik2_main.cu:2048-2052) before its unmap walk (:2072-2079) and only maps afterwards; `kv_take` waits every
   stream up front (:2147-2151) and its own queued compaction copies on `g_s` (:2231) before that pool's
   `shrink` (:2239), with the final wait standing (:2277); the compaction's sources are the slots the shrink
   unmaps, so the mm3 `ctx_take` order (copies, wait, unmap) is what ships; the graphs launch on `g_s`
   (:4691, :5287, :5686, :6536), which is what those waits cover. No new unmap site in the range. FIX-FIRST 1 is
   not a missing wait - it is CUDA `shrink` unmap-ping the wrong unit, i.e. the same rule from the index side.
   Nothing here runs on a token's path: `kv_grow`'s sites are the request top (:10647, :10859, :11477), the kept
   conversation's rows (:7652, before the trial's loop), the CLI (:12007) and the window warm-up (:12124);
   `kv_give_back` runs at the four between-requests sites (:10904, :11573, :11764, :11986).
2. HIP equivalents for every VMM call: attribute + granularity (x2), AddressReserve/AddressFree, Create/Release,
   Map/Unmap, SetAccess, each in both branches (CUDA :38-307, HIP :309-510) plus the no-API fallback with the
   same signatures (:512-533, `units_returned` outside the `#if` at :33-36 so every build prints the field);
   `cuMem`/`hipMem` appear in ik2_main.cu only in comments; the configure gate (CMakeLists.txt:1015-1053)
   unchanged.
3. Locks / threads / stdout: none of this takes a lock (the only mutexes are the stdin queue :10986-11007 /
   :11281 - released before a request runs - the expert-pin loader :10032 and a registration queue :9423); no
   nested or repeated acquire anywhere in the range; every new witness is `stderr` (single `fprintf` per line)
   and the only `stdout` additions are the two `NOTE` lines under the caller's `serve_maya` gate with `fflush`
   (:2112-2118, :2299-2304), so one thread's line stays one line.
4. Feature OFF: `kv_grow` / `kv_give_back` / `kv_take` return on `!g_kv_vmm` (:583, :2039, :2134), the pool loops'
   new branches sit inside `if (pools_vmm)` (:1361, :1535), and `load mem`'s extra, the `unit` line and `KVVRAM`
   are gated on `g_kv_vmm && !g_kvvma.empty()` (:9206, :9215, :10966) - a non-elastic load prints and allocates
   exactly what it printed before this range, and `pool_vmm_open`'s signature change touches no other caller.
5. Generated file: `serve/qfn_engine.py` and everything under `engines/qfn/` appear in no commit of
   37c7523ca..HEAD (`git log --` over the range: empty) - no Python changed, so `extract_qfn_engine.py` had
   nothing to regenerate; `ik2_vmm.hpp` is hand-written source, not generated.
6. Tests really exercise it: the plan's module pins the arithmetic the new code works in (the 64 MiB unit, the
   straddling unit counting nothing, the floor's whole-unit tail, the victim order, the a4 high-water and free
   list) and the restored gate case; what no host test can reach is the driver shape itself, which the CUDA
   header build and both HIP stub branches cover.
7. Paths and secrets: nothing added names a path outside the repo (the only absolute-looking strings are the
   `ref/card-*` log names in reports and comments); no key, token or host string anywhere in the diff; the new
   build dirs and stubs are under `scratch/`.

## Ran (the plan's modules, one at a time; no GPU, no server)
- `g++ -std=c++17 -Wall -Wextra -O1 -o scratch/ik2_plan_test_rv4 tests/ik2_plan_test.cpp` -> `ik2_plan_test: ok`,
  exit 0 (all 101 checks, the step-8 unit figures and the `!parallel` case included).
- Fresh `scratch/build-ik2-elastic-3k` (CUDA 13.1.115, `sm_75`, Release, `-DMAYA_ENABLE_CUDA=ON`),
  `cmake --build ... --target saguaro-ik2 -j 8` -> exit 0, `saguaro-ik2` linked, only the three standing warnings
  (`ik2::k::kFaRawQ4`, `Shards::num`, `g_apu`); logs `scratch/build3k-configure.log`, `scratch/build3k.log`.
- `g++ -std=c++17 -Wall -Wextra -fsyntax-only -I scratch/tx/stub` on `scratch/review_hip_vmm.cpp`
  (`SAGUARO_IK2_HIP_VMM`, the unit shape's `open`/`commit`/`shrink`/`close` instantiated) and
  `scratch/review_hip_novmm.cpp` (the no-API branch) -> both clean, exit 0.

## For the next card row (after the CUDA fix)
Unchanged from the report's expectations: the pools report `expert pool N on VMM: ... (reclaimable)` (or name
`verr` for that pool alone), `pool N gave ... free X -> Y GiB` with Y > X, `the expert tier gave way: ... (asked
...)`, `grew to N chunks ... after the tier gave ... GiB`, and `experts_demoted > 0` / `units_returned > 0` at the
next `READY`; the 60K read at 262144 answers `alpha`. If anything still refuses, the line carries the hip code -
and after FIX-FIRST 1, on NVIDIA a refusal must never move `mapped` off a unit line, so a CUDA give-back that
partly fails should show `still > bytes` plus a `remap_fail`/refusal line and stay up.
