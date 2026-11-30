**MERGE-WITH-NITS** - round 8 (11-29, local agent, no GPU). The round-7 MERGE holds; the manager's card batch-14
FIX-FIRST is answered correctly and the round-7 INFO 3's line is in. Six items, all cheap, none blocking: two NITs
on how a demoted pick is *counted* (never on what it computes) and four INFOs. The give-way's pick path, the one
thing this round adds, is right at every call site and right against the manager's rule.

# P125u merge review round 8 - diff `37c7523ca..HEAD` against PLAN-p125u-ik2-elastic-3.md and the coder's report

Inputs: the brief's `REPORT-p125u-ik2-elastic-3.md` still does not exist; the coder's report is the committed
`FIX-REPORT.md`, whose last section (769-867) is this round. Its NIT 1 is closed the way it says: `REVIEW-BRIEF.md`
is untracked in this worktree (`git ls-files` empty, `git status --untracked-files=all` silent), so the repoint left
nothing to commit - recorded, not a defect. Since the round-7 review (`ce1032661`) the range adds the card result
(`dc718cb8d`), the fix (`5ef9b1673`: `src/ik2/ik2_main.cu` +51, `tools/card_tests/ik2_kv_start.sh` +3), the INFO-3
line (`9e2c89d53`) and the report (`7b60e8e03`). `src/ik2/ik2_vmm.hpp` is byte-identical to the file rounds 5-7
verified (last touched `700f9c053`), and this round's added lines contain no `cuMem*` / `hipMem*` call and no new
`printf`, so what those rounds established of the VMM branch and the log surface stands verbatim.

## Verdict: MERGE-WITH-NITS

The manager's rule - no unmap while a kernel can still read the chunk; tonight's 1.2.4-pre crash was a trim
unmapping state still in use - holds at every unmap site, re-read here at the shifted line numbers:

1. `kv_give_back` (`ik2_main.cu:2066-2147`): `gave0 <= 0` returns before the driver (:2070); every GPU's `D.s`/
   `D.cs` and `g_kv_cs` are waited for (:2076-2081) before any `Range::shrink`; the refusal repair remaps and the
   count only ever lands on the least-mapped floor, so a counted chunk never stands over unmapped VA. Call sites
   stay host-side between requests: :11005 (the trials' end before READY), :11674 (a kept conversation's
   grow-failure end), :11865 (a cancelled read's end), :12087 (the answer's end) - none on a token's path, each
   after the DONE/@END line the Monitor needs.
2. `kv_take` (:2160-2371): all streams waited at the top (:2175-2179); the step-1/step-3 `copy_span` launches are
   queued on `g_s` after that wait and a per-pool `cudaStreamSynchronize(g_s)` (:2296) closes them before that
   pool's `shrink` (:2304); a refusal stops the walk (:2306-2310, :2322-2323). Step 6's table rewrites are plain
   runtime HtoD (:2338) after the pool loop's waits, with a closing `g_s` wait (:2342) - so the pinned RAM a table
   is about to point at was written by step 1's copies, which that same wait closed.
3. The new exposure this round opens - a demoted expert's VRAM going back while its *bytes* stay in the tables'
   reach - is closed on both sides: after the compaction every slot in `[n1, n0)` is `owner = -1` (step 2 clears
   the victims, :2251-2253; step 3 moves every true survivor down and clears its source, :2262-2273), `EC.loc` is
   -1 for a demoted expert (:2252) so `where()` (:1184) can never hand its slot out again, and step 6 points
    `tab_blob` *and* `tab_h` at the RAM copy (:2329-2340). Nothing else in the engine holds an expert pointer:
    the only direct `P.data +` resolutions outside `get()`/`where()` are the offload paths (:3068, :4223, :7183),
    all unreachable on an elastic start (`EC.pools_vmm` at :9980 excludes `g_off_want`), plus `ExpertCache::lend`
    (:1671) - and the elastic start never borrows a pool for scratch, since `W.T_sup` is 0 wherever `g_fast_want`
    holds (:9604) and `big_begin` returns on `T_sup <= 0` (:7489). The token/block paths read their pointers from
    `Ly.tab_blob` *inside* the launch (`route_token` :4080, `group_route` :5238) - which is
   why the graphs need no re-record and why a rewritten table reaches the very next token.
4. HIP parity: no VMM call added or changed; both branches of `ik2_vmm.hpp` keep the full set - CUDA at
   reserve :199 / create :239 / map :250 / release :259 / setaccess :267 / unmap :279 (commit's rollback) and :315
   (shrink) / addr_free :341, HIP at :488/:509/:516/:517/:527/:461 (and :540) / :481 - and the CUDA branch still
   loads its entry points as one gate (:76-79).

## The batch-14 fix (`5ef9b1673`) - verified point by point

1. `ExpertCache::ram_at` (:1195-1197) indexes `host_at` exactly as `loc` and `ghost_at` are indexed (`l * E + e`,
   the vector sized `n_layers * E` at both :1355 and :1408), and the `host_at.empty()` belt makes it null on any
   cache that never initialised. `host_at` is written only at :2232 for `P.owner[s]`, and `take_plan` selects
   owners only (`owner[s] >= 0`, `ik2_plan.hpp:159-160`), so the index is always in range and always an expert of
   that pool.
2. `get()` hands it over **before** `alloc_slot` (:1615-1618), so no slot is claimed, `alloc_slot`'s
   `die("expert cache: no slot free")` (:1336) is no longer the end of a demoted pick, and - the part that matters
   for the bus reads - `copy` is never reached: no `copy_in` can queue a write over bytes the tables are reading.
   The bytes themselves are written once, by kv_take, and waited for (:2239 queued, :2296 waited, :2338 pointed at).
3. Invariant that makes the ordering safe: `host_at` set implies `loc == -1` and nothing re-slots it - `get()`
   returns before taking a slot, and `loc` is cleared only at init (:1353/:1406), by `alloc_slot`'s eviction
   (:1622, unreachable for a demoted pick), by `lend` (:1666) and by kv_take (:2252). The eager branch order
   (`ram_at` before `has`) can therefore never disagree with the table.
4. The three miss-batching callers are met where they branch, as filed: `prefetch_layer` skips demoted picks
   (:2936), so it never asks for a slot for bytes that need none; the prefill `exec` puts the RAM pointer straight
   in `X.slot_ptrs[e]` and leaves the expert out of both `hit_exps` and `miss_exps` (:3081-3086), which is exactly
   right for everything downstream - `run_exp` is driven by `W.cnt[e]` over all experts (:3126-3180, :3309-3319),
   while the copy-batch waits key off `miss_exps`/`miss_pos` (:3091-3100, :3311-3317), so a RAM pick is computed
   with no wait and no upload; and the g_mv loop classifies it ready-at-once (:7240-7243).
5. The g_mv loop's bookkeeping closes: `slot_of[i] = -1` is never consumed (only `EC.slot_sseq(slot_of[i])` at
   :7292 reads it, and only for `lazy[]` entries, which a demoted pick can no longer join); `EC.slot_sseq`
   (:1583) would have indexed `pools[-1]` had the -1 reached :7253/:7261/:7270, and those three lines are all
   behind branches the `ram_at` continue precedes. `W.seen_stamp`/`seen_late` are not set for a demoted pick, which
   is harmless - the second pick of the same expert re-enters the `ram_at` branch and gets the same pointer and the
   same `late = 0`, so the two-part grouping (:7332-7357) and the combine order per token (by `id[i]`, :7305-7309)
   stay exactly the cache-independent sums the file's invariant asks for.
6. The die stays where round 7 left it: a resident-start miss with neither a free slot nor an evictable one still
   ends the process, and the report says so with its reason (:2274-2283).

## The round-7 INFO 3 (`9e2c89d53`) - verified

`err.clear()` at :691 sits on the success tail only. Every caller passes a fresh local string (:7722, :10719,
:10959, :11577, :12107, :12224) and reads it only on the false return, so this changes no behaviour today - the
close the review priced, at the price it was priced. See NIT 2 for the two returns it does not cover.

## Checks run this round (one at a time, per the plan)

- `tests/ik2_plan_test.cpp` built fresh (`g++ -std=c++17 -Wall`, `scratch/ik2_plan_test_r9`) and run: **ok**, no
  warnings - the high-water and free-list checks the plan names, the 262144-row walks, the b4 figures and the
  batch-12 straddle pin (`tests/ik2_plan_test.cpp:246-257`) plus the restored not-`--parallel` gate pin (:67-68).
  The round changes no `ik2_plan.hpp` figure, as its report says.
- Fresh build dir `scratch/build-ik2-elastic-3s` (CUDA 13.1, `CMAKE_CUDA_COMPILER` pinned, sm_75, Release):
  configure exit 0 ("Saguaro: CUDA enabled, arch 75", "saguaro-ik2 for 75"), `--target saguaro-ik2` exit 0 with
  exactly the three standing warnings (`kFaRawQ4`, `Shards::num`, `g_apu`), none in or near the changed regions
  (`scratch/build3s-configure.log`, `scratch/build3s.log`).
- `bash -n tools/card_tests/ik2_kv_start.sh` clean; its gates are the ones the last rounds verified (200 +
  `alpha` + switch 200 + the `set aside` witness), and the round adds one clause to the growth-read FAIL note
  (:256-258) naming `expert cache: no slot free` after a `tier gave way` line as this class.
- Generated file: `git log 37c7523ca..HEAD -- engines serve tools/saguaro` is empty and the range names no `.py` at
  all, so `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` are not engaged.
- Paths/secrets: the whole-range diff adds no out-of-repo path in code (the only `/usr/local/cuda-13.1` strings are
  prose in the report's build notes) and no key, host or token; the card script still drops the api_key from its
  config copy.
- Locks/threads: the range adds no mutex or lock guard (the one new sync primitive in the range is the header's
  `std::atomic_size_t units_returned()`, header-inline, no nesting); everything this round touches runs on the
  request thread between requests, and the round adds no print at all.
- No GPU, no server, no model run (the plan: no GPU runs). The HIP branches were not re-syntax-checked: the header
  is untouched since `700f9c053` and the round adds no VMM or HIP-syntax line - rounds 5-7 checked both branches
  with the methods instantiated and that verdict stands verbatim.

## NIT 1 - a demoted pick is counted as an upload-miss, and the Monitor goes on saying "all picks in VRAM"

`get()`'s branch is below `++misses` and `if (missed) *missed = true;` (:1602-1618), so a pick served from the
tier's pinned RAM is reported as an expert copied up now. Nothing is wrong today: the only two callers that pass
`missed` are the `g_tp` and `g_ep` token paths (:6966, :7078), both excluded from the elastic start by
`!dual()` at :9980, and both merely order `g_ep_cp` behind the (empty) copy - an event with nothing on it is free.
But the same root shows in the Monitor: `tier_kv` computes its hit/fetch figures from hits/misses only
`else if (!g_fast)` (:11138) and `pick_counts` short-circuits to "all picks found" on `g_fast` (:11158-11160),
while nothing clears `g_fast` when the tier gives way (:10372 is its only write) - so after a give-way the STAT line
keeps printing `vram_hit=1.0000 ram_fetch=0.00` (and DONE's pick counters keep saying every pick was a hit) on a
card where a share of them are bus reads. The counters are honest where they were extended for exactly this
(`experts_demoted=` on the KVVRAM map line, :11067-11074, and `vram_used`/`ram_used` there move with the take
because `total_bytes()` follows `n_slots`), so this is a reporting nit, not a wrong answer. Cheap close at the next
touch: `*missed = false` on the demoted branch, and let the `g_fast` hit short-circuit fall through when
`g_kv_taken_experts > 0`. No change asked.

## NIT 2 - the INFO 3 clear covers the tail return only

:583 (`!g_kv_vmm || n <= 0`) and :587 (`need <= g_kvc.used`) still `return true` with whatever `err` carries, so a
future caller that reuses one error string across grows can print an old refusal beside a no-op grow. Unreachable
today (every call site declares a fresh `gerr`/`werr`/`terr` right above its call) and the same trap INFO 3 named;
one `err.clear()` at the top of `kv_grow` would cover all three returns. No change asked.

## INFO 1 - the "nothing on this start needs eviction" invariant is inferred, not checked where it is used

Step 4's queue reset (:2284-2290) and this round's "after a demotion no caller asks a pool for a slot" are true
because the tier is fully resident, which is a chain of three gates rather than a condition at the reset:
`EC.pools_vmm` (:9980) asks for `g_kv_vmm && !g_off_want && !dual() && !g_tp` but not `g_fast`; the elastic start
(:8661-8663) excludes `SAGUARO_IK2_FAST=0` and `SAGUARO_IK2_DENSE`, which is what forces `g_fast_want` (:8711, with
`fits` set true at :8677); and `g_fast` itself needs the load's `all && raw` (:10318-10320, :10372) - the load
prints "resident path off: the cache does not hold every expert" (:10379) and carries on. If that chain ever
breaks, the elastic start would run with a non-resident tier, the reset would empty the eviction machinery, and the
first later miss of a never-resident expert would die at :1336 with no demotion involved. `g_fast` is not known at
:9980 (it is set at :10372), so the cheap belt belongs in `kv_take`, where the first request has long since run:
refuse the take with a named reason when `!g_fast`. Nothing to fix on the gates as they stand - verified - just the
invariant stated as a check rather than as a comment.

## INFO 2 - `hruns` is a keep-alive registry that does not say so

`Pool::hruns` (:1158) only ever grows (:2229) and is never read or freed: the runs hold the bytes the layer tables
point at, so nothing may free them until the tables go with the process, and the pinned RAM therefore returns only
at exit (bounded by the tier, the take being one-way). The file states facts like this where they live (the b4
comment above the member does most of it); one clause - "freed with the process; freeing one earlier would dangle
every table that points into it" - would keep a well-meant cleanup from being added at the next touch.

## INFO 3 - the pick path's only witness is the card row

The plan's named unit tests (the high-water arithmetic, the free-chunk list) are in and pass, and the batch-12
input class is pinned; but this round's behaviour - `ram_at` before `alloc_slot`, no upload queued onto a bus-read,
`late = 0` in the g_mv loop - is exercised by nothing on this box beyond compilation, and the report says so
honestly (`FIX-REPORT.md:865-867`). The card script now names the class in its FAIL note, which is the right shape for a bug only
a card can show; if a second class of this kind turns up, the piece worth making testable is the *decision* ("a
pick with a host copy takes no slot and no upload") rather than the CUDA plumbing around it.

## OFF path, locks, threads, stdout

Every new engine line is either behind `g_kv_vmm` (`kv_grow` :583, `kv_give_back` :2067, `kv_take` :2162, the park's
staging :10738, the KVVRAM line :11067) or is one null test on a vector every init fills with nulls (:1355, :1408),
so `ram_at` returns null on every non-elastic start and the miss, prefill, prefetch and g_mv paths run exactly as
before the round - the OFF-path log and stdout are byte-identical, including the silence `8e2e299ed` and `c775b6797`
carved out. No lock is taken or nested anywhere in the range. The round adds no stdout line; the gives and takes
that do print emit one `printf` with an `fflush` each on the request thread, gated on the caller's `note` flag, with
their witnesses on stderr.
