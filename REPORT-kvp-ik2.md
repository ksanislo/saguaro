# REPORT-kvp-ik2 - the K/V grow's relief walks every evictable cache (QFN's kv-priority ported to saguaro-ik2)

Ken 12-07 RULE memory, context-wins-over-caches: conversation K/V has priority over experts, the expert
caches, parked conversations, the page cache and anything else that can fall back to SSD reads with only a
speed penalty.  A refused request, a failed admission or a truncated answer because a cache would not give
way is a BUG.  The setup plans MUST + K/V at the configured context; the caches get the rest.

Ported from QFN's kv-priority (engines/qfn/src/program/generate.cpp's set_host_relief walk, commit
4fa3018e2, merge 5deca5a62, REPORT-kv-priority.md on saguaro/q1-kv-priority).  Base ec20e9978 (merge-base
with saguaro/q1-int-135d), branch saguaro/q1-kvp-ik2.  Two commits:

- ef9add08c - the parked conversations' RAM relief: `ik2::convs::Table::evict_for` (src/ik2/ik2_convs.hpp)
  + its test (tests/ik2_convs_test.cpp, case 10).
- 1a2284309 - the relief walk itself: `kv_relief` and its customers in src/ik2/ik2_main.cu.

The full inventory with every consumer's file:line, floor and give-back rule: scratch/kvp-ik2/inventory.md
(scratch/ is not committed; its summary is the table below).

## What changed

### The walk (src/ik2/ik2_main.cu, kv_relief at :687)

`kv_grow` is the single K/V growth seam - the request-start commit, a kept conversation coming back, the
--drafting auto trials, decode_greedy's hook and the CLI run all commit through it.  Its two direct
`kv_take` calls (the expert VRAM cache, the only consumer asked before) are replaced by `kv_relief`, which
asks the EVICTABLE consumers in order, down to their floors, before the grow fails:

| # | consumer | give-back | floor |
|---|----------|-----------|-------|
| 1 | expert VRAM cache | `kv_take` unchanged: coldest pool slots copied to pinned host RAM, survivors compacted, pool tails unmapped, expert tables re-pointed at the RAM copies | the load-time quarter of every pool (`ik2plan::take_plan`'s keep_floor) |
| 2 | expert RAM tier | **not evictable in ik2 - passed through.**  ik2's experts in RAM are where the model stands (the offload path's misses read them over the bus; a demoted expert's table entry points at its RAM copy), not a cache that can fall back to a slower read - giving them up would lose experts (QFN has a resident tier with a floor that trims; ik2 has none) | - |
| 3 | parked conversations | **new:** `Table::evict_for(bytes)` - least recent payload first; a whole-file conversation keeps its head and loses only its payload (the file stays in the folder, a later request re-reads it); an unwritten one is written first (trim_parked's own policy); an un-keepable one goes as trim_parked drops it.  The live conversation is never touched (it is not in the table); the keep pool (SAGUARO_IK2_KEEP / _GB) is never above itself - the step only empties it | no payload stays in RAM |
| 4 | page cache | `posix_fadvise(POSIX_FADV_DONTNEED)` over the model's files (g_kvp_model_files, registered from `Shards::paths`) - a hint the OS takes at its own pace; a re-read is a disk read (speed only) | not forceable to 0 (OS-managed) |
| 5 | drafter caches | `ik2::draft::destroy` - the drafter's whole room (weights + context caches' VRAM and host buffers); drafting ends for this run, the answers are the same, the tokens the plain ones | nothing |

The RAM steps (3-4) run where the tier stopped on RAM (`TakeStop::kRam` - its demotion copies would not
pin), and the tier is asked once more after they give; the drafter's room is the last before the refusal.
`kv_grow` retries its commit wherever the walk freed anything; *gave_b reports the bytes, VRAM and RAM
alike.  Every give logs (stderr + a NOTE for the server's Monitor): "the expert tier gave way", "the parked
conversations gave ... MiB of host RAM back", "the drafter gave its ... GiB of VRAM back", and the grow's
success line now reads "grew to N chunks ... after the caches gave X GiB".  The failure clauses say what
was asked: "the caches were asked and had no room left to give" (refusal) vs the old bare failure.  The
give-back between requests (`kv_give_back`, chunks above the high-water) is unchanged - the walk is one-way.

A destroyed drafter leaves the run's `drafter` reads null-safe: decode_greedy drops its local copy after
its own grow; snap_copy's rings and the serve loop's confidence path are guarded `if (... && drafter)`;
every other use was already guarded (`src == 1 && !drafter`, `drafter && g_taps`, spec_step's `if (drafter)`).

### The parked conversations' relief (src/ik2/ik2_convs.hpp, tests/ik2_convs_test.cpp)

`Table::evict_for(uint64_t need)` above, + test case 10: eviction order (least recent first), the
whole-file head kept, the unwritten one written before it goes, the un-keepable dropped, the pool never
refilled, the live conversation untouched.

## The walk's domain - and the truncation that is structural

`kv_grow` returns true without doing anything where the K/V is not VMM-backed, so the walk runs exactly
where the elastic start (P125o) gives the conversation a growable cache: single GPU, resident, no
--parallel / --tp / two GPUs / Q4 KV / KV streaming (ik2plan::elastic_start; g_kv_vmm at the load).  On
such a start the commit is the start step (32768) and a conversation that grows past it takes from the
caches - the rule's fix.

Two ceilings remain, both structural, neither a cache refusing:

- **No VMM API** (the elastic start's fallback): g_kv_run drops to the commit and conversations run to it -
  the K/V is one plain allocation, it cannot grow, no relief exists.  Documented, not fixed here (QFN's
  rule has no answer for it either: its truncation class is the batch admit; ik2's equivalent is this
  fallback).
- **The --parallel fit at the load** lowers N with a NOTE where the VRAM left beside the model holds fewer
  conversations - graceful, not a refusal; the walk protects per-request growth, not the load's slot sizing.

## No new switch

QFN's kv-priority introduced none (merge 5deca5a62: "No new env read (no switch to classify)"; the relief
is "off no path").  The port follows: no new SAGUARO_IK2_* read.  The walk is always on where a grow is
short - structurally gated exactly like kv_take itself (the VMM elastic start).  Had one been needed the
ik2 pattern would be SAGUARO_IK2_KV_PRIORITY, default on, as QFN's behaviour.

## The setup side already complies - no change

tools/ik2_fit.py plans MUST + K/V first and gives the expert tier the rest: `tier = room - dense - kv_gib -
OFF_ROOM_GIB` (ik2_fit.py:131), and a K/V that will not fit in VRAM streams to RAM rather than starving
(ik2_fit.py:133-136).  Verified by running plan()/verdict() across 16/24/32 GB cards at 32K-1M (the output
rides scratch/kvp-ik2/setup-verification.txt): the offload tier is exactly the remainder after dense + K/V
+ offload room; the verdicts are honest ("chats run to 32K until it can grow" - the engine's half, this
port).  QFN's fixed-ask bug (qfn_ram_question sizing the tier from resident_budget_gib, saguaro.py:1307 /
:10450) has no ik2 counterpart: saguaro.py sizes ik2 only through IK2F.plan().  "Context x conversations":
ik2's --parallel splits one context across slots (K/V total = ctx) and the setup never configures it, so
the single-conversation sizing is correct; the engine lowers N at the load with a NOTE where it must.

## Tests run (CPU-only; no GPU touched - the constraint)

- `ik2_convs_test` (tests/ik2_convs_test.cpp, incl. the new case 10): **green** in both the CPU-only tree
  (scratch/build-kvp-ik2-tests) and the CUDA tree (scratch/build-kvp-ik2), rc=0.
- Full engine build, CUDA sm_75 (-DMAYA_NATIVE_EXPERTS=ON, third_party/llama.cpp via get_llama_cpp()):
  `saguaro-ik2` links clean - no new warnings (only the pre-existing #177-D).  ik2_plan_test builds (the
  header untouched).  No engine was run, no GPU test executed - left to the manager.
- The Python tests (tools/test_setup_ik2.py, tools/test_ik2_kv_start.py) were not run: their targets
  (ik2_fit.py, the card scripts) are unchanged.

## The card script (for the manager)

scratch/kvp-ik2/run.sh (scratch/ is git-ignored; run it from the worktree): a low-memory 1M-context start
(SAGUARO_IK2_KV=fp8 so a 24 GB-class card takes the elastic VMM start instead of streaming) with the keep
pool at 4 - a baseline read, a 60K growth read past the commit (the walk's first witness), three
conversation switches (parks fill the keep pool), then a second growth read under pressure.  PASS needs:
the elastic NOTE, every read HTTP 200 answering "alpha", a relief witness in the log, a "set aside" park,
and no refusal wording.  It reports which path the start took when the walk has no domain (streaming /
non-VMM) and says so instead of failing silently.

## Open questions / notes

- The RAM-side steps (parked payloads, page cache) fire only where host RAM actually binds (the tier's
  demotion copies would not pin).  On a card with RAM to spare the VRAM-side steps (tier, drafter) are
  what a run witnesses; the RAM side is covered by the unit test.  A low-RAM box (the lowmem-sim class)
  would witness the full walk.
- The --drafting auto trials run through kv_grow at the load, before the server announces READY: a trial
  whose grow needs relief walks the same caches (the table is registered by then, the keep pool is empty
  at that point), and in the last resort could destroy the drafter mid-trial - which ends drafting for the
  run anyway, the trial's own subject.  Where every cache is at its floor the trial fails as it did before
  the rule (no regression); the relief only removes refusals that caches could have answered.
- A trial's timing under pressure includes the relief's cost (the demotion copies, the writes evict_for
  makes) - a speed artifact of the rule working, not a measurement bug; between requests the card is quiet
  (kv_give_back's premise), so destroy needs no extra quiesce.
- The eviction of an unwritten parked payload writes it synchronously (trim_parked's policy) - on a slow
  disk that write is inside the growing request's latency.  The alternative (drop it, re-read later) would
  lose the conversation's tail; the write is the safer give.
- The plan said "never commit REPORT/PLAN files"; the task says commit the REPORT.  Resolved as QFN did
  (8b3c0d2cd force-added its report): this REPORT is committed with git add -f (it matches the repo's
  REPORT-* exclude), the PLAN is not.