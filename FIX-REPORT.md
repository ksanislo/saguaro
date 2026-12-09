# FIX-REPORT-kvp-ik2 - REVIEW-RESULT-kvp-ik2 (ec20e9978..8f2ec5ed4) worked through

Verdict of the review: FIX-FIRST - one HIGH (H1) and four nits (N1-N4), plus three INFOs. This is
the finding-by-finding account: what changed, in which commit, or why not. Every fix is committed
on its own named-path commit; no attribution lines; PLAN/REVIEW files not committed (they stay
untracked, as the plan asks); FIX-REPORT itself is force-added past the shared info/exclude that
names it - the house way (the previous cycle's FIX-REPORT, commit 217dc3ae4, did the same).

Verification ran CPU-only throughout, inside this worktree (relative paths, scratch/ for build
trees): `saguaro-ik2` rebuilt via ninja at every fix (links clean - only the pre-existing #177-D
warnings the review already noted), `ik2_convs_test` rebuilt and run green (rc=0) after the
ik2_convs.hpp touches. No GPU was touched: no CUDA/HIP test binary, no engine run, no nvidia-smi.
The GPU tests are left to the manager and listed at the end.

Commits, in order:

| commit | finding | what it did |
|---|---|---|
| 03f4e6b64 | H1 (FIX-FIRST) | unpark lifts the in-restore entry out of `parked` for its own restore grow |
| b40872e6b | N1 | the walk's `*gave_b` counts the RAM `evict_for` freed, as its contract says |
| 2877a7242 | N4 | the walk's `err` carries the tier's second ask's why, not the first's |
| 1c1656678 | N2, N3 | assessed: documented in code comments / here, no behaviour change |

## H1 (HIGH, FIX-FIRST) - the walk could destroy the parked conversation being unparked - FIXED

**The finding.** `unpark` holds `Conv& cv = parked[j]`; the entry leaves the table only after a
successful restore. `restore_into_bound` -> `full_rows(cv, n, false)` calls `kv_grow` while the
entry is still in `parked` (ik2_main.cu). If that grow is short and the tier stops at
`TakeStop::kRam`, `kv_relief` step 3 asks `g_kvp_parks->evict_for(...)`, whose LRU scan treats the
in-restore entry as ordinary: it is emptied via `went_to_folder` (the payload gone -
`if (!cv.payload) die("a kept conversation has no rows")`, `die` being `[[noreturn]]`: the engine
dies mid-request on a grow relief answered) or dropped (the entry erased, `cv` dangles - UB in
`place(cv, ...)` / `hist_out.assign(cv.hist...)` and in the later `parked.erase`). The review's
reachability: the elastic VMM start; a whole-unpark (`!fork`) of a conversation longer than the
span the request-start grow committed; the unpark grow short; the tier stopped on `kRam`; the other
payloads not covering `need`.

**What changed (03f4e6b64).** The review's third fix direction - lift the entry out of `parked`
before the restore grow, put it back on the failure paths. In `unpark` (src/ik2/ik2_main.cu:15134,
the lift-out at :15147-15148): after the bl12 claim and the folder read (both unchanged), the entry
is moved out (`Conv cv = std::move(parked[j]); parked.erase(parked.begin() + j);`) and the local
`cv` goes into `restore_into_bound`. Every failure path (`ur = 1` the grow could not commit,
`ur = -1` the old reasons - no payload, no snapshot at `upto`) puts the entry back
(`parked.push_back(std::move(cv))`, `used` intact - it stays the kept conversation it was); the
whole unpark's success leaves it out for good (what the old `parked.erase(parked.begin() + j)`
did); the partial success ticks it and puts it back (what the old `cv.used = tbl.tick()` did).
Position aside on the put-backs - they land at the end of the vector, not at `j`: LRU order is by
`used`, not by index, the caller re-finds the entry by its hist key before the call and uses no
index after it, and nothing else reads `parked`'s order.

**One hazard beyond the review, same fix.** The review's two consequences both assume the
in-restore entry itself is what `evict_for` takes. There is a third: `evict_for`'s LRU tick means
the in-restore entry (just ticked at the caller) is evicted LAST - so the entries erased before it
sit at indices below `j`, and `std::vector::erase` shifts everything after the erased position:
`cv` (a reference to slot `j`) would end up naming the WRONG conversation (or dangle at the tail)
even when the in-restore entry itself is spared - the wrong conversation's rows restored,
`hist_out.assign` reading past a shorter hist, the wrong entry erased. The lift-out covers this too:
with the entry out of the table, no erase or shift can reach it or the reference. (The review's
first two directions - a skip index threaded through `kv_grow`/`kv_relief`/`evict_for`, or a
`restoring` mark the scan skips - would have fixed the review's two consequences but not the shift;
the lift-out fixes all three with no signature changes.)

**Why not the mark.** The `restoring`-mark shape was considered and not taken: it needs a new
`Conv` field, a new skip in `evict_for`'s scan, set/clear on every `unpark` path, and still leaves
the reference-shift hazard above. The lift-out is smaller at the point of use and complete.

**Scope checks (why nothing else needed the same treatment).** `restore_into_bound` has a second
caller - --parallel's admit path (src/ik2/ik2_main.cu:15781) - which restores a LOCAL `Conv` read
from the file (never in `parked`), and --parallel is excluded from the elastic start
(ik2_main.cu:12509, `elastic_start(... g_par > 1 ...)`) where the grow is live at all
(`kv_grow` returns true without VMM), so its restore grow is a no-op and the walk cannot run
inside it. The other `kv_grow` callers hold no reference into `parked` across the grow: the
request-start grow (ik2_main.cu:16271) runs before the reach/park/unpark block; `decode_greedy`'s
(10966) runs after it; the --drafting trials (15247) run while the table holds folder heads only
(`loaded = false`, no payload - `evict_for`'s scan skips them); `full_rows(save = true)` callers
(park, slot_to_conv, QUIT) never grow; the CLI grows have no table registered (`g_kvp_parks` null,
guarded at kv_relief). `drain()`/`reap_gone()` inside `evict_for` could not reach the entry even
before the lift-out either: `drain()` applies a result only to an entry `writing` (and unpark
claims the entry's write false before the grow), and `reap_gone()` removes only `!loaded` entries
with no file (the restored entry is `loaded` - unpark reads it whole if it was not), and nothing
calls `trim_parked` during a grow (same thread, no re-entry).

**Comments made true again.** kv_relief's step-3 claim and Table::evict_for's doc said "the live
conversation is never touched (it is not in `parked`)" - true of the live one, false in spirit
while the restored one stood in the table during its own grow. Both now say the restored entry is
lifted out for the read-back's grow (src/ik2/ik2_main.cu:702-705, src/ik2/ik2_convs.hpp:457-459),
and the `ur == 1` path's "the engine and the kept conversation untouched"
(src/ik2/ik2_main.cu:16357-16359) holds again for the kept conversation (the drafter the walk
destroyed is the rule's doing, by design).

**Verification.** CPU-only: `saguaro-ik2` rebuilt (links clean, pre-existing #177-D warnings only),
`ik2_convs_test` rebuilt and green (rc=0) - though the lift-out is serve-block code no CPU test can
reach, the same domain the review put the walk itself in ("GPU-domain; ... the card script is the
witness"). The H1-shaped GPU witness for the manager is listed at the end, with the review's I3
caveat.

## N1 - `*gave_b` excluded the RAM evict_for freed - FIXED (b40872e6b)

The review's first direction taken: `kv_relief` now adds what `evict_for` freed to `*gave_b` where
it is freed (src/ik2/ik2_main.cu:708-712), so the grow's "grew to N chunks ... after the caches
gave X GiB" line (ik2_main.cu:898-900) counts VRAM, RAM and the drafter's room alike - what kv_relief's
own contract ("*gave_b the bytes freed, VRAM and RAM alike") and REPORT-kvp-ik2:38-39 already
promised. The local `tier_gave` (the ask's own subtraction, `bytes - tier_gave`) is untouched, and
the only reader of `*gave_b` is that one stderr line, so nothing else moves. The growth line's
comment says so (ik2_main.cu:892-895). With this, REPORT-kvp-ik2's claim needs no correction - the
code now matches it.

## N2 - failure wording changed on paths where the relief cannot fire - NOT changed, recorded

The review scoped this as wording only and flagged that REPORT-kvp-ik2 mentions the err clauses but
not the stderr line change. Decision: the wording stays, and this report is the record the REPORT
lacked. Reasons: (1) the new sentences are accurate on every path they ride - batch 6's
refused-commit ask is unconditional (every grow failure on a VMM start has asked the walk, so
"the caches were asked ..." / "the caches did not give way" is true even where only the expert VRAM
cache was ever reachable), and "the caches" covers the tier (it IS a cache) whether or not the
parks/drafter steps ran; (2) restoring the old per-path sentences would have to thread the walk's
depth (was the tier the only customer? did it stop on kRam?) from kv_relief out to kv_grow's
failure sentences - real signature churn for cosmetics; (3) the wording is now the settled one the
card script keys on (scratch/kvp-ik2/run.sh:220,224 grep "did not give way" and "had no room left
to give", both carried by the current lines), so a second rewording would only move the greps again.
For the operator-grep miss the review names: the old "the expert tier did not give way" is gone;
what replaced it is "the caches did not give way for the K/V grow: <why>" (ik2_main.cu:840,856)
plus the two err clauses (ik2_main.cu:865-866) - and REPORT-kvp-ik2's silence on the stderr line is
covered here.

## N3 - evict_for's floor not fully reached when a write completes mid-call - NOT changed, documented

The review's own read: under-delivery on one call, self-healing on the next grow, and the gap was
"not mentioned in the REPORT". Every code fix considered is more than a nit's worth: draining per
loop iteration frees the completed write's payload but leaves it UNCOUNTED in the returned figure
(the writer's bytes, not this call's evictions'), so the loop can over-evict other entries' payloads
to still reach `need`; counting them needs `drain()`'s return changed - it is shared with
`trim_parked` and `save_all`; a final drain-when-short has the same counting problem. The bounded
gap stays, and is now written down where the next reader meets it: Table::evict_for's doc
(src/ik2/ik2_convs.hpp:460-466) says the drain runs once at the entry, a write finishing during the
call stays `writing` until the next drain (the next request's top or `trim_parked`), and why
draining per iteration was not taken. This report is the REPORT-side mention.

## N4 - stale `err` after the tier's second ask - FIXED (2877a7242)

`kv_relief`'s kRam branch asked the tier once more after the RAM steps; on the second ask's failure
`err = terr` kept the FIRST ask's why ("the host RAM for the demoted experts would not pin") even
where the second ask failed at a different stop (`kFloor` at the quarter after the RAM gave, the
driver refusing the unmaps). Now `err = terr2` (src/ik2/ik2_main.cu:742-747) - the final stop's
story, agreeing with `stop = stop2` below it. Checked safe: `kv_take` sets `err` on every false
path the walk can reach (the one unset-err early-out needs `!g_kv_vmm || bytes == 0`, both guarded
upstream - kv_grow's VMM check and kv_relief's `bytes == 0` check - and `tier_gave == 0` on every
false path, so `bytes - tier_gave == bytes > 0`), so `terr2` is never empty where it lands. The
per-pool stderr lines carried the real story all along; this makes the caller's sentence agree.

## INFOs - no action (noted)

- I1 (scratch/kvp-ik2/inventory.md's pre-change file:line refs): scratch/ is uncommitted reference
  material and the review itself scoped it to "noting it only"; the REPORT's and this report's refs
  are current. Left as is.
- I2 (`ik2::draft::bytes` counts `d->vram` only while `destroy` also frees the pinned host buffers;
  `g_taps` stays allocated after a destroy): the review called the figure "slightly understates"
  and the taps "wasted but harmless" - informational, no finding attached; changing the give figure
  or freeing `g_taps` is outside this review's scope. Left as is.
- I3 (the card script's step-4 unpark grow is a no-op on a RAM-roomy host; its RAM-side steps fire
  only where host RAM binds): reflected in the GPU test list below - the H1 witness needs the
  low-RAM box or the re-sent-prompt read.

## GPU tests left for the manager (none run here - no GPU touched)

1. **scratch/kvp-ik2/run.sh** - unchanged, still the walk's card test (the low-memory 1M-context
   elastic-start card: baseline read, 60K growth read, three switches filling the keep pool, a
   pressure read; PASS = the GROWABLE NOTE, HTTP 200s answering "alpha", a relief witness, a "set
   aside" park, no refusal wording). Its greps still match after these fixes (the changed lines are
   the `grew to ... after the caches gave` figure's VALUE - N1 - and no wording the script keys
   on). On a RAM-roomy host it witnesses the VRAM-side steps only (the review's I3).
2. **H1's witness (the fix above)** - needs H1's shape to appear: a whole-unpark of a conversation
   past the span the request-start grow committed, under a tier that stops on `kRam` (host RAM
   pressure). On a RAM-roomy host the re-sent-prompt read at least exercises the lift-out path:
   run a growth read, switch away (it parks - "set aside"), then RE-SEND the same growth prompt
   (the timeout-retry / regenerate shape the code names at ik2_main.cu:16401) so the request
   whole-unparks the parked conversation; PASS = HTTP 200 answering "alpha", the engine log holding
   no "a kept conversation has no rows" (the die), the engine answering a follow-up request, and
   the conversation's continuation correct. On a low-RAM (lowmem-sim-class) box the same read plus
   pressure drives the full walk - the review's I3: "a low-RAM box or a re-sent-prompt read".
   Before 03f4e6b64 this shape could die or UB mid-request; after it the entry is lifted out and
   survives the grow either way.
3. **N1's witness** - on the low-RAM box where the parked conversations actually give: the "grew to
   N chunks ... after the caches gave X GiB" line's X now includes the MiB the "the parked
   conversations gave ..." line reports (plus the drafter's room where it fired); sanity-check the
   figures add up.
4. **N4's witness** - on the low-RAM box where the tier's second ask fails at a different stop:
   the grow's failure line ("the caches did not give way for the K/V grow: <why>") carries the
   FINAL stop's why (the per-pool stderr lines' story), not the first ask's "would not pin".
5. **No Linux GPU regression is possible from these commits beyond the above** - the changes are
   serve-block control flow (H1), two figures/wordings on existing failure-and-success lines
   (N1, N4), and comments (N2, N3); the CPU-side contract (Table) is unchanged and its test is
   green.

## Housekeeping

- Four commits, named paths only (`src/ik2/ik2_main.cu`, `src/ik2/ik2_convs.hpp`), no Co-Authored-By
  / Claude-Session / Assisted-by lines; PLAN-kvp-ik2.md and REVIEW-RESULT.md stay untracked; this
  FIX-REPORT.md is force-added past the shared info/exclude that names it (the house way - the
  previous cycle did the same, commit 217dc3ae4).
- serve/qfn_engine.py untouched (the diff stays ik2-only, so no regeneration was owed - as the
  review's Checks noted); tools/saguaro/extract_qfn_engine.py not run (no engines/qfn change).
- All work stayed inside the worktree; build trees under scratch/ (scratch/build-kvp-ik2,
  scratch/build-kvp-ik2-tests); no path outside it read, listed or written; no GPU, no engine run,
  no nvidia-smi.