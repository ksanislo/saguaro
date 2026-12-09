# REVIEW-RESULT-kvp-ik2 round 2 - review of ec20e9978..HEAD against PLAN-kvp-ik2 / REPORT-kvp-ik2 / FIX-REPORT

**Verdict: MERGE** - no correctness bug found, nothing owed. The round-1 FIX-FIRST blocker (H1) is fixed
and the fix verified correct against the code and complete for every path I could reach; N1/N4 are fixed
as the review asked; N2/N3's document-don't-change dispositions are sound. What remains are INFO
observations, no action owed on any. The port is faithful to QFN's kv-priority as the plan intends it for
ik2 (the plan's own consumer list - expert VRAM cache, expert RAM tier, parked conversations, page cache,
drafter caches - is the walk's order; QFN's PLE-cache-first ordering is QFN-specific, ik2 has no PLE
table), the destroyed-drafter guards are complete, and the unit test is real and green in both trees.

Reviewed: `git diff ec20e9978..HEAD` - 8 commits: ef9add08c (evict_for + test case 10), 1a2284309 (the
walk), 8f2ec5ed4 (REPORT), then the fix round 03f4e6b64 (H1), b40872e6b (N1), 2877a7242 (N4), 1c1656678
(N2/N3, comment-only), 913f3d953 (FIX-REPORT). This file replaces round 1's REVIEW-RESULT.md under the
same name; round 1's findings and their dispositions live in the committed FIX-REPORT.md and the fix
commits' messages (round 1's file was never committed - it stays out of history, its content preserved
there). Verification run here (CPU-only, no GPU touched, nothing run but the change's own unit test and
builds): `ik2_convs_test` green in both trees (scratch/build-kvp-ik2-tests and scratch/build-kvp-ik2,
rc=0 each, binaries rebuilt at HEAD first); `saguaro-ik2` rebuilt via ninja at HEAD - links clean, the
six pre-existing #177-D warnings only, none in any edited range. The plan names no CPU test module (only
the card script, GPU, for the manager); I ran ik2_convs_test - the change's own unit test, named in
REPORT-kvp-ik2 - as the CPU verification. GPU tests left to the manager, listed at the end.

## The round-1 findings, verified against the code

### H1 (was FIX-FIRST) - FIXED, verified (03f4e6b64)

`unpark` now lifts the in-restore entry out of the table before its own restore-grow (src/ik2/ik2_main.cu:15157-15158,
`Conv cv = std::move(parked[j]); parked.erase(...)`), after the bl12 claim (:15138) and the folder read
(:15139-15148, both unchanged - the read-failure erase-and-return at :15143-15144 stands before the
lift-out, so `j` is valid at the lift: claim_writing mutates the entry in place (ik2_convs.hpp:502-509)
and the load block's `parked[j] = std::move(cv)` is in place too (ik2_main.cu:15147)). Every exit puts it
back or leaves it out for good: ur != 0 (the grow could
not commit, or the old -1 reasons) pushes it back (:15177-15180), partial success ticks and pushes back
(:15186-15189), whole success leaves it out (what the old `parked.erase` did). All three hazards round 1
named are covered: the entry can no longer be evicted during its own grow (it is not in the table -
kv_relief's step-3 comment says so, ik2_main.cu:702-705, and Table::evict_for's doc, ik2_convs.hpp:457-459);
an earlier entry's erase can no longer shift it under a reference (the reference is gone - it is a local
`Conv`); and the dangling-reference erase is gone with it.

Checked beyond the fix's own claims:
- The put-back at the END instead of at `j` is unobservable: LRU is by `used`, not index (evict_for's scan
  ik2_convs.hpp:475-478, trim_parked's :420-424), the caller re-finds the entry by its hist key before the
  call and uses no index after it (ik2_main.cu:16349, :16352-16355), drain matches by conv_hash
  (ik2_convs.hpp:391-393), and nothing else reads `parked`'s order (folder_room iterates per file,
  save_now pushes heads; neither selects by position).
- `used` survives the round trip: the caller's tick at ik2_main.cu:16348 rides the moved `Conv`, the
  failure path returns it as it stood (full_rows leaves `cv` untouched when its grow fails - the kv_grow
   check precedes any payload touch, :14981-14987, and the -1 exits precede full_rows entirely,
   ik2_main.cu:15114-15117), and partial success re-ticks exactly as the old code did (:15187 vs
  the old `cv.used = tbl.tick()`).
- Nothing observes the table between the lift-out and the put-back: restore_into_bound -> full_rows ->
  kv_grow/kv_relief/evict_for is the only table-reaching code in the window and it is the point of the
  fix; drain() cannot reach the entry either (it was claimed non-writing at :15138 before the lift, and
  drain applies results only to `writing` entries, ik2_convs.hpp:392).
- Off an elastic start (the feature's OFF side) the lift-out is observably identical: kv_grow returns
  true without VMM (ik2_main.cu:781), so nothing in the window touches the table; the entry's state and
  its `used` come back as they went; the position change is unobservable per above. The one window a
  throwing restore would lose the entry (the old code kept it) is moot - no catch stands around the serve
  loop, an escaping exception terminates, and every CUDA failure path die()s.
- The second caller of restore_into_bound - --parallel's admit - restores a LOCAL `Conv` read from the
  file, never in `parked` (ik2_main.cu:15756, :15781), and --parallel is excluded from the elastic start
  (ik2_plan.hpp:40-44, `!parallel`), where its restore grow is a no-op anyway. No change owed there, as
  the FIX-REPORT says.
- The `ur == 1` caller path's "the engine and the kept conversation untouched" (ik2_main.cu:16357-16359)
  holds again: the entry is back in the table with its payload intact (the failed grow touched nothing),
  and the request fails cleanly with kv_give_back at :16372.

### N1 - FIXED, verified (b40872e6b)

`kv_relief` adds what evict_for freed to `*gave_b` (ik2_main.cu:712), so the grow's "after the caches gave
X GiB" line (:898-900) counts VRAM, RAM and the drafter's room alike - the function's own contract (:685-686)
and REPORT-kvp-ik2:38-39. The local `tier_gave` is untouched (the second ask is the tier's full remaining
debt - correct, since kv_take sets `*gave_b` only on success, :2707, so the first ask's false return left
it 0 and `bytes - tier_gave` at :707 cannot underflow), and the line's only reader is that one fprintf.
The per-step lines carry the breakdown (:714-717 MiB RAM, :756-759 GiB VRAM), so the mixed figure is
readable - see I4.

### N4 - FIXED, verified (2877a7242)

`err = terr2; stop = stop2;` (ik2_main.cu:746-747) - the second ask's why, agreeing with the stop it
returns. terr2 is never empty where it lands: kv_take sets err on every false path the walk can reach
(:2519, :2698-2700), and the one unset-err early-out (`!g_kv_vmm || bytes == 0`, :2510) is guarded
upstream (kv_grow:781, kv_relief:689).

### N2 / N3 - dispositions sound (1c1656678, comment-only - verified no behaviour change)

N3's gap is now written where the next reader meets it (ik2_convs.hpp:461-466): drain runs once at the
entry, a write finishing during the call stays `writing` until the next drain, the floor can be reached
short of `need` on this call, self-healing on the next grow; the per-iteration-drain alternative's
over-evict/counting problem is real (drain()'s return is shared with trim_parked and save_all). N2's
wording stays, recorded in FIX-REPORT and the commit message: the new sentences are accurate on every
path they ride (batch 6's refused-commit ask is unconditional - every grow failure on a VMM start has
asked the walk, ik2_main.cu:842-857), and the card script's greps key on the current wording (verified:
scratch/kvp-ik2/run.sh:220/:224 match ik2_main.cu:840/:856/:865-866). The REPORT's silence on the stderr
line change is covered by FIX-REPORT - that was the finding's only ask.

## New findings

None blocking, none actionable. INFO only:

### I1. FIX-REPORT's line refs drifted (committed file; no action owed)

FIX-REPORT.md:39 cites the lift-out at "ik2_main.cu:15147-15148" - accurate at 03f4e6b64 (verified:
`git show 03f4e6b64:src/ik2/ik2_main.cu` has it at 15147), but the N1/N4 fixes added 10 lines above it;
it stands at ik2_main.cu:15157-15158 now. Same for the H1 commit message's "ik2_main.cu:12509" for the
elastic_start call (now :12521). The quoted code is exact in both cases; noted so the manager is not
misled reading the committed report - the same class round 1's I1 flagged for scratch/inventory.md.

### I2. Step 3's corner configurations - deliberate, consistent with the table's own policy (no action owed)

The parked-conversations step gives nothing where the folder is not usable (`!on_` early-out,
ik2_convs.hpp:468): its premise is "they are on disk" (ik2_main.cu:674-675, REPORT-kvp-ik2:32), and a
RAM-only park with no folder is not an evictable cache under the rule's definition (the plan: caches
"fall back to SSD reads with only a speed penalty") - dropping it would lose the conversation outright,
so keeping it and walking on (page cache, drafter) is the conservative reading, and the walk's other
steps still answer. With SAGUARO_IK2_SLOT_GB=0 (writes() false, on_ true) the step DROPS such entries
(ik2_convs.hpp:484-491) - exactly trim_parked's own drop for an un-keepable conversation (:441-443), the
policy evict_for's doc ties itself to (:454-455). Both ends follow the table's existing policy; noted so
the manager knows what the RAM-side step does in those configurations (neither is reachable on the card
script's setup, which sets a session folder and leaves SLOT_GB at its default).

### I3. Round 1's I2 stands, unchanged (informational)

`ik2::draft::bytes` counts `d->vram` only (src/ik2/ik2_draft.cu:1131) while `destroy` also frees the
pinned host buffers (:1161-1163) - the give figure slightly understates. `g_taps` stays allocated after a
destroy (allocated apart from the drafter's own list, ik2_main.cu:13913; destroy frees only d->mem and
the host buffers, ik2_draft.cu:1160-1163), so forward() keeps recording taps nobody reads
(ik2_main.cu:5330, :3925-3931) - wasted, harmless. Round 1 scoped it "informational, no finding
attached"; the fixes changed neither.

### I4. The grow line's figure is now the walk's mixed total - by design (N1's shape)

"grew to N chunks ... after the caches gave X GiB" (ik2_main.cu:898-900) sums VRAM (the tier's two asks),
RAM (evict_for's return) and the drafter's room into one GiB figure beside the VRAM free figure. That is
what round 1's N1 asked for ("add it or correct the comment") and what the contract says (:685-686); the
per-step lines carry the breakdown. The FIX-REPORT's N1 witness (item 3) tells the manager to sanity-check
the figures add up on a low-RAM box - agreed, that is the right place for it.

## The brief's checks, with file:line

- **Correctness** - the walk's order and gating verified end to end: tier first (kv_take unchanged in
  behaviour, ik2_main.cu:694); the RAM steps run only where the tier stopped on `kRam` (:701 - correct:
  freed RAM helps only the tier's pinned demotion copies, and the stop is classified from the pin failure
  itself, :2573-2576 -> :2701); no underflow at :707 (tier_gave == 0 on every false path - `*gave_b` set
  only on success, :2707, zeroed at entry, :2508); the second ask is the tier's full remaining debt (:737,
  correct since the first ask gave no VRAM); the tier is asked once more after the RAM gave, and the
  failure carries the final stop's why (:746-747); the drafter last (:750-768). evict_for's loop terminates
  (every iteration erases an entry or de-payloads it - went_to_folder sets loaded=false, ik2_convs.hpp:668 -
  or breaks at the floor, :479); `Conv& cv` stays valid per iteration (folder_room removes files not
  entries, ik2_convs.hpp:322-324; reap_gone runs only at the loop top, :472); the synchronous write makes
  the RAM free when the call returns (:453-454, :484-485 - write_conv, not submit); the pool is never above
  itself (the step only empties - no push, no keep_n/keep_gb write); the drop wording and policy match
  trim_parked (:490 vs :442). kv_grow's two relief calls, the roll_back between them and the one-way nature
  of the gives (demotions, evictions, the destroy are never undone - the K/V commit rolls back, the caches
  stay given) all check out (:835-871). The partial-give-then-hterr case (kv_take returns true having given
   some VRAM while a later pool could not pin) skips the RAM steps on that call - but a refused commit then
   re-runs the whole walk (including them) on the second call, and a commit that lands needed no RAM: the
   ordering is the conservative one, no change owed. Registration lifetimes check out: g_kvp_parks is set
   before load_folder (ik2_main.cu:14953 < :14962), the serve block's only exits are the two _Exit calls
   (:16191, :16966 - destructors never run, the pointer cannot dangle mid-run), the CLI never registers it
   (null-guarded at :706), and g_kvp_drafter points at a main-scope variable (:13500-13503) set before any
   grow can run.
- **Feature OFF unchanged** - the feature has no switch (QFN's kv-priority introduced none - the port
  follows, REPORT-kvp-ik2:72-77; the walk is structurally gated exactly like kv_take itself). OFF = every
  non-elastic start: kv_grow returns true before any of the changed code (ik2_main.cu:781, `!g_kv_vmm`),
  and elastic_start excludes two GPUs / --tp / --parallel / streaming / Q4 (ik2_plan.hpp:40-44), so a
  remote drafter (two-GPU only, SAGUARO_IK2_DRAFT_GPU ignored off the split, ik2_main.cu:13804-13808 - and
  conf_on already requires `g_drem.dev < 0`, :16202) cannot coexist with the walk. Every changed line is
  either inside that VMM-only path (the walk :687-770, the wording :840/:856/:865-866/:898, kv_take's
  added `stop` parameter - internal, no other caller), a load-time registration with no behaviour
  (g_kvp_model_files :12040, g_kvp_drafter :13502-13503, g_kvp_parks :14953-14954), a guard that only
  fires after the relief destroyed the drafter (decode_greedy :10970, snap_copy's rings :14888, the conf
  branch :16790 - off an elastic start `drafter` is non-null whenever conf_on/snap_rings were set at the
  load, so each is a no-op there; ik2::draft::propose is NOT null-safe, ik2_draft.cu:1090-1096, which is
  why :16790's guard is a real fix, not cosmetics), or the unpark lift-out - the one change on a shared
  serve path, verified observably identical off the elastic start (above). The stale
  sctl.use_model/conf_on (set once at the load, :16201-16202) are covered by the live reads
  (:16785's `src == 1 && !drafter` downgrade, :16790's guard, :16415's spec_rows).
- **Locks / threads / stdout** - evict_for is serve-thread-only: the BgWriter thread runs the write fns
  and never touches the table (ik2_convs.hpp:242-244); drain/claim/wait are the same shapes trim_parked
  and folder_room already use from this thread (no new nested acquire of a non-reentrant lock - BgWriter's
  own mutex is taken and released inside each call, and room_for's bgw_->wait waits for the writer to
  finish without the serve thread holding anything the writer needs). The lift-out adds no cross-thread
  touch (single serve thread; the claim at :15138 waits the write out before the entry leaves). New output:
  two stderr give-lines (:714-717, :756-759) and two NOTEs on the caller's flag with fflush (:718-723,
  :760-765) - all on the serve/main thread at the grow points, the kv_take/kv_give_back pattern;
  evict_for's say_ lines ride the engine's say (stderr + NOTE stdout, :14928-14931) on the same thread;
  no new writer-thread output (evict_for writes synchronously, never submits). destroy's own
  cudaStreamSynchronize(d->s) (ik2_draft.cu:1157) covers every pending drafter op - all run on d->s
  (write_context :978+, rings_copy :1139-1152) - so the mid-run destroy needs no extra quiesce, as
  kv_relief's comment says (:686).
- **Generated file** - serve/qfn_engine.py untouched (the diff is FIX-REPORT.md, REPORT-kvp-ik2.md,
  src/ik2/ik2_convs.hpp, src/ik2/ik2_main.cu, tests/ik2_convs_test.cpp - five files, verified by
  `git diff --name-only`); engines/qfn untouched, so no regeneration was owed and
  tools/saguaro/extract_qfn_engine.py need not run.
- **Tests exercise the change** - case 10 (tests/ik2_convs_test.cpp:337-398) pins evict_for's real
  contract: the 0/empty early-outs, LRU order (used=1 leaves before used=2, one conversation's worth of
  bytes takes exactly one), the whole-file head kept (file stands, points survive, payload gone), the
  dirty one written synchronously on the way out even with the writer on (:371's `!writing` assertion -
  the RAM-free-on-return guarantee), the un-keepable dropped with the entry gone, the floor (no payload
  left, nothing more to give), and the pool invariant (keep_n/keep_gb untouched). Green at HEAD in both
  trees, run here. The walk itself (kv_relief, TakeStop, the drafter guards, the unpark lift-out) is
  GPU-domain - no CPU test can reach it; the card script is the witness, with round 1's I3 caveat carried
  (run.sh's step-4 unpark grow is a no-op - the request-start grow at ik2_main.cu:16271 covers the span -
  so H1's shape needs the FIX-REPORT's re-sent-prompt read or a low-RAM box to appear). The plan names no
  CPU test module beyond the card script; ik2_convs_test is the change's own unit test per the REPORT.
- **No paths outside the repo, no secrets** - the added code reads only the model's own files
  (g_kvp_model_files from Shards::paths, ik2_main.cu:12040 - posix_fadvise is a hint, a re-read is a disk
  read) and the session folder; grep over the diff's + lines finds no absolute path, no key material. The
  card script (scratch/, uncommitted) stays ROOT-relative (run.sh:45-46), writes only under its --out
  folder, and strips api_key from its test config copy (run.sh:147). Windows: open/close/posix_fadvise ride
  the file's existing _WIN32 shims (ik2_main.cu:74-99 - `::open` -> `::_open`, posix_fadvise a no-op),
  the step-4 loop matching the pre-existing usage (:14723-14738).
- **Commit hygiene** - eight commits, each named-path (verified per commit: ef9add08c ik2_convs.hpp +
  test / 1a2284309 ik2_main.cu / 8f2ec5ed4 REPORT force-added / 03f4e6b64 ik2_main.cu + ik2_convs.hpp /
  b40872e6b ik2_main.cu / 2877a7242 ik2_main.cu / 1c1656678 ik2_convs.hpp / 913f3d953 FIX-REPORT
  force-added); no Co-Authored-By / Claude-Session / Assisted-by lines anywhere in the range (grep: 0);
  PLAN not committed (it matches the shared exclude); the worktree was clean before this review and the
  only write here is this file.
- **The walk's domain and the structural ceilings** - as REPORT-kvp-ik2:55-70 says: kv_grow is the single
  growth seam (all six call sites verified: request-start :16271, full_rows :14983, the trials :15247,
  decode_greedy :10966, the CLI :16973/:17092), it returns true without VMM, and the elastic start is the
  walk's whole domain; the no-VMM-API fallback and the --parallel load-time N-lowering are structural, not
  cache refusals, and documented as such. The --drafting auto trials run after the table is registered
  (:14953 < :15215) but the table then holds folder heads only (loaded=false - evict_for's scan skips
  them, ik2_convs.hpp:476), and a trial whose grow destroys the drafter leaves have[]/timings stale while
  every post-trial read is null-safe (:15261's `if (drafter)`, decode_greedy's guard, the conf path's) -
  the REPORT's open question owns it as a measurement artifact; drafting ends for the run either way, the
  trial's own subject.
- **The setup side** - tools/ik2_fit.py:131 `tier = room - dense - kv_gib - OFF_ROOM_GIB`: the tier is the
  remainder after MUST + K/V, as claimed; the file is unchanged by the diff, so skipping its Python tests
  is sound (round 1 verified the same line and the plan()/verdict() output in
  scratch/kvp-ik2/setup-verification.txt).
- **No new switch** - QFN's relief is registered unconditionally (engines/qfn/src/program/generate.cpp:7310,
  the set_host_relief callback; its REPORT on saguaro/q1-kv-priority: "No new env read"), so "same switch
  name pattern; default as QFN" reads as QFN's no-switch - the port matches, and the walk is structurally
  gated where a grow is short, exactly like kv_take itself.

## GPU tests left for the manager (none run here - no GPU touched)

1. **scratch/kvp-ik2/run.sh** - the walk's card test, unchanged and its greps re-verified against the
   current engine lines (the PASS gates: the GROWABLE NOTE - ik2_main.cu:12541, HTTP 200s answering
   "alpha", a relief witness, a "set aside" park, no refusal wording). On a RAM-roomy host it witnesses
   the VRAM-side steps only (round 1's I3); on a low-RAM (lowmem-sim-class) box the full walk.
2. **H1's witness (the fix above)** - needs H1's shape: a whole-unpark of a conversation past the span
   the request-start grow committed, under a tier that stops on `kRam`. The FIX-REPORT's re-sent-prompt
   read (growth read, switch away - it parks - then RE-SEND the same growth prompt, the timeout-retry /
   regenerate shape ik2_main.cu:16401 names) exercises the lift-out even on a RAM-roomy host: PASS = HTTP
   200 answering "alpha", no "a kept conversation has no rows" (the die at ik2_main.cu:14989) in the log,
   the engine answering a follow-up request, the continuation correct.
3. **N1's witness** - on the low-RAM box where the parks actually give: the "grew to ... after the caches
   gave X GiB" figure's X includes the MiB the "the parked conversations gave ..." line reports (plus the
   drafter's room where it fired); sanity-check the figures add up.
4. **N4's witness** - on the low-RAM box where the tier's second ask fails at a different stop: the grow's
   failure line carries the FINAL stop's why, not the first ask's "would not pin".
5. **No Linux GPU regression is possible beyond the above** - the changes are serve-block control flow
   (the lift-out), two figures/wordings on existing failure-and-success lines (N1, N4), and comments
   (N2, N3); the CPU-side Table contract is unchanged and its test is green in both trees.

This file is the one write; it is committed past the shared info/exclude that names it (line 42) - the
house way the sibling reviews set (846034be8, 6ce8c69d3) - as a named-path commit of this file only, no
attribution lines. PLAN-kvp-ik2.md stays uncommitted; nothing else was edited or committed.