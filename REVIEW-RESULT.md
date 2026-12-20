VERDICT: FIX-FIRST

# REVIEW-RESULT - p3-delete-engine-refusals-2 (read-only review of `git diff f92329d0b3..HEAD`)

Reviewed `f92329d0b3fcd322346ca24391381a6ae16208e2..HEAD` (`556706e20`; three commits: `76a393482` row 1,
`3b0c401b8` rows 2/3/4, `556706e20` the REPORT) against PLAN-p3-delete-engine-refusals-2.md,
REPORT-p3-delete-engine-refusals-2.md, and the binding refs the plan names (ref/PLAN-p3-delete-engine-refusals.md
and its F1, ref/REVIEW-RESULT.md round 27).  I read the full diff line by line, re-verified every blocking reason
and every deleted-list line number first-hand, ran the plan's named CPU modules one at a time, and re-checked the
grep post-conditions, the QE side of the marker change, and the row-6 dependency.  No code was edited; this file
and ./BLOCKED.md are the only things written.  CPU only - no GPU, no engine build or run, no `nvidia-smi`, no
CUDA/HIP binaries.

**The verdict is FIX-FIRST on the brief's binding plan-conformance rule, alone.**  The plan re-files rows
1/2/3/4/6/7 and says "Replace each read/use with the Broker's figure, then delete; pin each deletion with a
test; item 1's grep post-condition must hold."  Rows 1, 3 and 4 are landed and pinned; row 2 is realised-as-a-pin
and row 7's env-read clause is met.  But **row 2 (give_floor), row 6 (the ram/vram finish words) and row 7's grep
post-condition are missing or deferred by the coder** - and "any required item missing or 'deferred' by the coder
is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the reason given."  This is the same ground as ref/REVIEW-
RESULT.md (round 27), which was FIX-FIRST for the same six rows before the manager re-scoped them here.  The
coder's handling is sound and every blocking reason re-verified first-hand (F1 below); the scope decisions and the
one missing dependency are the manager's, not new coder plate - so ./BLOCKED.md names them for the manager at once.

The code that did land is clean: **no correctness findings.**  Rows 1/3/4 are correct, the happy path and the
env-unset path are byte-identical, the QE treats the collapsed `ram`->`solo` marker alike (verified), the
takeover-branch change closes a latent asymmetry in the safe direction, no new locks, no generated file touched,
no test weakened.  Details, the first-hand verification and the conformance table follow.

---

## The landed rows, verified correct first-hand

### Row 1 - the slot budget is no longer an env read (done, `76a393482`) - correct, with one disclosed deviation

The two load-time sizing sites (base generate.cpp:7721 and :17718 - both line numbers re-verified byte-exact
against `f92329d0b`, scratch/review_base_generate.cpp) read
`std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)`.  Both now
read `std::min<uint64_t>((uint64_t) 1024 << 20, reserved)` (generate.cpp:7721, :17718 - current tree).  The env
name is gone from `engines/qfn` entirely (grep: 0), the doc comment at :299 is reworded, and the REVIEW catalog
entry in tools/test_repeatable_switches.py is deleted with it.

* **The deviation is real but forced, and disclosed.**  The plan says "replace with the Broker's figure", but no
  plan- or Broker-supplied budget figure exists anywhere in the tree (ref/REVIEW-RESULT.md F1 re-verified this:
  grow-path's Broker supplies the admission wait / working-minimum give / rank-7 staging seat - not a load-time
  slot budget).  The coder compiled in the env's own default (1024 MiB), which is behaviour-preserving when the
  env is unset and is exactly what SPEC MEM-8 names ("budgets come from the plan (today `SAGUARO_ELASTIC_SLOTS_MIB`
  default 1024", scratch/p3dr2/SPEC-saguaro.md:56).  Deleting the reads outright would size the slots by nothing
  (F1's blocker).  This is the one judgement call in the landed rows and the report flags it for the manager.
* **The `elastic_slots_env` helper stays and is not dead** - other envs still use it (generate.cpp:7730
  `SAGUARO_ELASTIC_IDLE_SPARE_MIB`, :17516 `SAGUARO_ELASTIC_SLOTS_STEP`, :17846).  Verified.
* **The test_repeatable_switches.py removal is sound** (statically - not a plan-named run module): its READ regex
  (tools/test_repeatable_switches.py:25) matches the `*env*("SAGUARO_...")` helper form and the test scans
  `engines/qfn/src` only (docstring :1/:13), so a stale REVIEW entry for an env the engine no longer reads would
  fail `test_review_has_nothing_stale`; the env is also absent from the NEUTRAL baseline list (tree-wide grep), so
  no second list goes stale.  saguaro.py's own read is out of this test's scope (see M1).
* **check_env_ban is unchanged** (my run: 3118 reads / 2265 pairs, rc 0, all allowlisted) - the engine's read was
  the helper form, which the ban never matched, so no allowlist update is owed; the only allowlisted read of the
  name is saguaro.py's (config/env_reads_allow.txt:910).  Verified.

The disclosed consequence of row 1 is M1 below.

### Row 2 - `give_floor` IS the staging ring; realised as a pin, not a deletion (done-as-pin, `3b0c401b8`) - the plan's premise is false

The plan lists `give_floor` for deletion ("the floor is the staging ring", and the re-filed header "the Broker
supplies ... the staging floor").  The coder did not delete it and pinned the invariant instead
(`Row2StagingRingStaysSized`, tools/test_delete_engine_refusals.py:57-72).  **I re-verified the coder's reason
first-hand and it holds:**

* `give_floor = 128` (generate.cpp:17591) is the caller's sizing the routine give seat passes to
  `ExpertVramEvictable` as `staging_slots`: `gvev[k] = make_vram_evictable(k, give_floor)` (generate.cpp:17915).
* grow-path's Broker did **not** replace it - it added a SECOND seat alongside: the rank-7 working-minimum seat
  `grow_gvev[k] = make_vram_evictable(k, 0)` (generate.cpp:18905).  The design comment records exactly this
  (generate.cpp:17871-17880: "the staging ring (MEM-8's floor, in place of the fixed give_floor) is the caller's
  to size ... while the routine seat keeps give_floor exactly as it was").
* evict_experts.hpp requires the caller to size the ring and never hardcodes it internally (:12-13 "the expert
  VRAM floor at the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled
  constant"; :88-96 "slots [0, staging) are the staging ring (never given)").  Deleting `give_floor` would leave
  the routine seat's ring unsized - F1's exact blocker, still true after grow-path.

So row 2 has no "Broker figure" to substitute and no safe deletion to make.  The coder's handling (pin the
invariant so a future deletion that unsizes the ring fails) is the responsible move, but it is **not the deletion
the plan names** - which is why row 2 is a conformance miss (F1) and a manager scope call, not a MERGE.

### Row 3 - `give_tail` deleted (done, `3b0c401b8`) - correct

`give_tail`'s only use was the suffix of `slot_admit_fit`'s slot-budget refusal (base :19177); row 4 removed that
refusal, so the lambda (base :18842-18856, re-verified) and its comment are dead and deleted.  Grep: 0 in
generate.cpp.  **No dead captures:** the lambda's `give_on` / `give_off_why` / `gv` remain heavily used elsewhere
(31 / 6 / 53 occurrences), so the deletion leaves no unused-variable warning.  Pinned
(`Row3GiveTailGone`).  One stale comment survives - N1 below.

### Row 4 - the admission memory refusal is a wait marked `solo` (done, `3b0c401b8`) - correct, and it closes a latent asymmetry

A memory shortfall at batch admission is now a wait (grow-path's Broker `BWAIT <slot> memory`, gated by
`bwait_mem` at generate.cpp:19132-19136) plus a `solo` marker - never a refusal.  I traced every changed site:

* **The neutral line** (generate.cpp:19159): `slot_admit_fit`'s `!ok` block now sets
  `e = "elastic slots: the slot is not backed for this conversation"` - the three-way RAM/VRAM/budget refusal
  (base :19169-19177) is gone.  `device_fatal_if_sticky` (:19157) still names a poisoned card, and the two
  device-sync paths keep their own words (:19033, :19148 "elastic slots: device sync failed") - so a device fault
  still rides out unmarked, never as a memory wait.  Verified: the neutral prefix is produced at exactly one site
  (:19159) and matched by the classifiers below; the device-sync strings do not match it.
* **The serial classifier** (generate.cpp:30051): `adm_solo = err.rfind("elastic slots: the slot is not backed",
  0) == 0;` - the three memory matches collapse to the neutral prefix; the stderr detail loses its
  `no VRAM`/`slot budget` ternary (the diagnostic now fires for every memory shortfall, including RAM - a stderr
  only change, consistent with the unified marker, no protocol effect).  `err` is `copy_to_slot`'s propagated fit
  error (copy_to_slot -> slot_admit_fit at :19332), so the prefix matches.  Verified.
* **The takeover classifiers** (generate.cpp:30037, :30042): `adm_solo` on the neutral prefix (was `adm_ram` on
  "no RAM is left").  **This closes a latent asymmetry F1 did not name:** a takeover-branch VRAM/budget refusal
  previously set *neither* marker (`adm_solo` was never assigned in that branch) and so rode out as a device
  refusal - ending the request; every memory shortfall now marks `solo` and the request continues.  Verified:
  `takeover_save`'s failures are device/checkpoint/MTP only ("batch admission: device sync failed",
  `conversation_checkpoint_save`, `mtp.idle`/`mtp_pass_idle`) - none carries the neutral prefix, so the
  `takeover_save` branch (:30042) never marks solo, matching the report's claim.  `adm_solo` is declared and
  initialised false at :30015.
* **`no_room`'s BRA** (generate.cpp:22470): always `solo` now (was `why.rfind("no RAM is left",0)=="ram" ? "ram"
  : "solo"`).  **Behaviourally equivalent:** its two callers pass `slot_admit_fit`'s error (:22549, which can no
  longer be a "no RAM is left" string) and "no VRAM for the YaRN RoPE rows" (:22646, which said `solo` before) -
  so the `ram` branch was already dead.  Verified.
* **BADM** (generate.cpp:30300): `adm_solo ? " solo" : ""` (was `adm_ram ? " ram" : adm_solo ? " solo" : ""`).
  On the happy path (`cont=true`, `adm_solo=false`) both old and new emit `BADM <slot> 1` with no marker -
  **byte-identical**.  Verified.
* **The QE treats `ram` and `solo` alike** (the report's load-bearing claim): serve/qfn_engine.py:2698 and :2727
  both branch on `adm.get("why") in ("ram", "solo")` / `adm_why in ("ram", "solo")` - wait for room, retry the
  slot, never fail the request.  So collapsing `ram` into `solo` preserves driver behaviour.  Verified first-hand.
* **The wait detail** (generate.cpp:19313-19318, `slot_grow_or_end`): reworded off the refusal wording and the
  deleted env name; the `return 2` wait is unchanged.  Verified.

The pins: `tools/test_delete_engine_refusals.py` `Row4MemoryRefusalGone` (source pins, ran 6/6 - below) and
serve/test_batch_admit_fallback.py `test_the_engine_speaks_it` (host-compiles the new single classification + the
BADM `solo` line with `-std=c++17 -Wall -Wextra -Werror` and runs it: the neutral memory line marks `solo`, the
two device shapes mark nothing).  I reviewed the host-compile fixture's diff statically (it is not a plan-named
run module); the report's "14 OK" is taken as reported.

---

## Findings

### F1 (the verdict's basis) - rows 2, 6 and 7 are required items missing or deferred; escalated to the manager (./BLOCKED.md)

The brief's binding rule makes any missing/deferred required item FIX-FIRST whatever the reason.  All three
grounds are re-verified first-hand and all three are things the coder cannot fix from this worktree:

* **Row 2 (`give_floor`) - missing (realised as a pin).**  The plan's premise ("the Broker supplies ... the
  staging floor") is false: grow-path added the rank-7 seat at 0 (generate.cpp:18905) but kept `give_floor`
  (:17591/:17915) as the routine seat's ring.  Deleting it would unsize the ring (evict_experts.hpp:12-13/:88-96;
  F1).  The coder pinned the invariant instead.  **The manager's scope call:** accept the pin as row 2's
  realisation, or supply the replacement the plan assumed.  Coder cannot fix (no figure exists to substitute).
* **Row 6 (the `ram`/`vram` finish words) - missing (disclosed, not landed).**  Three sites remain live:
  generate.cpp:19573 (`slot_end(b, "vram", true)`, the YaRN move - the slot is `sl.tainted` there, a retry of a
  non-retryable state), :20251 (`slot_end(b, "vram", false)`, `end_slots_vram` - ends every slot in a group
  mid-window, a pipeline-state change), :29315 (`finish = vram ? "vram" : "ram"`, the solo one-shot - no settle in
  the reply loop to retry a wait at).  (Base line numbers per the report's deleted list: :19591/:20269/:29330 -
  re-verified.)  None is CPU-testable (serve-loop/pipeline runtime paths, no fake-engine or host-compile
  coverage), and converting one to a true hold-and-retry needs the hold mechanism **p3-pause-engine has not
  added** - verified: `5b194aeeb2` / `7c045390c2` are NOT ancestors of HEAD and `pause_path.hpp` is absent from
  this worktree.  **The manager's sequencing call:** row 6 sits behind p3-pause-engine in the dependency chain
  (ref/REVIEW-RESULT.md:73-74: grow-path --> pause-engine --> delete-engine-refusals --> delete-qe-refusals) but
  this job's base is grow-path.  Coder cannot fix (missing dependency + cards).
* **Row 7 (item 1's grep post-condition) - missing engine-wide (env-read clause met).**  The env-read clause is
  done (`SAGUARO_ELASTIC_SLOTS_MIB` = 0 in `engines/qfn`; check_env_ban 3118/2265 unchanged; the allowlist
  correctly untouched).  The grep clause - "no 'no VRAM is left' / 'no RAM is left' text in engines/qfn" - does
  **not** fully hold: I re-counted **16 hits in 4 files** (scratch/review_grep_plan_strings.txt), and they are
  exactly the successor-owned set the report tabulates, none of which this job may touch under the governing
  constraint ("delete only what the P3 paths have replaced; nothing new"):
  - the 10 solo-session ERR paths (generate.cpp:25987, 26342, 26346, 26366, 26434, 26991, 27855, 27856, 27862,
    29491) - `p3-delete-solo-session`, not landed;
  - the expert-cache stderr (generate.cpp:9380, verify.cpp:892) - `p3-delete-qe-refusals`, not landed;
  - the 4 comment-shaped hits that document still-LIVE refusals (vram_park_pick.hpp:2, device_error.hpp:7,
    generate.cpp:8129, :26340) - dropped only with their refusals (F1: "dropping them now would be 'new'").

  The report is explicit that the post-condition "cannot fully hold from this job alone without breaking the
  plan's own governing constraint" and asks the manager to re-scope deliberately if the whole post-condition is
  meant to close here.  **The manager's scope call.**  Coder cannot fix (the successors have not landed).

The plan's "item 1's grep post-condition must hold" is therefore not met from this job alone, and rows 2/6 are
not landed.  Per the brief these are FIX-FIRST; per the run instructions, because the grounds are manager scope
calls and a missing dependency the coder cannot fix, ./BLOCKED.md names them so the manager is told at once.  The
coder's handling across all three is endorsed - the analysis is sound, the disclosures accurate, and a further
review round cannot resolve a scope decision.

### M1 (MEDIUM, disclosed - for the manager's awareness) - row 1 leaves a setup/engine budget split

The engine now sizes its slots by the compiled 1024 MiB (generate.cpp:7721, :17718), but saguaro.py's setup-time
validity check still reads `SAGUARO_ELASTIC_SLOTS_MIB` (saguaro.py:12134, :12293; allowlisted at
config/env_reads_allow.txt:910).  The report discloses the consequence verbatim: "an operator who sets the env
changes setup's check but not the engine's budget."  So an operator who raises the env to give the engine more
slot budget will find setup validating against the raised figure while the engine still uses 1024 - setup can
pass a `--parallel N` the engine cannot back (the worst case is a wait/solo under CTX-1, never a failed request,
but the operator's knob silently stops reaching the engine).  The engine deletion is correct per MEM-8; aligning
saguaro.py's check is a separate scope call (the report puts it out of this job's scope, and the plan's row 1 is
engine-scoped).  Recorded so the manager sees the operator-facing consequence of the deletion.

### N1 (nit) - stale `give_tail` reference in evict_experts.hpp

engines/qfn/src/program/evict_experts.hpp:128 still describes the give band as "for the caller's gauges (KMEM /
give_tail)" after row 3 deleted the `give_tail` lambda.  The row-3 pin is scoped to generate.cpp, so it does not
catch this.  Comment only - the code is right, the gloss dangles.  (evict_experts.hpp is not in the diff; left to
its owner or a future cleanup - "nothing new".)

### N2 (nit) - the takeover-branch classifier change is not pinned or host-compiled

Row 4's takeover-branch classifiers (generate.cpp:30037, :30042 - the change that closes the latent asymmetry)
are not covered by the host-compile fixture (which extracts only the serial line :30051) nor by a source pin
(`Row4MemoryRefusalGone` asserts the serial `err.rfind(...)` line, not the takeover `se.rfind(...)` lines).  The
takeover switch is off by default ("its switch is off by default until the card run", generate.cpp:30013-30014),
so the change is latent in production and in the safe direction (solo continues the request).  A pin when the
switch is exercised would close the gap.

### Info (no action)

* **I1**: tools/release_gate.py's `LONGCTX_REFUSAL_RE` (:1112-1121) still carries now-dead patterns - "the slot
  budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room" and the `ram` BADM alternative - and its comment (:1098-1100)
  still states the old "a memory refusal always says solo or ram" rule.  The engine emits neither now.  The
  gate's behaviour on the lines the engine *does* emit is unchanged (`BADM <slot> 0 solo` still fails the step);
  the one interaction is that the takeover-branch memory shortfall now marks `solo` where it previously rode out
  unmarked, so the gate now fails on a case it previously passed - a change in the direction of catching more,
  and a consequence of the disclosed latent-asymmetry close.  The gate is a GPU/release step, not CPU; release_gate
  .py is not in the diff.  Recorded for the manager.
* **I2**: the engine build/link is unproven - the changed generate.cpp region has no whole-build compile evidence
  beyond the host-compile fixture (grow-path's I2, carried).  This is **not** a deferral of a plan-named check:
  the plan's run list is "that test + check_env_ban + the stdout lint" (ref/PLAN-p3-delete-engine-refusals.md:15,
  inherited by "Same checks"), and that plan is explicitly "CPU only" (:4).  Neither plan names a CUDA build or
  the HIP syntax check; the HIP syntax check's file set (tools/hip_syntax_check.py's `variants()`: src/kernels,
  src/prefill, src/hy4, src/ds4, src/mm3, src/ik2, src/ling) does not include generate.cpp, and the diff touches
  no HIP/CUDA source, so the check would add nothing here.  The compile-safety of the changed region is
  corroborated statically: the give_tail deletion leaves no dead captures (give_on/give_off_why/gv still used),
  `adm_solo` is declared/initialised (:30015), and the neutral line is produced at one site and matched at three.
  The toolkit builds (link proof) and CB2 remain owed to the manager's card rig (below).
* **I3**: the coder's run list exceeded the plan's "Run ONLY" with four CPU serve modules
  (test_batch_admit_fallback, test_paul_kv_giveway, test_qfn_vram_finish, test_vram_refusal).  All are CPU-only,
  directly exercise the changed pins, and strengthen coverage; I reviewed their diffs statically (test_qfn_vram_
  finish / test_vram_refusal are untouched by the diff - verified by `git diff --name-status`).  Not a
  conformance miss against the coder's work; noted for the record.
* **I4**: the report's Row 6 line numbers (:19591/:20269/:29330) are base (`f92329d0b`) figures, as its deleted
  list's "Where (base)" column states; the current tree is :19573/:20251/:29315 (the shift is the deletions
  above them).  Correct as stated.  I re-verified all 13 base line numbers in the deleted list byte-exact.

---

## Plan conformance

Graded against PLAN-p3-delete-engine-refusals-2.md and the ref/PLAN-p3-delete-engine-refusals.md items it
inherits ("Same checks").  "Done" = the item's work is in a commit reachable from HEAD; "missing" = not landed
here (the brief's rule: missing/deferred => FIX-FIRST).

| # | Plan item | State |
|---|---|---|
| 1 | Row 1 - delete the `SAGUARO_ELASTIC_SLOTS_MIB` reads (budget from the plan, MEM-8); pin | done (`76a393482`) - generate.cpp:7721/:17718 compiled default, name gone from engines/qfn, REVIEW entry deleted; pinned (Row1SlotBudgetNoLongerAnEnvRead).  Disclosed deviation: no Broker/plan figure exists in the tree, so the env's own default 1024 is compiled in (MEM-8's "today ... default 1024"); see M1 for the disclosed setup/engine split |
| 2 | Row 2 - delete `give_floor` (the floor is the staging ring); pin | missing - disclosed "already realised" + pinned (Row2StagingRingStaysSized), not deleted.  The plan's premise is false: grow-path added the rank-7 seat at 0 (:18905) but kept give_floor (:17591/:17915) as the routine seat's ring; deleting it unsizes the ring (evict_experts.hpp:12-13/:88-96; F1).  Manager scope call (F1) |
| 3 | Row 3 - delete `give_tail`; pin | done (`3b0c401b8`) - lambda + comment deleted, 0 in generate.cpp, no dead captures; pinned (Row3GiveTailGone).  Nit N1 (stale evict_experts.hpp:128 comment) |
| 4 | Row 4 - delete `slot_admit_fit`'s memory refusal strings + the classifiers that turn them into a BADM ram/solo marker; pin | done (`3b0c401b8`) - neutral line (:19159) + solo marker; serial (:30051), takeover (:30037/:30042), no_room (:22470), BADM (:30300) rewired; device faults still unmarked; closes the takeover latent asymmetry; QE treats ram/solo alike (qfn_engine.py:2698/:2727).  Pinned (Row4MemoryRefusalGone + the host-compile fixture).  Nit N2 (takeover branch unpinned) |
| 5 | Row 6 - delete the `ram`/`vram` finish words of a slot; pin | missing - disclosed, not landed.  Three live sites (:19573 YaRN move, :20251 end_slots_vram, :29315 solo one-shot; base :19591/:20269/:29330); none CPU-testable; a true hold-and-retry needs p3-pause-engine's hold (NOT an ancestor of HEAD, pause_path.hpp absent - verified) + cards.  Manager sequencing call (F1) |
| 6 | Row 7 / item 1 - grep post-condition: no "no VRAM is left"/"no RAM is left" in engines/qfn (history comments dropped); no env read of the deleted names (update config/env_reads_allow.txt) | missing (engine-wide) / partial - env-read clause done (name = 0 in engines/qfn; check_env_ban 3118/2265 unchanged; allowlist correctly untouched - the engine's read was the helper form the ban never saw; saguaro.py's read allowlisted + out of scope).  Grep clause: 16 hits remain in 4 files, all successor-owned (p3-delete-solo-session / p3-delete-qe-refusals, not landed); deleting them here would violate "nothing new".  The post-condition cannot fully hold from this job alone.  Manager scope call (F1) |
| 7 | Item 2 (ref plan) - a pin test, CTX-1 tagged (engine-lines host test or source-independent check) | done - tools/test_delete_engine_refusals.py (6/6 OK, my run; CTX-1 tagged in the docstring + source comments) AND the engine-lines host-compile pin in serve/test_batch_admit_fallback.py (diff reviewed statically) |
| 8 | Same checks (ref plan) - run list (that test + check_env_ban + the stdout lint) + REPORT with the deleted list (file:line on base) and "Rules checked" | done - the three named modules reproduced one at a time (below); REPORT-p3-delete-engine-refusals-2.md carries the deleted list at base line numbers (all 13 re-verified byte-exact) and a Rules-checked section.  Info I3: the coder ran 4 extra CPU serve modules beyond "ONLY" (strengthening) |

Rows 2, 5 (row 6) and 6 (row 7) missing/deferred => FIX-FIRST (the brief's binding rule).  No PLAN-UPDATE or RCA
is named by the plan as binding beyond ref/PLAN-p3-delete-engine-refusals.md (whose F1 and the round-27
ref/REVIEW-RESULT.md it points to are the re-filed rows' source - both re-read) and the arch-next refs it cites
(SPEC-saguaro.md CTX-1/MEM-8, ARCH-saguaro.md 5.4, P3-BREAKDOWN.md; the arch-next files are absent from this
worktree - SPEC verified against the coder's copy at scratch/p3dr2/SPEC-saguaro.md).

## Rules checked

Rules checked: CTX-1, CTX-2, MEM-8 (ref/SPEC-saguaro.md - DECIDED; verified against the worktree copy
scratch/p3dr2/SPEC-saguaro.md:35/:36/:56, since ref/SPEC-saguaro.md is absent here), the ERR set section 7
"Removed" (ref/SPEC-saguaro.md:179/:186-187) and ARCH 5.4 (ref/ARCH-saguaro.md:582) as the report cites them
(the arch-next files are absent from this worktree).  CTX-1 is the row-4 rule (a conversation that cannot fit is
not a valid state; the request waits / is continued solo, never failed for memory) - the neutral line + solo
marker delivers it and the QE's ram/solo equivalence keeps the request answered (verified).  CTX-2 is untouched
(the length/ContextTooLong path is not a memory path; row 4/6 sites are memory only).  MEM-8 is rows 1/2 (the
budget comes from the plan - the compiled 1024; the staging ring stays sized by give_floor).  Nothing weakened:
no test changed from answered to refused, no assertion dropped without a replacement pin (the one obsolete
giveway pin is repurposed to pin the deletion, grow-path F3's pattern - verified stronger, not weaker: it now
asserts the refusal's absence AND the neutral line's presence), and the admission host-compile pin is
strengthened (it runs the single neutral classification and checks the device shapes still carry no marker).

## The plan's run list, reproduced one at a time (CPU only; logs scratch/)

* **tools/test_delete_engine_refusals.py** (`python3 -m unittest tools.test_delete_engine_refusals -v`): **6/6
  OK**, rc 0, no skips (my run) - row 1's env-read + bare-name pins, row 2's staging-ring invariant, row 3's
  give_tail, row 4's classifier/BADM/neutral-line pins.  This is item 2's CTX-1 pin.
* **tools/check_env_ban.py**: **rc 0 - "3118 reads, all in the allowlist (2265 pairs)"** (my run), identical to
  the report's figure and unchanged by the job (the engine's helper-form read was never visible to it).
* **tools/lint/stdout_lint.py**: **rc 0, 7 failures** (my run) - ALL pre-existing on base `f92329d0b`: the
  `--plan` JSON fputs-to-stdout at generate.cpp:4214/4216 (outside the diff's hunks - the nearest are :296 and
  :7718) and six sibling P3 test files (load_plan_test.cpp:153, conv_chunks_test.cpp:359,
  evict_conversations_test.cpp:23/219, evict_ple_cache_test.cpp:251, overrides_test.cpp:134,
  slot_binding_test.cpp:162 - none in the diff).  This job adds none: every new line is `protocol_printf` (the
  protocol writer) or `fprintf(stderr, ...)`; no allowlist entry added (correct - "nothing new").

The four serve modules the coder additionally ran (test_batch_admit_fallback, test_paul_kv_giveway,
test_qfn_vram_finish, test_vram_refusal) are not plan-named run modules, so I did not run them (the run
instruction is "Run ONLY the test modules the plan names"); their diffs were reviewed statically and the report's
pass counts (14 / 4 / 10 OK) are taken as reported.

## GPU work owed to the manager (never run here - the cards serve other work)

* **The engine build/link** on a card rig (unproven - I2, carried from grow-path), now including row 4's rewired
  admission path.  The plan does not name a build and the worktree's containment rule forbids the out-of-worktree
  toolchain paths a CUDA/HIP build or the HIP syntax check would need; the host-compile fixture + the static
  compile-safety checks are the only CPU evidence for the changed region.
* **CB2 for row 4**: a table-exhausted slot holding with `BWAIT <slot> memory` and continuing `solo` on a real
  card - the request answered, never failed for memory - and the takeover-branch VRAM refusal now marking `solo`
  (the latent asymmetry this row closed; N2 notes it is unpinned).
* **Row 6**, sequenced behind p3-pause-engine's hold mechanism and verified on cards (the three finish-word
  sites; F1 names what each needs).
* **The blocked remainder** (row 7): the solo-ERR paths with `p3-delete-solo-session`, the expert-cache stderr and
  the comments that document them with `p3-delete-qe-refusals`, at which point item 1's grep post-condition
  closes engine-wide.
* **M1**: the manager's call whether to align saguaro.py's setup-time budget check with the engine's compiled
  default (or document the split as intended).

## Review conformance (run-brief)

Read-only: no code edited; REVIEW-RESULT.md and BLOCKED.md the only files written (named-path add when committed,
never `git add -A`).  Relative paths only; no `cd`/`cd ..`, no `git stash`, no `pkill`/`pgrep -f`; temp files and
command output under `scratch/` (gitignored).  Ran only the plan's named CPU modules, one at a time; no GPU, no
CUDA/HIP test binary, no engine started, no `nvidia-smi`.  Did not run the HIP syntax check or a CUDA build: no
plan names them, the diff touches no HIP/CUDA source, and the worktree containment rule forbids the
out-of-worktree `/data/llm/toolchains/...` paths they would need (I2).  Did not edit serve/qfn_engine.py (untouched)
or any generated file (0-line in the diff - verified).  No sub-agents.  No questions asked.  No Co-Authored-By /
Claude-Session / Assisted-by lines (the three commits scanned - none).  `tools/review_lint.py` on this file: OK
(verdict line first, Plan conformance table with every numbered item, Rules checked line present).