# G9 (saguaro-ik2 PAUSE wire + the reconciled keep) - MERGE-WITH-NITS

Review of `git diff 6c5f6e691a386bf6adee24d51ac565a20d28bb52..HEAD` against PLAN-g9-ik2-pause.md /
REPORT-g9-ik2-pause.md / FIX-REPORT.md (318a47cf6). The branch's own work is 1f8387a47 (engine wire + test_server
docstring), 2ace9a177 (driver test), 1a6f2e041 (report) and the dev merge 49c26989b + FIX-REPORT 318a47cf6; the rest
of the range is dev's (saguaro/qfn-first) already-reviewed content riding the merge. Verdict: **MERGE-WITH-NITS** -
the PAUSE wire and the one-mechanism reconciliation are correct and the OFF paths are untouched; what is owed is
comment/citation upkeep, and one keep-off gate the merge review should put on the card list. No code fix blocks the
merge.

## What was verified, with the file:line

- **The reconcile is faithful (FIX-FIRST 1 of the last round - closed).** One `read_pos` (int, 0 = nothing read) is
  caught at the two g_cancel checks only (src/ik2/ik2_main.cu:11403, :11424), p0 there is the end of the last
  completed pass; the keep branch (:11474-11495) is P125l's shape for BOTH words (gate `keep_n > 0 && read_pos > 0
  && (!drafter || draft_snap)`, reuse of the segment's snapshot standing at read_pos else one taken like
  park_active's, `last.clear()`, `read_kept`); the keep-off / nothing-read case takes the old rewind for both words
  alike (:11496-11518) - G9's paused-before-the-first-pass reset is gone as the FIX-REPORT says. READY's solo
  keepread gate (:10602-10603) is the same predicate as the keep's, both through `draft_snap_on()` (:7573, :11380).
  `git log --cc 49c26989b` shows only serve/test_priority.py and src/ik2/ik2_main.cu hand-resolved - exactly the
  three documented conflict sites.
- **Solo keep state consistency.** No stale snapshot can stand above read_pos at the keep: the join legs null
  `sn.pos > sp` before the read (:11355-11356) and a new conversation resets the ring (:10296), so the snap reused
  at read_pos is this read's p_ms snap (:11445-11451) or the restored join snap; `have` (:11484) therefore reuses
  only current state. kv_live() counts hist and the snaps (:10290-10294), so the cancelled read's
  `kv_give_back(kv_live())` (:11527) keeps exactly the chunks covering read_pos (the resume continues at L =
  read_pos without a rollback: :11337-11338).
- **Multi (the audit's "a multi read runs to its end" - now closed).** take()'s PAUSE (:10876-10892) requires a rid
  (GLM's rule) and ends a queued one as STOP does; a paused reader keeps ids[0,p0)/sig and a snapshot at p0 under
  bind_slot, clearing S.last - the prompt_done shape (:10796-10808) - so admit() (:10828-10851) continues it at p0
  or restores the snap; the slot is released by done_line (:10787-10794); p0 == 0 slot_resets (:10996-11001). A
  PAUSE for a rid can only arrive after take() has admitted it, and the cancel branch (:10979) runs before the
  next pass, so p0 is a finished boundary.
- **Mid-answer pause.** The decode stops at a step top and DONEs `cancel` with hist live at the token reached
  (:11737-11742); the server's `pausing` bookkeeping accepts exactly that finish (serve/server.py:6322-6324); the
  paused note is gated on the same string (:11749-11753). `keep` is accepted on both paths with the same cut
  (parsed :10633, ignored :10881) - the prompt-end snapshot stands for it, the report's open Q 2.
- **The wire matches the driver.** server.py pause() writes `PAUSE`/`PAUSE keep` solo and `PAUSE <rid>[ keep]`
  multi (serve/server.py:2553-2566); the engine reads exactly those (ik2_main.cu:10631-10638, :10876-10892).
  READY: solo `READY <ctx> stop pause[ keepread]`, multi `READY <ctx> stop pause multi=<n>` (:10601-10603); the
  legacy `@READY ctx` line keeps its words (:10605). The driver parses the words (:1590-1610) and gates the fair
  slice / R122 / fair-read cuts on them (:6231-6236, :6253-6268, :6298-6318).
- **OFF paths unchanged.** The branch's own commits touch only src/ik2/ik2_main.cu, serve/test_priority.py,
  serve/test_server.py (a docstring) and the reports - no serve/server.py, no other engine. With no PAUSE line
  g_pause stays 0 (cleared per request at :11201-11203, armed only under `busy` like STOP :10618-10637), every new
  branch is gated on it, and STOP / answers / ERR / drafting / CLI / legacy-@ run the same code as the base.
- **Locks / threads / stdout.** No new mutex and no nested acquire anywhere in the new code: the stdin thread never
  prints (solo PAUSE only sets the sig_atomic_t flags; multi PAUSE is handled by take() on the loop thread, with
  in_m released before it, :10939-10947); all new protocol output (PP/DONE/NOTE) stays on the request thread with
  its fflush; the new engine log lines are stderr-only.
- **Generated file.** No G9 commit touches serve/qfn_engine.py, and re-running the extractor to scratch reproduces
  the in-tree file byte-for-byte from engines/qfn/serve/server.py (`diff` clean) - generated-only discipline holds
  across the whole range.
- **Paths / secrets.** None in the branch's commits. The /data, /home, /opt strings elsewhere in the range are
  dev-merged doc/testdata samples (engines/qfn/metal/src/resource_path.h, serve/testdata/load-qfn.log), not
  secrets.
- **Tests re-run here, one at a time:** `serve.test_priority` 86 ok; `serve.test_server` 197 ok;
  `ik2_plan_test` ok (the scratch/build-g9-merge tree is current - `ninja: no work to do`). The Python tests
  genuinely exercise the changed contract: test_priority.py:1411-1418 pins the exact READY printf strings in
  ik2_main.cu / mm3_main.cpp / hy4_main.cpp (the merge re-pin is the only behavioural change vs dev's file), and
  :1442-1460 drives `stop pause` / `stop pause multi=4` through the real READY parser (can_pause +
  keeps_stopped_read + multi), the no-word case still gets nothing.

## Findings by severity

- **MEDIUM (pre-existing, card-visible; not a G9 regression - no code owed in this merge):** the driver derives
  `keeps_stopped_read` from the `pause` word alone (serve/server.py:1596-1597). saguaro-ik2's solo READY now always
  says `pause` while its `keepread` word is gated (ik2_main.cu:10602-10603), so with the keep OFF
  (SAGUARO_IK2_KEEP=0, KV-streaming, KV-Q4, or drafter without SAGUARO_IK2_DRAFT_SNAP) a LOW prompt read is still
  cut at a chunk boundary by R122 (serve/server.py:6253-6264) and the engine rewinds it (ik2_main.cu:11496-11518):
  the read is lost while the server's promise line expects a keep. Dev's name fallback
  (serve/server.py:1647, :1651-1652) produced the identical loss before G9, so behaviour is unchanged - but the
  engine's honest keepread gate cannot be *un-said* under the word rule, and a card run with the keep off will show
  "the low prompt read continued: 0 ... reused". Say the word if the rule should become "a word present and absent
  decides" (the G2 open question family); meanwhile REPORT §5.6's no-pause card row should gain the keep-off
  case.
- **NIT - stale comment:** serve/server.py:1651-1656 still says an ik2 multi gets no keep and "its reads run to
  their end" - G9's `pause` word gives multi can_pause (server.py:1594, :1597) and its PAUSE keeps a reader's rows
  (ik2_main.cu:10981-10995), so multi reads pause now; the comment's ik2_main.cu:10187-10188 / :10860-10863 /
  :10913-10930 / :10516-10525 cites also drifted on this merged file (now :10602, :11402/:11423, :11474,
  :10966-11001).
- **NIT - stale report cites:** REPORT-g9-ik2-pause.md §1/§3 still carry pre-merge line numbers (READY
  "10574-10575" is :10601-10603; the stdin PAUSE case "10600-10607" is :10622-10638; take() "10845-10862" is
  :10876-10892; the cancelled-read branch "11396-11446" is :11455-11531; the pause note "11659-11668" is
  :11744-11753; can_pause "server.py:1519" is :1594). The FIX-REPORT re-verified the behaviour but did not
  re-anchor the report's cites.
- **NIT - stale test comment:** serve/test_priority.py:1444-1445 attributes the pause-carries-the-keep rule to
  "server.py:1522"; the rule is serve/server.py:1596-1597.
- **NIT - log parity:** a paused --parallel *writer* ends silently (ik2_main.cu:11036-11039) while solo logs
  `ik2: paused at N tokens ...` (:11749-11753) and a paused multi *reader* logs at :10993/:10999; §5.4's card
  checks only name the reader line, but one writer-side line (or a note in §5) would close the gap.
- **INFO:** `g_pause`/`g_pause_keep` are written by the stdin thread and read by the request loop as
  `volatile std::sig_atomic_t` (ik2_main.cu:1625) - the engine's standing g_cancel pattern (:1617), written in
  keep-pause-cancel order (:10633-10635); the busy-then-clear window (:11196-:11203, a stop/pause landing between
  `busy = true` and the clears is lost for that request) is pre-existing for STOP and unchanged for PAUSE.
- **INFO:** `keep` has no engine-side effect by design (the end-of-prompt snapshot plays GLM's anchored-slot role);
  the report's open Q 2 (protect that snapshot from park/trim for a no-reasoning follow-up) stays the one real
  functional question on a card box.

## Tests / builds run by this review

One module at a time, as the plan names: `python -m unittest serve.test_priority` -> 86 ok;
`python -m unittest serve.test_server` -> 197 ok; `ik2_plan_test` -> ok (fresh ninja check in scratch/build-g9-merge,
no work to do). Generator check: extract_qfn_engine output (redirected into scratch/review-g9/) byte-identical to
serve/qfn_engine.py. No server started, no GPU touched, nothing but this file written.
