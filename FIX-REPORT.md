# FIX-REPORT — ui-drafts-kept2 (fixing REVIEW-RESULT.md's findings)

Run 12-07, unattended, on top of 082a426e7. No GPU was run (no engine, no CUDA/HIP binary, no nvidia-smi load):
the C++ change was compile-checked host-side and the two test modules the plan names were run CPU-only. Every
number below is from the worktree; line references are post-fix unless marked "then" (review's line numbers).

## HIGH 1 — "Piped MTP group drafts never reach the slot's counters" → no code change needed: it does not reproduce

The finding cites the piped MTP group paths as generate.cpp:25369-25370 and :25868 (then). Those lines are not the
piped group paths — they are the SOLO decode loops' STAT feeds, and the review swapped them with the real ones:

- Both cited sites sit inside `if (o.batch == 0)` blocks (now generate.cpp:25391 and :25890). The code's own
  comments say so: "the pipelined solo loop is a solo decode path too" (P125s) and "Solo only: a batch engine
  drives those counters from batch_step, so leaving o.batch > 0 alone keeps the two paths from mixing." They never
  execute in a batch, and a solo request has no BSlot at all — its drafts ride on its DONE line
  (generate.cpp:26265, fields `draft_accepted`/`draft_offered`), which is the solo path's per-answer report.
- Piped MTP itself requires batch mode: generate.cpp:6524 `const bool piped_mtp = piped_mtp_env && batch_mtp &&
  o.batch > 0 && o.batch_groups > 1 && !stages.empty();`.
- The real piped-group verdict path is `pm_verdict` (generate.cpp:16925), called from `pump` when a group's last
  stage lands (generate.cpp:17243+). It updates BOTH the slot's counters and the STAT totals, per window and per
  slot (generate.cpp:16952-16953): `bs[b].draft_off += L.n[t] - 1; bs[b].draft_acc += keep[b] - 1;` beside
  `bstat_off/bstat_acc` — under the comment "the slot's own MTP figures (its BDONE carries them)". A slot whose
  answer was drafted by a piped MTP group therefore reports those drafts on its BDONE (bdone_stats,
  generate.cpp:14847, reads `sl.draft_acc`/`sl.draft_off`), and the new completion line (finding 2) prints them.
- The review attributes :16933-16936 (then) to "lookup windows"; those lines ARE pm_verdict's. Batch mode has no
  lookup/suffix windows: the SuffixDrafter/DraftPolicy in the request scope (generate.cpp:14578-14579) serve the
  main loop's own decode, which in batch mode runs only for a request no slot writes (a solo request, or one whose
  admission did not take — `cont` false at generate.cpp:26282); such an answer's drafts go on its DONE line and no
  slot counter applies, because no slot drafted it.
- The per-slot batch MTP path (batch_step, generate.cpp:16484-16485) updates the slot counters — the review agrees
  (it cites :16468-16471 then for exactly that).

So every path that drafts on a slot's behalf (batch_step's windows, pm_verdict's piped groups) already adds to the
SLOT's counters, and the paths that only touch the STAT totals are solo-only, where no slot exists. The gap the
finding describes is a line-reference mix-up, not a code gap; nothing was changed. (The plan's own parenthetical
"piped MTP groups ~25364/25863" carries the same mix-up.)

## HIGH 2 — "No per-answer completion line for batch slots" → fixed (commit f52720432)

- Added `bdone_say` (generate.cpp:14866), beside `bdone_stats`, and called it at ALL 11 BDONE emission sites:
  batch_step's stop/length/cancel (:16522), nonfinite (:16502) and no-VRAM-window (:16435); pm_verdict's
  stop/length/cancel (:17014), nonfinite (:16991); pump's non-piped group stop/length/cancel (:17294), nonfinite
  (:17272); the fast lane's finish (:16915); end_slots_vram (:17196); the elastic slot's end (:16070); the YARN
  elastic end (:16313).
- The line: `saguaro batch: slot %d's answer done (%s): %lld generated in %.1f ms (%.1f tok/s), drafts accepted %lld
  of %lld` — the plan's four items (generated tokens, decode ms, tok/s, drafts accepted A of O) taken from the
  slot's own counters and the same decode ms its BDONE prints, so a log can compare drafting before/after a change.
- Gated on `produced > 0` ("for batch slots with generated tokens"): a slot that generated no token has no decode
  and no drafts to compare; its BDONE still goes out unchanged.
- The BDONE line itself is byte-identical (the driver parses it — serve/qfn_engine.py:1901-1911 reads the
  drafts tail); the change is logging only, so no token behaviour changed (the plan's constraint). One existing
  printf was refactored to reuse a `fin` variable (generate.cpp:16068-16070) with identical output.
- Compile check (no GPU run): `g++ -c -std=c++20 -Iengines/qfn/include -I/usr/local/cuda/include` of the changed
  translation unit exits 0; with `-Wall -Wformat` the only two warnings are pre-existing in the base
  (generate.cpp:10948 `p2p_ok`, :17559 `w` — both present at ec20e9978). A full device build/link is left to the
  manager's rig (the CUDA kernels' device compile is untouched by this change).

## HIGH 3 — "The moved-turn serve line still says 'drafts accepted 0 of 0'" → fixed by the completion line; the admission line's wording stays (pinned)

- The plan's requirement is "the serve line written when a batch slot finishes its answer carries 'drafts accepted
  A of O'". That line now exists: when a moved turn's slot finishes, `bdone_say` writes the answer's real A of O
  (finding 2). The logs no longer depend on the early line for the answer's drafting.
- The admission-time line (moved_txt, generate.cpp:26517) keeps its exact wording on purpose:
  - The driver's ENGINE_REQUEST regex (serve/qfn_engine.py:415-420) matches " (the first token only: batch slot
    %d writes the rest)" and captures `moved`, which the supervisor/tray line re-states (serve/qfn_engine.py:619).
    Rewording the engine's text would silently drop that figure.
  - serve/test_server.py:4381-4382 pins the line's current shape ("... (the first token only: batch slot 3 writes
    the rest), drafts accepted 0 of 0, 1 checkpoints").
  - Its draft figures are scoped by its own marker — "the first token only": they are the first window's figures
    (0 of 0 when that window was merged), not the answer's; the answer's figures are now on the completion line.
- Considered and NOT done (flagging for the manager): seeding the slot's counters with the first window's
  `draft_accepted`/`draft_offered` at the moved-turn admission (generate.cpp:26299-26317). It is not among the
  plan's enumerated paths (piped MTP groups, lookup windows, per-slot batch MTP), and it would change the BDONE
  tail's meaning — the driver's per-request `drafts_accepted`/`drafts_offered` (serve/qfn_engine.py:1906-1909),
  which feed the Monitor's idle tile — beyond what the findings ask. Today the log carries both legs: the
  admission line (first window) and the completion line (the slot's windows).

## HIGH 4 — "The report contradicts the plan without flagging it" → fixed (commit 95d89f6f4)

- REPORT-ui-drafts-kept2.md line 4's "Engine C++ is untouched" is now scoped ("covered only the three steps this
  run carried out"), and an addendum at the end discloses the plan's ADDED section: that the run missed it and did
  not flag it, what closes it (this run's commits), and the finding-1 verification above.

## NIT 5 — misleading comment in serve/qfn_engine.py → fixed (commit 05014719c)

- serve/qfn_engine.py:1529-1530 said "the sums survive a new process". They do not: `stat_run` lives on the
  StrataEngine instance; `restart()` re-runs `self.__init__` on the same instance (serve/qfn_engine.py:1463) and
  never clears `stat_run` (its only assignment is :1531), so the totals survive an engine-subprocess restart but a
  new server process starts fresh. The comment now says exactly that (the report's "kept across an engine restart"
  phrasing was the accurate one, per the review).
- Note on the instructed workflow: serve/qfn_engine.py was edited directly because the generator path in the
  instructions no longer exists — `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py` were deleted in
  3b064de7d (verified absent; the review's "Verified clean" section confirms direct editing is correct here).

## NIT 6 — tooltip disagrees with the idle fallback figure → fixed (commit 287bcc186)

- serve/web/monitor.js:210: the tooltip said "else the last answer's", while serve/web/server.js:330-332 falls
  back to the engine's running totals when the last answer offered 0. It now reads "else the last answer's - or,
  when that answer offered none, the engine's totals since it started", matching the behaviour (and the report's
  Open question 2 disclosure). The string is not asserted by the plan's test modules (checked); test_dashboard
  re-run after the change: 102 OK.

## NIT 7 — report committed against the plan's rule → no code action; the manager decides

- PLAN-ui-drafts-kept2.md:8 says "never commit REPORT/PLAN files", yet 082a426e7 committed REPORT-ui-drafts-kept2.md
  on the operator's instruction (disclosed in the report's Open question 3). PLAN-ui-drafts-kept2.md stays
  uncommitted (excluded via .git/info/exclude). This run followed the same operator instruction: the report's
  addendum (95d89f6f4) and this FIX-REPORT.md are committed. FIX-REPORT.md matches a .git/info/exclude rule for
  this file name, so it goes in with `git add -f` — this run's instructions name it explicitly. Which rule stands
  is the manager's call; nothing here rewrites history.

## Tests run (only the modules the plan names, one at a time, CPU-only, venv python)

- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_qfn_batch_stats -v` — 9 tests, OK (after the
  qfn_engine.py comment change).
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_dashboard -v` — 102 tests, OK (after the monitor.js
  tooltip change).
- The C++ change was not run anywhere (no engine, no GPU); see the compile check under HIGH 2.

## GPU tests left to the manager (none run here; no GPU was used)

1. End-to-end tile check (the original report's): start the server with the QFN engine in a batch window with
   piped MTP, watch the Monitor tile through a long answer — it should hold the cumulative % through the
   zero-draft seconds instead of flashing to "-".
2. The new completion line: with SAGUARO_PIPED_MTP on, run batch answers to completion and grep the log for
   "answer done" — each slot's line should carry its generated tokens, decode ms, tok/s and "drafts accepted A of
   O" equal to its BDONE tail's last two fields; a turn moved into a slot shows the slot leg's figures there, with
   the first window's on the admission line above it.
3. Token parity (the plan's constraint): the change is logging-only, but confirm on the rig that a fixed prompt's
   BT token stream and BDONE line are unchanged against a pre-fix build (the BDONE format is untouched by design).
4. If convenient, the abnormal ends: a slot ending `vram`/`ram`/elastic `length` or `nonfinite` after generating
   tokens should carry the line too (all 11 BDONE sites call it).

## Commits this run

- f52720432 qfn: a batch slot's answer done - one completion line per answer with its drafts (ui-drafts-kept2)
- 05014719c qfn: the stat_run comment says what it is - an engine restart keeps it, a new process does not (ui-drafts-kept2)
- 287bcc186 Monitor: the Speculation tooltip says what the idle figure can be - the last answer's, or the engine's totals when it offered none (ui-drafts-kept2)
- 95d89f6f4 ui-drafts-kept2: the report's addendum - the plan's ADDED section, what it found, what closes it
- (next) FIX-REPORT.md (this file)