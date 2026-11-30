# Fix report - REVIEW-RESULT.md (round 1) against the F1 conversation-priority branch (ADDENDUM 4)

The round-1 review: one FIX-FIRST finding, two lows and two wording nits. All five addressed, one commit each
(`e9dff6f70`, `304fa8008`, `baad1054b`, `946690009`, `2104c6543`); the info item needs nothing and says so below.
`serve/qfn_engine.py` and `engines/qfn/serve/server.py` untouched and nothing owed to
`tools/saguaro/extract_qfn_engine.py`, per the review's own check that `serve/server.py` is not its source.

## Finding 1 (FIX-FIRST) - the priority popover is clipped by its own cell, the control cannot be used - fixed (e9dff6f70)

`serve/web/monitor.css`, the review's one-line fix: `.t-conv td:first-child { overflow: visible; }`. The P cell's
only content is the control - no text, nothing the ellipsis rule was there to hide - so letting that one td
overflow keeps every fixed-geometry rule the review listed: `table-layout: fixed` with the `<colgroup>` still
gives the column its 28px and the row its 40px, every other cell keeps `.t td`'s `overflow:hidden`, and the
absolute `.pctl__opts` (containing block `.pctl`) now has no clipping ancestor between it and its block, so it
paints and takes pointer events. The two verifications the review asked for: the `prio__set` dot
(`top:-1px/right:-2px`) sits inside the cell's padding box - the badge's right edge is at 20px of 28px, the
dot's at 22px - so it painted before and paints now, unchanged; and `.twrap.is-all` is a scroll container whose
clip is its own box, while the choices open right from the first column into the table's 820px `min-width`,
never out of that box (a row at the bottom of the 560px scrollport clips its popover the way any dropdown in a
scroll area does - the review's "clips only outside the scroll box"). The css note that had the clipping rule
backwards ("no cell's overflow clips the choices (a descendant keeps the hover)") now states what happens;
`REPORT-f1-conv-priority.md`'s repeat of that claim follows the fix in the same commit.

No test reads the stylesheet and the page-logic renders pin DOM strings without layout - the review's own
explanation for why 98/98 missed this - so there was nothing to pin and the dashboard suite passes unchanged
(98, node helper PASS).

## Finding 2 (LOW) - the displayed level cannot be pinned - the pin fixed, the clear left out on purpose (304fa8008)

`serve/web/monitor.js`: `pick()` dropped the `if (lvl !== p)` guard and always POSTs. The review left both
halves to the fixer "consciously", so, consciously: **pin** - tapping the letter the row already shows is
exactly "make this level the conversation's own", and since `p` is the shown level (a live row's running turn's
own without an override) the no-op meant that was impossible; the POST now sets the override, the set-here dot
appears and the level sticks past the turn. **Clear** - not added: the plan's body is exactly
`{"priority": "high"|"normal"|"low"}`, un-setting is an API change the plan did not ask for (a fourth name or a
null would move the 400 contract its tests pin), and setting the level the conversation's requests already use
gets the same run-level with the dot on. Both halves written into the report's Decisions next to the key-gate
bullet; the page-logic tests render the control and never click it, so nothing pinned the no-op and 98/98 stands
(verified after the change, node helper PASS).

## Finding 3 (LOW) - an older queued turn never takes the override - fixed, with a test (baad1054b)

`serve/server.py`: `set_conv_priority` updates the decision level (`stat.prio`, plus the display name) of
every turn the row carries, not just `c.stat` - `for st in list(self.waiting) + list(self.running): if st.conv
is c` under `status_lock`, which is exactly the live turns (a stat enters `waiting` in the same locked block
`_conv_open` names it on the row and leaves it for `running` at its turn's start, likewise under the lock). What
was wrong: `_conv_open` hands `c.stat` to the newest request while an older one still queues, that turn decides
at its own `stat.prio`, so it was never told and ran its whole turn at its request's level - the "moves at its
first pause point" the report claimed only held for whoever was `c.stat`. What deliberately does NOT move:
`stat.fifo_prio` and any queue entry - a runner keeps regrading its own held grant at its own tick/pause point
(`regrade_held`), so the (level, thread) pairing, the `_yields` counting and the release-level logic stay
untouched; the new turn's first tick regrades and everything balances.

Test: `ConversationPriority.test_every_turn_of_the_row_takes_the_level_not_just_its_newest` - turn 1 of a row
completes (its prompt parks with the row), then a blocker holds the engine while the row's two next turns
(prefix-continuing message lists) queue behind it; the test pins the shape of the finding (the older queued
stat is not `c.stat` - the newer is, checked by prompt length and identity under the lock), sets the row high,
and pins: both stats' `prio`/`priority` at high, both `fifo_prio` still at the claimed level, then both turns
run out with `_held == []`, `_yields == 0`, FIFO free. It fails on the pre-fix file - run against a
`scratch/` copy of HEAD's `server.py`: `[(1, 'normal'), (2, 'high')] != [(2, 'high'), (2, 'high')]`, the older
stat left behind - and passes on the fixed one.

Same commit, one test-hygiene fix the full-module run caught: the forward-race test started `b` outside its
`redirect_stdout`, and under load A's step-aside tick printed `a low answer paused` between `b.start()` and the
`with` - the line landed on real stdout and the assertion lost it (old flake of that pattern, not new code:
the same test passes alone, before and after). `b.start()` moved inside the capture; the full module then ran
green twice.

## Finding 4 (NIT) - "anymore" for ids never known - fixed (946690009)

`serve/server.py`: the route's 404 message is now `no conversation {cid} in the cache` - the cache holds it now
or it does not, which is the whole truth the route has either way; splitting never-known from gone-from-cache
would need the server to remember ids it has forgotten, for a message nobody parses. The test pins the id in
the message, not the wording, and `ConversationPriorityApi` passes.

## Finding 5 (NIT) - the stray leading spaces in docs/SETTINGS.md - fixed (2104c6543)

The docs commit shifted the three untouched lines of the previous paragraph by one leading space and put the
same space on every line of its new paragraph. All of it un-shifted: the three lines are byte-for-byte the base
again (diff against `8ae1a5df3` over the file is pure addition now), and the paragraph opens at column 0 like
every other bold paragraph in the file. No rendering change - the review is right that it was pure churn, which
is why it ends as no churn.

## Finding 6 (INFO) - the key-gate reading - no change

The review notes it and does not dispute it: 401 only when the server has a key, no gate when it has none,
matching every other POST. Nothing to fix; it stays documented in the report's Decisions.

## Tests run (the plan's modules, one at a time, at the tip `2104c6543`)

`serve.test_priority` 87 OK (86 + the new race; once red mid-round from the capture flake above, green after),
`serve.test_server` 188 OK, `serve.test_dashboard` 98 OK (after the css fix and again at the tip),
`node tools/test_helper_dashboard.mjs .` PASS. `REPORT-f1-conv-priority.md` follows each fix: the clip claim,
the pick's always-post, the every-turn set and its queue bullet, and the 87. Scratch material (pre/post server
copies, run logs) lives under `scratch/` and is not part of the diff.
