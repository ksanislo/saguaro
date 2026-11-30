# Review result - F1 per-conversation priority (round 2, diff 8ae1a5d..6478f83)

**MERGE-WITH-NITS** - all five round-1 findings are genuinely fixed and verified (clip, pin, every-stat set,
404 wording, docs un-shift); the server half stayed sound; what is left is three cosmetic/UX nits.

## Round-1 findings - verified fixed

1. **The popover clip (was FIX-FIRST) - fixed.** `.t-conv td:first-child { overflow: visible; }`
   (serve/web/monitor.css:308) now outscores `.t td`'s `overflow: hidden` (serve/web/monitor.css:278 -
   specificity 0,2,1 vs 0,1,1), and it is the only ancestor between the absolute `.pctl__opts`
   (serve/web/monitor.css:314-316) and its containing block `.pctl` (serve/web/monitor.css:309) - `tr` and
   `table.t` carry no overflow rule, `.twrap` (serve/web/monitor.css:273) clips only outside its own scroll
   box, and the choices open right into the table's 820px min-width. The fixed geometry stands:
   `table-layout: fixed` + the 28px `<colgroup>` (serve/web/monitor.js:1071-1072) and the 40px row are
   untouched, every other cell keeps the ellipsis rule. The dot (top:-1px/right:-2px,
   serve/web/monitor.css:312-313) sits inside the cell's padding box and paints either way. The css note that
   had the clipping rule backwards now states it correctly (serve/web/monitor.css:302-306).
2. **The shown letter can now be pinned - fixed, and the clear refused consciously.** `pick()` always POSTs
   (serve/web/monitor.js:56-70, the round-1 `lvl !== p` guard is gone); the no-clear decision is argued in
   REPORT-f1-conv-priority.md:142-146 and FIX-REPORT.md - defensible: the plan's body is exactly the three
   names, and picking the level the requests already use runs the conversation there with the dot on.
3. **The set reaches every turn of the row - fixed.** `set_conv_priority` moves `stat.prio`/`stat.priority` of
   every stat of the row in `waiting` + `running` under `status_lock` (serve/server.py:5264-5267), and the
   coverage is real: a stat is in `waiting` from `_conv_open`'s block (serve/server.py:6616), the
   waiting-to-running handover is one `status_lock` block (discard at serve/server.py:6643, add at
   serve/server.py:6657, same `with` at 6641), a paused inter-slice stat stays in `running`, and the removals
   are under the lock too (serve/server.py:7063-7068) - so no live turn hides from the scan. `fifo_prio` and
   foreign queue entries are left to their owner threads, keeping the (level, thread) pairing intact. The new
   race test (serve/test_priority.py:1946) pins the exact shape - the older stat is NOT `c.stat`
   (serve/test_priority.py:1980) - and both claims' levels stay while both decision levels move.
4. **The 404 wording (nit) - fixed.** "no conversation {cid} in the cache" (serve/server.py:8757), the test
   pins the id, not the wording (serve/test_priority.py:2091).
5. **The SETTINGS.md un-shift (nit) - fixed.** The previous paragraph's three lines are byte-for-byte the base
   again (the diff is pure additions), the new paragraph opens at column 0 (docs/SETTINGS.md:284-296).

## Nits

1. **A tap-opened popover never closes on tap-away.** `prioOpen` (serve/web/monitor.js:50) is cleared only by
   re-tapping the same badge (`toggle`, serve/web/monitor.js:55) or by picking (serve/web/monitor.js:57), and
   `.pctl.is-open .pctl__opts` stays `display: inline-flex` (serve/web/monitor.css:317) - tap the badge on
   touch, tap elsewhere on the page, and the choices stay open until the badge itself is tapped again. Hover
   and focus-within close normally; only the tap path lacks an outside-click dismissal. Cosmetic, and a
   second tap does close it.
2. **The open popover paints over the sticky table header.** `.pctl__opts` carries `z-index: 6`
   (serve/web/monitor.css:316) while `.t th` is `position: sticky` with no z-index
   (serve/web/monitor.css:275) - in the `.twrap.is-all` scroll box (serve/web/monitor.css:292), a row scrolled
   under the header with its control still open draws its pill across the header row. Only reachable while
   keeping the control open and scrolling; worth a z-index on the header if anyone touches this again.
3. **Double blank line after the new SETTINGS.md paragraph** (docs/SETTINGS.md:297-298) where the file's
   convention is one - renders the same, pure whitespace.

## Info

- `serve/test_priority.py` has its `if __name__ == "__main__"` block mid-file (serve/test_priority.py:2108,
  with four older test classes after it), so `python -m serve.test_priority` runs 82 tests while
  `python -m unittest serve.test_priority` runs all 87. This placement is pre-existing at the base
  (base line 1869 of 2009), the new classes sit above it and run either way, and the report's counts match
  the `unittest` form - noted, not asked to change.
- The pick's `.then` mutates the row in the last `S.metrics` in place before the next tick confirms it
  (serve/web/monitor.js:63-66) - consistent with "the row shows the server's answer at once", self-healing
  at the next `/metrics`.
- The key-gate reading (401 only when a key is configured) stands as the documented decision it was in
  round 1 (serve/server.py:8712-8714, serve/test_priority.py:2093-2105).

## Checked and found good

- **FIFO correctness of the level move**: the tick-top re-read + `regrade_held` (serve/server.py:6246-6250)
  runs before the `step_aside`/`highest_active` decisions on the same tick, and the pause-point regrade
  (serve/server.py:6427-6430) runs before `yield_place` (serve/server.py:6431), whose `_unhold(prio)`
  (serve/server.py:666) therefore finds the entry the grant wears; `_turn` releases at `stat.fifo_prio`
  (serve/server.py:5980), which is written together with every `regrade_held` and at open
  (serve/server.py:6613), so a release never names a level the held entry does not wear; `regrade_held`
  touches only the calling thread's newest `_held` entry under `_cv` (serve/server.py:578-592), and
  `wait_turn` grants at the entry's raw level (serve/server.py:693), which is where `yield_place` put it -
  the pairs stay true through forward and reverse sets, and the tests pin the balance (`_held == []`,
  `_yields == 0`) in both directions plus the two-turns-on-one-row case.
- **Idle rule**: the release level drives the grace (`priority > PRIORITY_LOW`, serve/server.py:729-730),
  so a LOW answer brought to HIGH starts the grace and a HIGH pushed to LOW does not - as reported.
- **Locks**: `status_lock` is a plain `threading.Lock` (serve/server.py:3499); `set_conv_priority` takes
  only it and nothing it calls takes `_cv`; both `regrade_held` call sites hold no lock (the pause block's
  `status_lock` ends at serve/server.py:6425, before the regrade at 6427); `regrade_held` takes only the
  FIFO's `_cv`. No nested acquire of a non-reentrant lock on any new path.
- **Feature OFF byte-identical**: `stat.prio == stat.fifo_prio == request_priority(...)` from open
  (serve/server.py:6603-6613) whenever no override exists, so the tick-top regrade never fires, releases
  name the original level, and `_sliced`'s re-read computes the old value; the only OFF-visible deltas are
  the plan-mandated `/metrics` fields (serve/server.py:5204-5210) and the new POST route
  (serve/server.py:8744-8761). No new prints, so no new stdout interleaving.
- **API**: level checked before the id (nothing half-happens), body-less / non-dict / non-JSON bodies all
  400, 404 for a never-seen or just-pruned id, the route sits in `do_POST` behind the shared
  `_authorized()`/`_foreign_page()` door (serve/server.py:8712) with the path already query- and
  slash-stripped, no shadowing `startswith("/api/conversations/")` handler before it, and rows can never
  recycle an id (`itertools.count(1)`, serve/server.py:3471), so an override can never leak to a new
  conversation; `_conv_prune` takes the row and the override with it.
- **Generated file**: neither `serve/qfn_engine.py` nor its source `engines/qfn/serve/server.py`
  (tools/saguaro/extract_qfn_engine.py:10) is in the diff - nothing hand-edited, nothing owed to the
  extractor.
- **Tests really exercise it**: the forward race fails without the tick-top regrade (a HIGH-named request
  set low would never step aside), the reverse pins the never-cut + release-at-moved-level, the two-turn
  test pins the older-not-`c.stat` shape, the API class drives the route over real HTTP incl. park, expire,
  400-before-404 and the key gate; the dashboard pins render the control's states and the fixed-table test
  rides set-here and turn-level rows. No pinned string outside the two dashboard tests weakened.
- **Ran** (one at a time, plan-named): `serve.test_priority` 87 OK (unittest form, incl. the 7 new),
  `serve.test_server` 188 OK, `serve.test_dashboard` 98 OK, `node tools/test_helper_dashboard.mjs .` PASS -
  as the report states.
- No secrets, no outside-repo paths in the diff; no commit in 8ae1a5d..HEAD carries a
  Co-Authored-By/Claude-Session/Assisted-by line; the tree is clean at HEAD.
