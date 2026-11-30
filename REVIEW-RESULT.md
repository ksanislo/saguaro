# Review result - F1 per-conversation priority (diff 8ae1a5d..5245ad6)

**FIX-FIRST** - the server half is correct, tested and OFF-path-clean, but the Monitor's control - the
point of ADDENDUM 4 - cannot be used in a browser: the H/N/L choices are clipped away by the table cell.

## High

1. **The priority popover is clipped by the row's own `<td>`; the control does not work.**
   `.t td` carries `overflow: hidden` (serve/web/monitor.css:278 - the same rule the fixed-table ellipsis
   relies on), and the choices `.pctl__opts` are `position: absolute; left: 100%` (serve/web/monitor.css:309-311)
   with containing block `.pctl` (serve/web/monitor.css:304) **inside** that td. An absolutely positioned
   box is clipped by every overflow:hidden ancestor between it and its containing block - opening to the
   right *out of* the cell is exactly what gets clipped, and clipped content also stops receiving pointer
   events, so hover can never reach the buttons. Geometry: the P column is a fixed 28px
   (serve/web/monitor.js:1068), the cell has 8px side padding and the badge is 18px
   (serve/web/monitor.css:296, right-aligned) - the popover starts at x~20px and the cell's padding box
   ends at 28px, so ~8 of the ~90px pill is visible. The design note "no cell's overflow clips the choices
   (a descendant keeps the hover)" (serve/web/monitor.css:302-303) has it backwards: being a descendant is
   why it is clipped; the hover part only survives if the box is actually painted. REPORT-f1-conv-priority.md:92-95
   repeats the claim. The node page-logic tests pin DOM strings without layout
   (serve/test_dashboard.py:1915, extended pin at serve/test_dashboard.py:1890), so 98/98 does not cover this. One-line fix that keeps every
   fixed-geometry rule: the P cell has no ellipsis content to hide, so `.t-conv td:first-child { overflow:
   visible; }` (verify the dot at top:-1px/right:-2px, monitor.css:307, still paints, and check the
   `.twrap.is-all` scrolled container, monitor.css:292, clips only outside the scroll box, not inside a row).

## Low

2. **The displayed level cannot be pinned from the control.** `pick()` posts only `if (lvl !== p)`
   (serve/web/monitor.js:58), and `p` is the row's *shown* level - a live row shows its running turn's
   level (serve/server.py:5208-5210). So on a row whose turn runs at `normal`, tapping `N` is a no-op: the
   user cannot set the override to the same letter, and there is no way to clear an override (the plan asked
   for neither clear nor equal-letter pin - said so the fixer can decide consciously).

3. **With two turns queued on one conversation, the older turn never takes the override.**
   `set_conv_priority` updates only `c.stat` (serve/server.py:5256-5258), and `_conv_open` moves `c.stat` to
   the newest turn (serve/server.py:5152); an older queued turn's `stat.prio` is never written, so its
   tick/pause re-reads (serve/server.py:6237-6241, 6418-6421) never see the new level and it runs its whole
   turn at its request's own level. Consistent and self-caught, but REPORT-f1-conv-priority.md:136-140's
   "one turn at worst" describes only the running answer's claim, not this older-queued case.

## Info / nits

4. `no conversation {cid} in the cache anymore` (serve/server.py:8749) also answers for ids the server
   never saw - "anymore" reads oddly for 404-on-never-known (the test pins the id, not the wording).
5. docs/SETTINGS.md:280-282 - a stray leading space was added to three untouched lines of the previous
   paragraph (the "trigger is the waiting itself" lines) - no rendering change, pure churn.
6. The key-gate reading (401 only when the server has a key, no gate when it has none -
   serve/server.py:8342-8350, pinned in serve/test_priority.py:2033)
   is a documented decision (REPORT-f1-conv-priority.md:127-129) and matches every other POST here - noted,
   not disputed.

## Checked and found good

- **Correctness of the FIFO move**: the (level, thread) pairing stays true on every interleaving I could
  build - the regrade runs only on the runner's own thread (serve/server.py:578-592), at the tick top
  before `step_aside`/`highest_active` name anyone (serve/server.py:6237-6241 vs 6296/6340), and at the
  pause block before `yield_place` (serve/server.py:6418-6422), so `_unhold(prio)` always finds the entry
  the grant wears; a set landing between claim (`_yields += 1`, serve/server.py:641) and `yield_place`
  still balances `_yields` (serve/server.py:667); `_turn` releases at `stat.fifo_prio`
  (serve/server.py:5971) which tracks the grant's level through resume grants (`wait_turn` grants at the
  place's raw level, serve/server.py:682-693); grant-level vs set-level races (set between run()'s
  override read and `wait_turn`'s grant) self-heal at the first tick. Idle-rule honesty follows from the
  release level (serve/server.py:729-730).
- **Locks**: `status_lock` is a plain `threading.Lock` (serve/server.py:3499); `set_conv_priority` takes only
  it and is called only from the handler thread; `regrade_held` takes only the FIFO's `_cv` and both call
  sites hold nothing (the `status_lock` block at serve/server.py:6408-6416 closes before 6417-6421); no
  path takes `status_lock` under `_cv` or vice versa; no new prints, so no new stdout interleaving.
- **Feature OFF byte-identical**: `Conversation.priority is None` keeps `prio` exactly `request_priority(...)`
  (serve/server.py:6601-6605), `stat.prio == stat.fifo_prio` forever, so no regrade, no release-level
  change; the only OFF-visible deltas are the plan-mandated `/metrics` fields (serve/server.py:5204-5210)
  and the new route (serve/server.py:8735-8752).
- **API**: level checked before the id (400 wording is the request field's, serve/server.py:387), 404 for a
  gone/unknown id, body-less and non-dict bodies 400, CSRF/key handled by the shared door
  (serve/server.py:8703), route placed after the last `/api/conversations/`-free POST check - no route
  shadowing found; row lookup by `str(cid)` matches `Conversation.key` (serve/server.py:3319).
- **Generated file**: `serve/qfn_engine.py` is untouched, and so is its only source
  (`engines/qfn/serve/server.py`; tools/saguaro/extract_qfn_engine.py:13-16 confirms serve/server.py is not
  its source) - nothing to regenerate.
- **Tests really exercise it**: the forward race (serve/test_priority.py `ConversationPriority`) fails
  without the regrade (a HIGH runner never steps aside at the tick top otherwise) and pins both pause-log
  namings plus `_held`/`_yields` balance; the API class drives the route over real HTTP incl. park+expire
  and the key gate. No pinned strings weakened elsewhere in the diff.
- **Ran** (one at a time, plan-named): `serve.test_priority` 86 OK, `serve.test_server` 188 OK,
  `serve.test_dashboard` 98 OK, `node tools/test_helper_dashboard.mjs .` PASS - as the report states.
- No secrets or outside-repo paths in the diff; commits carry no Co-Authored-By/Claude/Assisted-by lines.
