# S10 review - the desert palette + `monitor` as the attachable dashboard (1.2.5)

MERGE-WITH-NITS

Scope: the brief's range is 963f35bb..HEAD; the S10 work is db836dff1..HEAD (six commits:
65c6d5636, 510d1a6af, 04ca8faa2, afb2e51c7, d22fdec8b, bcd5b72b8). The rest of the range is the
merged chain (S6, the m1-m5+f1 Monitor redesign, P125o/u, docs reshuffle), reviewed on its own
branches and untouched by S10: `git log --name-only db836dff1..HEAD` shows S10 touching only
tools/setup_look.py, tools/setup_dash.py, tools/setup_tui.py, tools/saguaro_top/{main,test_main}.py,
tools/test_setup_{dash,tui}.py, tools/goldens/dashboard-mangonel.txt, saguaro.py (docstring only,
saguaro.py:10039-10051), docs/MONITOR.md, CHANGELOG.md, the report and scratch/dash-*.svg. The
report's fast-forward account matches the history (963f35bb is an ancestor of db836dff1; S10 sits
linearly on top; no chain file is re-touched).

## What was verified (all holds)

- **Palette** (tools/setup_look.py:28-36): every value checked against serve/web/tokens.css:33-60 -
  BG/SURFACE3/LINE/EDGE/INK/INK_SOFT/MUTED/ACCENT/ACCENT2/ACCENT_TEXT/INFO_TEXT/OK/OK_TEXT/WARN/
  DANGER and the Theme surface/panel match exactly; TINT #263024 is the 15% accent-tint over BG
  computed by hand; FAINT #5c524a is MUTED->BG at t~0.55; the gradient stops are the logo's
  (#f59e0b -> #f2643c -> #e8508a, matches serve/web/components.css:37). No hex literals outside
  setup_look.py in the screens (grep); a test pins no-Maya-left and desert-present
  (tools/test_setup_tui.py:407-413). Bars/sparklines go solid accent (setup_look.py:78-81,
  setup_dash.py:198) as the web meters.
- **Content mirrors monitor.js, nothing invented**: the section wording and /metrics fields were
  checked against serve/web/monitor.js (Throughput sub-line templates :147/:199-202, KPI strip
  :216, Now rows/U5 heartbeat :274-280, "Nothing running" :309, convFold :1030-1033, context
  capacity/segments :389-396, totalsStrip :924-953) and against the field names actually present
  in serve/fixtures/metrics-mangonel.json (live.*, conversations[].turn, context.capacity/used/
  parked/free, totals.read_s/decode_s/peak_*, loop_guard.*, tiers.now.draft_acc/draft_off).
  QFN tiers take monitor.js's qfn set (setup_dash.py:54-55).
- **Nothing the screen showed disappeared** (addendum 2): the old speed() items all have homes -
  state words/progress/queued move to Now (setup_dash.py:291-350), Context used/max to the new
  Context card (:400-456), the four KPIs stay (:285-287); serving_card with the dashboard/API URLs
  stays above the boxes and is kept in the attached viewer too (:902-915, pinned by the attach
  test); banners (:673-685), loading box (:688-723), the eight System tiles incl. the VRAM and
  Temperature the web dropped (:589-605), GPU rows + the web All row (:558-576), finish reasons
  (:68-69), keys/quit hints, the engine-log tab and question screens in setup_tui.py untouched.
  The before->after table in the report matches the code.
- **OFF behaviour byte-identical**: plain_run()'s body is byte-for-byte the old run() from
  `state = {` on (compared programmatically); the 36 plain goldens are untouched
  (git diff --name-status shows only the new snapshot added);
  tools/saguaro_top/test_main.py pins `--once` == view.build output
  (:246-255), the plain flags never opening the dashboard, the fallback being exactly one line
  (:257-267), and EntryPoints runs the real `saguaro.py monitor|stats --once/--plain` subprocess
  (exit 1 on a dead port, no escape codes). The dispatch is exactly the plan's
  (main.py:145-161: default dashboard; plain only for --once/--plain/--vt100 + no-Textual).
- **Generated file rule**: serve/qfn_engine.py is untouched across the whole range
  (`git diff 963f35bb..HEAD -- serve/qfn_engine.py` empty), and no S10 commit touches engines/,
  serve/server.py or tools/saguaro/extract_qfn_engine.py.
- **Threads/locks/stdout**: one daemon poll thread (setup_dash.py:781-790) that only assigns
  `self.metrics`/`self.fails` - single writer, UI thread only reads; no locks exist in any changed
  file (no nested acquire possible); setup_dash.py contains no print/stdout writes, so no
  interleaving with Textual; the fallback's single note (main.py:157) is printed on the main
  thread before app.run(). q/ctrl+c quit (setup_dash.py:870).
- **Paths/secrets**: no absolute paths outside the repo, no keys in the diff (the fake server
  test uses key "K"); no secrets.
- **Tests really exercise the change and pass** (run one at a time, the repo's .venv with
  Textual 8.2.8): tools/test_setup_tui.py 24 OK (1 skip, the psutil child check);
  tools/test_setup_dash.py 31 OK - includes the fixture wording tests, the golden snapshot
  (tools/goldens/dashboard-mangonel.txt), the fake-/metrics attach test (numbers load, card URL,
  q quits), the closed-port loading-box test, and test_it_folds_to_80_columns;
  tools/saguaro_top/test_main.py 25 OK, test_caps.py 14 OK, test_graphs.py 15 OK,
  test_render.py 12 OK, test_view.py 19 OK. Matches every number in the report.
- **Screenshots are real**: scratch/dash-before.svg carries the Maya hexes (090a14/8b7cff),
  dash-after.svg the desert ones (1c1714/62bd7c/f2643c); both are Textual/Rich SVG exports.

## Findings

LOW
1. Loop-guard precedence is the reverse of the web: tools/setup_dash.py:665-669 checks
   `tool_repeats` first, then `detected`, while serve/web/monitor.js:951-953 checks `detected`
   first. With both counters non-zero the terminal reads "1 repeated tool call" where the page
   reads "N loops seen" (the fixture, detected=0, cannot tell the difference - the snapshot pins
   only the agreeing case). The web's fourth state, "Loop guard off" (monitor.js:955), has no
   terminal mirror at all.
2. The Conversations idle row shows "–" for TOK/S (tools/setup_dash.py:361-362,377) where the web
   shows the idle row's last-turn speed (monitor.js:1050: `!t ? fmt(c.decode_tok_s,1)`; the
   fixture's #5 carries decode_tok_s). A mirrored figure dropped from the new table - not shown
   before either, but the plan says mirror the web's columns.

NIT
3. Bisectability: 510d1a6af..afb2e51c7 use setup_look.SCREEN_VARS (setup_tui.py/setup_dash.py
   imports and get_css_variables), but it is defined only in the d22fdec8b fixup - at those three
   commits `import setup_tui`/`setup_dash` raises ImportError, so the suite cannot run on them.
   Self-acknowledged in d22fdec8b's message; HEAD is fine.
4. The Now card sorts chats by elapsed desc (tools/setup_dash.py:297) while the web keeps the
   server's order (monitor.js:1014, "chatsModel keeps the order"). A deliberate fixed order, but
   it diverges from the mirror; the row's #id makes it harmless.
5. grad_col splits the three stops 50/50 (tools/setup_look.py:67-70); the web logo gradient puts
   the middle stop at 55% (components.css:37). Cosmetic.
6. `now` is used as a local inside loading() (setup_dash.py:695), shadowing the module's `now()`
   function; harmless today, confusing later.
7. The conversation fold `more = allc[len(shown):]` (setup_dash.py:390) - like the web's
   `all.slice(shown.length)` (monitor.js:1033) - assumes the server lists rows active-first
   (monitor.js:1014 says it does); if that ever breaks, the "N more idle" count is wrong on both
   sides equally. Shared assumption, noted for the record.

INFO
8. --timeout is still accepted but unused on the dashboard path (poll hardcodes timeout=3,
   setup_dash.py:785); docs/MONITOR.md and main.py's help now say it is a plain-frames option,
   so this is documented, and the saguaro.py docstring dropped it from the option list.
9. A never-answered attached server keeps showing the loading box forever; "server down" is only
   banner-flagged once some metrics were seen (setup_dash.py:806-815, :683-684). Report open
   question 4 already names this; /metrics carries no load-state flag to do better without
   inventing one.
10. The attached viewer's card never leaves "ready" (no stopped-state) even if the server dies
    after the first reading - the banner covers the fact; report open question 3 covers the log
    half.

## Notes for the merge

Nothing here blocks: findings 1-2 are wording deltas from monitor.js easy to fold into the next
monitor pass; 3 is history hygiene only. The report's open question 1 (branch sits on dev's
db836dff1 rather than re-based under it) is a merge-strategy call for the manager - the chain's
files are untouched by S10, so a plain merge of this branch into dev carries only the S10 diff
reviewed above.
