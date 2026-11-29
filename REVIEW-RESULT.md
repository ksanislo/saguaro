# Review - M5 Monitor: Context and Experts cards (PROPOSAL 6/7, ADDENDUM 6/7) - round 4

**Verdict: MERGE-WITH-NITS** - round 3's one finding and both nits are fixed and the fixes are exercised (finding 1
by a pre/post render over `69b74f0c5^` vs HEAD, not by the report); one new nit: `.row2` is emitted even when both
cards are null, and the page's flex `gap` then costs a strip of dead space where a card used to be nothing at all.

Range `f7339a90..HEAD` (adds since round 3: 69b74f0c5, 26f2f201f, 2a556279f, 644781185), against
`PLAN-m5-monitor-context.md`, `REPORT-m5-monitor-context.md` and `FIX-REPORT.md`.

## Findings

1. **[NIT] `row2` still costs a gap when neither card renders.** `serve/web/monitor.js:1092` always emits
   `div.row2`; with both `ContextCard` and `Tiers` null the row is an empty 0-height flex child of
   `.mon__page` (`serve/web/monitor.css:5`, `display: flex; flex-direction: column; gap: 20px`), so the page shows
   ~40px of nothing between the Conversations and GPU-map cards where one gap used to be. Reachable while an engine
   starts with `max_context` not yet parsed: `metrics()` always carries `max_context` (`serve/server.py:5337`) but
   the ik2 driver holds 0 until its start line sets it (`serve/server.py:1597,1635`), and a STAT-less engine has no
   tiers - the branch's own drafts-only page (`serve/test_dashboard.py:2155`, engine without `max_context`) renders
   exactly that 0-child row2 (`scratch/r4-check.mjs` over `serve/web`: `row2Cards: 0`). Round 3's nit 2 fixed the
   1-child row; this is its remaining edge. One line closes it: `div.row2` only when a card exists
   (`serve/web/monitor.js:1092`), or `.row2:empty { display: none; }` beside `monitor.css:141`.
   (Cosmetic note on the fix's commit message: the test payload it cites at `test_dashboard:2117/2155` has no
   `max_context` and so shows the 0-child case, not the half-width Context the rule targets; on real pages
   `server.py:5337` guarantees the 1-child case the rule does fix.)

## Round 3's findings: all three fixed

1. **The ik2 "current / full" claim - fixed (69b74f0c5), and the gate is exercised.** `serve/web/monitor.js:519`
   gates the pair on `eng.engine_kind === "qfn"` before `:522-523` build `current / full`, and `:529` prints the
   "Full size … at the start" sentence only while the cell really shows the pair. Ran HEAD's `serve/web` and
   `69b74f0c5^`'s through one render each (`scratch/r4-check.mjs`, copies in `scratch/w-r4/pre|post`, the test's
   exact payload): pre the ik2 cell reads `4.7 / 14.7 GB` with "Full size 14.7 GiB at the start" (and `0 · 0.0 /
   14.7 GB` with every expert in VRAM); post it reads `4.7 GB` / `0.0 GB` with no sentence, while the QFN cell is
   byte-identical across both (`71.2 / 96.0 GB`, "Full size 96.0 GiB at the start; 4.25 GiB given back"). The
   give-back sentence at `:530` stays ungated, as it should: the summed line is QFN's own log
   (`engines/qfn/src/core/layer.cpp:1023-1026`), and `:519`'s comment keeps the safer-gate reasoning from round 3.
   `serve/test_dashboard.py:2079`'s test now renders the ik2 INFO/STAT pair and pins the single figure three ways
   (`:2126-2129`: `["160", "4.7 GB"]`, no "Full size", no `4.7 / 14.7` substring anywhere in the page) - all three
   assertions fail on the pre-fix render reproduced above and pass at HEAD. The gate's premise checks out: the only
   Python-side INFO `ram_gb` producer is `ik2_log_facts` (`serve/server.py:1035`); the `:3990` one is the
   hardware-section figure in a different dict.
2. **The lone card in a `row2` - fixed (26f2f201f, CSS only).** `.row2 > :only-child { grid-column: 1 / -1; }`
   (`serve/web/monitor.css:141`) sits after the base rule (`:137`) and outside the 1020px fold (`:58-62`), so it
   spans both desktop tracks and is a no-op at the fold's single column - the commit's "no duplicate under the
   fold" argument is right. The render shows the dense-model page's row2 carrying exactly one `<section>` (the
   Context card), the case the rule targets; the reverse (lone Experts) spans too, harmlessly. No test can read CSS
   and the commit says so; no other rule or class is involved, and the diff of that commit is the four lines.
3. **The report no longer trails the branch - fixed (2a556279f, 644781185).**
   `REPORT-m5-monitor-context.md:137` now says `serve.test_dashboard` (97) with the "94 plus the three page-logic
   tests" note, and `:103-115` names all four dashboard tests - every named method exists (`:2023,2079,2132,2185`)
   and every count on that row re-ran true here (97 / 188 / 38 / 14 / 19 / 7 / PASS). The ADDENDUM 6 bullet
   (`:70-75`) and the open question (`:163-167`) describe the QFN gate as shipped.

## Checked and clean

- **Nothing else moved since round 3**: `git diff f7339a90..HEAD -- serve/server.py` is byte-identical to
  `git diff f7339a90..f2743f44e -- serve/server.py`, so round 3's lock analysis (`ExpertRamGaveback.lock` taken
  only in `poll` (`serve/server.py:1508,1515), `poll` reached only from `metrics()` outside both `status_lock`
  blocks, one caller at `:8450`), thread/`print` absence and whole-line tailing carry over untouched.
- **Generated file rule**: neither `serve/qfn_engine.py` nor `engines/qfn/serve/server.py` is in the range (the
  ten touched files: two reports, the review, `serve/server.py`, three tests, `serve/web/monitor.{js,css}`, the
  node helper); running `tools/saguaro/extract_qfn_engine.py` here rewrote `serve/qfn_engine.py` byte-identical
  (`git status` clean afterward).
- **Feature OFF**: the new gate is display-side only; no `/metrics` key changed (`tiers.ram_gaveback_gb` still
  written only above zero inside the `if stat:` block, `serve/server.py:5356-5359`), and the QFN render is
  unchanged pre/post as shown above.
- **Hygiene**: the added lines carry no absolute paths, no secrets; all ten files are in-repo; the range touches
  nothing in `engines/`, `src/` or `tools/saguaro/`.

## Tests run (the plan's modules, one at a time, this checkout)

`serve.test_new_engines_ui` 38 OK, `serve.test_dashboard` 97 OK, `serve.test_server` 188 OK,
`serve.test_conversations` 14 OK, `serve.test_read_heartbeat` 19 OK, `serve.test_right_now` 7 OK,
`tools/test_helper_dashboard.mjs` PASS - matching the report's final row. Pre/post verification in `scratch/`
(gitignored): `r4-check.mjs` over `serve/web` and copies of HEAD's and `69b74f0c5^`'s `serve/web` in
`scratch/w-r4/{post,pre}` - RAM-cell text, tooltip sentences and the `row2` child count for the ik2 pair, the
ik2 all-VRAM pair, QFN shrunk, a dense page with Context, and the drafts-only page. Writes `REVIEW-RESULT.md`
only; force-added since `info/exclude` ignores it, as the sibling reviews.
