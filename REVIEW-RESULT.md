# Review - M5 Monitor: Context and Experts cards (PROPOSAL 6/7, ADDENDUM 6/7) - round 2

**Verdict: FIX-FIRST** - the fix for the last round's finding 6 introduced a page-breaking `TypeError` on the
Hy4-Flash Monitor before its first answer (finding 1, a two-word guard); the six findings of round 1 are all
fixed, and 1, 2, 3 and 6 were re-checked by running the pre-fix code, not by reading the report.

Range `f7339a90..HEAD` (2b24c3b52, 6177e5bf2, 29d7432b0, fd416b5b5, 3432804c2, 87c94899e, 688efe160, 2e9ed3bf2,
e46f48e58, a290fa3e4, b645d9dc3, 5d3790fa2), against `PLAN-m5-monitor-context.md`, `REPORT-m5-monitor-context.md`
and `FIX-REPORT.md`.

## Findings

1. **[FIX] The Experts card throws for Hy4-Flash before its first answer, taking the whole Monitor page with it.**
   `serve/web/monitor.js:500` - `if (t.now && !hasExpertTiers(t, eng)) return null;` dereferences `t` unguarded,
   but `serve/web/monitor.js:498` deliberately lets a page through with **no** `tiers` when the engine is hy4 and
   its INFO said `experts>0` ("shown from the start, before an answer's readings"), and `serve/server.py:5349-5351`
   leaves `tiers` at `null` until the engine prints a STAT line. So `MonitorPage`'s `<${Tiers} t=${m.tiers} .../>`
   (`serve/web/monitor.js:1079`) renders `t === null` → `TypeError: Cannot read properties of null (reading 'now')`
   thrown out of Preact's render (no boundary: `serve/web/app.js:30`). Reproduced in Node over the current file:
   the hy4 pre-STAT page throws and nothing renders, while the same page with one STAT renders the card; the same
   script against `e46f48e58^` renders the card instead of throwing, so this is new in the finding-6 fix (`git blame`
   pins :500 to e46f48e58 - the line it replaced, `eng.engine_kind === "ik2" && t.now...`, short-circuited on the
   engine kind first and so never touched a null `t` for hy4). Every Hy4-Flash start and every restart is in this
   window until the first answer. Fix, in the shape its two neighbours already use: `if (t && t.now && !hasExpertTiers(t, eng))`,
   and put the hy4-before-first-STAT page into `test_tier_advice_never_prints_without_the_experts_card` - no test
   renders the hy4 Experts card today (`serve/test_dashboard.py` and `tools/test_helper_dashboard.mjs` only cover
   ds4/ik2/qfn pages, and every page-logic fixture passes `tiers: {now...}`).
   Same null-safety note for the other consumer: `serve/web/monitor.js:89` is safe (`hasExpertTiers` guards `t`).

2. **[NIT] Dead CSS the rewrite left, and a report line that says it was deleted.** `.tiles`, `.tiles--4`, `.tile`,
   `.tile__sub`, `.tile .spark` (`serve/web/monitor.css:192-196`) now have no producer anywhere in `serve/web/` -
   the old Experts tiles were their only user and `.mtiles`/`.mtile` (`monitor.css:180-185`) replaced them.
   `REPORT-m5-monitor-context.md:63` says those rules "went with the old card", and 688efe160 removed the other
   leftovers (`.lgrid--2`, `.sw--vram/ram/disk`) but not these; only `.tierbar` went. (`sw--free` and `.tiles`-era
   `.spark` are not the same thing: `.sw--free` is still the GPU map's free swatch, and `.mtile .spark` its own rule.)

3. **[NIT] The low-RAM banner reads a floor the engine prints even when it parks nothing.** `memoryPressure`
   (`serve/web/monitor.js:655`) fires on `hardware.ram_total - ram_used < engine.park_free_mib`, but
   `engines/qfn/src/program/generate.cpp:10936` sets `free_bytes` from `SAGUARO_PARK_FREE_MIB` with a 16384 MiB
   default unconditionally and `:10969` prints `park_free_mib` on every serve start, whatever the conversation cache
   is: with `--conversation-cache-mib 0` nothing can ever park, yet the page says "Close other programs: as RAM runs
   short the engine parks more chats and streams more K/V". The rule under it
   (`serve/web/monitor.js:659`) already gates on `context.parked.budget_bytes`, which is the engine's
   `conversations.budget_live()` (`generate.cpp:13380`) and so reads 0 when parking is off - the same gate (or
   `+eng.park_pool`, both on `/metrics`) would keep the first line honest, or a line in the report's open questions.

4. **[NIT] One tooltip sentence spells the same unit two ways.** `serve/web/monitor.js:520-521` builds
   "Full size 96.0 **GB** at the start; 4.25 **GiB** given back to keep RAM free." - both are binary figures
   (`round(gb, 2)` of GiB sums, `serve/server.py:5359`, and `gb()` at `serve/web/lib.js:15` is binary-bytes-over-
   GiB labelled "GB" everywhere else on the card, as `ref/mockup.html` labels it). One of the two, and the ADDENDUM's
   own wording, should win.

## Round 1's findings: all six fixed

1. **Grey legend swatches - fixed (87c94899e), and cross-checked.** Each of the ten classes the two cards actually
   emit as swatches (`c-vram/c-ram/c-parked/c-free/c-reused/c-fresh/c-written/e-vram/e-ram/e-ssd`, collected from
   rendered pages over `ref/metrics-mangonel.json`, the GLM fallback page and a ds4 page) now has a `.sw.<x>` colour
   rule in `serve/web/monitor.css:146-149,177-178` - specificity (0,2,0), which is what has to win, since the base
   `.sw` rule still sits after them (`monitor.css:190`) - and the same compound selectors still colour the bars'
   bare `<i class="c-vram">` segments. `.sw--free` (`monitor.css:191`) stays after `.sw` so the GPU map's free
   swatch is still right. Node cannot see the cascade, so the colour itself remains the one eyeball item, as the
   report says.
2. **ContextCard unpinned - fixed (b645d9dc3), and the test really pins it.**
   `serve/test_dashboard.py:2105` renders the real page over the real payload and slices the card. Run against
   `2b24c3b52^`'s `monitor.js` in a scratch copy of `serve/web`, every one of its `full` pins is false and
   `fullN` is `[0,0,0,0]`; against HEAD all 15 pins hold with `[4,8,1,1]`, and the `context: null` fallback renders
   three cells with no `c-vram` anywhere and no save table.
3. **Unsynchronised sum / truncated-log double count - fixed (a290fa3e4).** `poll` runs wholly under
   `self.lock` (`serve/server.py:1508-1511,1515`) and a shrunken log restarts `gb` with `pos`
   (`serve/server.py:1522-1523`). `scratch/gb-check.py` replays the committed scenario through the current `poll`
   (10.5) and through a copy of the 29d7432b0 `poll` (14.0), so `serve/test_server.py:905-906` fails before and passes
   after. A rotation that leaves the file *bigger* than `pos` still reads across the seam, but a split line cannot
   match the regex, so it can only ever miss a figure, never invent or double one.
4. **Tooltip gated on the cell, one decimal - fixed (2e9ed3bf2)** (`serve/web/monitor.js:520-521`): the sum is named
   whenever `gave > 0`, at the two decimals `/metrics` rounds to. (See finding 4 for the unit spelling.)
5. **Dead leftovers - fixed (688efe160)**: `.lgrid--2` and `.sw--vram/ram/disk` gone, `ago` dropped from
   `serve/web/monitor.js:4` (`agoShort` is what the saves table calls; `API_NAMES`, still imported, is used at
   `:221,251,937,998`), `sysNone`'s stray indent gone (`serve/test_dashboard.py:1989`) and its check made
   tile-specific - `<span class="lbl">VRAM</span>` cannot match the new legend's
   `<span class="lbl"><i class="sw e-vram"></i>VRAM</span>`, so the pin still says what it meant. What 5 missed is
   finding 2 above.
6. **Advice without the card - fixed (e46f48e58), the test catches it.** Run against `e46f48e58^`, the drafts-only
   ik2 page reports `[true, false]` - advice with no card - so
   `serve/test_dashboard.py:2066` fails before and passes after; but the same commit is finding 1.

## Checked and clean

- **Generated file rule**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the range (diff stat,
  9 files), and nothing in it belongs to the extracted closure - `tools/saguaro/extract_qfn_engine.py` takes
  `StrataEngine`/`Vision` out of `engines/qfn/serve/server.py`, while the new reading lives in the shared server's
  `Service`, so no extraction was owed. The attributes it reads exist on both drivers
  (`serve/qfn_engine.py:741,777`, `engines/qfn/serve/server.py:1186,1222`).
- **The line it parses is the line the engine writes**: the regex (`serve/server.py:1499`) matches the fprintf at
  `engines/qfn/src/core/layer.cpp:1023-1026` (whose second literal `serve/test_server.py:911-914` pins from that
   source), and the
  line really does reach the file being tailed - it goes to stderr, which either is the log handle or is copied into
  it a line at a time (`serve/qfn_engine.py:806-809`, `serve/logctx.py:136-144`, flushed per line), which is what
  the "whole lines only" read depends on.
- **Feature OFF byte-identical**: `ram_gaveback_gb` is added only above zero and only when the engine reports STAT
  (`serve/server.py:5351,5356-5359`); an engine without `log_start` makes `poll` return 0.0 before it opens a
  file (`serve/server.py:1516-1517`), pinned by `serve/test_server.py:887,893`. `prometheus()` enumerates fixed
  `PROM_STAT` names off the raw STAT dict (`serve/server.py:5470-5478`), so the new `tiers` key
  cannot reach the exposition format.
- **Locks, threads, stdout**: no new thread, no `print`, one new non-reentrant lock taken only inside `poll`, which
  `metrics()` calls with both `status_lock` blocks already closed (`serve/server.py:5274,5345` vs `:5356`) - nothing
  nests, and nothing else takes that lock. It reads the engine's log file, not a shared pipe, so no stdout line can
  interleave: whole lines only, each byte read once per window, a half line left for the next poll - pinned.
- **The mockup, rule for rule**: `ref/mockup.html:92,181-209,254-283` vs `serve/web/monitor.css:61,137-185,349-357` -
  the `.row2` pair with its 1020px fold, the `.big/.sbar/.lgrid/.lcell/.dl/.t-saves/.mtiles` shapes, the 767px
  `.lgrid` 2x2 with `.lgrid--3` staying three and `.mtiles` tightening, and the free cell's `&nbsp;`. `.mtiles--4`
  and the `data-tone` spark tint (`monitor.css:90-91`, the app's own mechanism) are the two documented
  additions. Every new colour is an existing token, twice-defined where the theme differs; the new generic class
  names (`.big`, `.dl`, `.sbar`, `.lcell`, `.mtile`) collide with nothing in the other six stylesheets and `.u` is
  the existing global unit style, so the mini tiles' `/tok` is styled.
- **Disclosure scoping**: `.card details:not([class])` (`serve/web/monitor.css:157-164`) matches only
  `monitor.js:316`; the other `<details>` in the app all carry a class (`chat-view.js:122,247`,
  `sidebar.js:177`) and the two in `chats.js:687,691` are Markdown export text, never DOM.
- **`memoryPressure`'s numbers against the real payload**, as `gb()` reads them: 86.6 GiB free over the 16 GiB
  floor (the report's "93 GB" is the same 92,953,980,928 bytes in decimal GB), parked 26.1 GiB under its 81.6 GiB
  budget - the real page banners nothing, and the synthetic one lands both warn lines
  (`serve/test_dashboard.py:2023`). "Swapping" honestly cannot be bannered: `/metrics` carries no swap or PSI
  reading - `park_psi` and `park_swap_mib` are configured thresholds
  (`generate.cpp:10938,10940`, `park_lim.psi`/`.swap_bytes` at `:10969`) and `serve/telemetry.py` has no swap
  figure, as the report's open question says. (See finding 3 for the one case where the floor it does have is not
  the engine's rule.)
- **The two figures ADDENDUM 6 contrasts really are two**: the INFO `ram_gb` is the full tier at the start
  (`generate.cpp:13339-13343`, the whole expert layout), the STAT `ram_gb` the current one (`:13996,14002`,
  `stat_tiers(...)`) - so `71.2 / 96.0 GB` is real, and mangonel's equal pair is why that page shows a plain GB.
- **Diff hygiene**: no absolute paths, no secrets, nothing outside the nine files the report lists, and no leftover
  reference anywhere to the classes the branch removed (`ctxbar*`, `tierbar*`, `ctx__chat*`, `ctx__nums/big/pct`,
  `sw--vram/ram/disk`) in `serve/`, `tools/` or `tests/`.
- **Tests run (the plan's modules, one at a time, this checkout)**: `serve.test_server` 188 OK,
  `serve.test_dashboard` 96 OK, `serve.test_new_engines_ui` 38 OK, `serve.test_conversations` 14 OK,
  `serve.test_read_heartbeat` 19 OK, `serve.test_right_now` 7 OK, `tools/test_helper_dashboard.mjs` PASS.
  Round-1 verification scripts live in `scratch/` (gitignored): `gb-check.py`, `ctx-check.mjs`, `adv-check.mjs`,
  `sw-check.mjs`, `hy4-check.mjs`; the pre-fix files they ran against came from `git show`, and no repository file
  was touched.
