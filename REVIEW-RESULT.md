# Review - M5 Monitor: Context and Experts cards (PROPOSAL 6/7, ADDENDUM 6/7) - round 3

**Verdict: FIX-FIRST** - one finding: the Experts RAM cell's new "current / full" (ADDENDUM 6) prints a shrink that
never happened on every Inkling 2 page with a partial expert cache, because for that engine the INFO `ram_gb` and the
STAT `ram_gb` the cell puts side by side are two different quantities (`serve/web/monitor.js:514-517`). Round 2's four
findings are all fixed, and 1, 3 and 4 were re-checked by running the pre-fix files, not the report.

Range `f7339a90..HEAD` (2b24c3b52, 6177e5bf2, 29d7432b0, fd416b5b5, 3432804c2, 87c94899e, 688efe160, 2e9ed3bf2,
e46f48e58, a290fa3e4, b645d9dc3, 5d3790fa2, e0ffdb9bc, 78659207d, 6fbec445a, b5ad3278c, 40afa6339, 78989b149), against
`PLAN-m5-monitor-context.md`, `REPORT-m5-monitor-context.md` and `FIX-REPORT.md`.

## Findings

1. **[FIX] The Pinned RAM cell claims the expert RAM tier shrank on every Inkling 2 page, with no give-back to
   explain it.** `serve/web/monitor.js:514` reads the full size from `eng.ram_gb` and the current one from the
   STAT's `ram_gb`, and `:516-517` prints `current / full` whenever they differ by over 0.05, `:522` naming the
   larger one "Full size … GiB at the start". That is right for QFN, where the INFO line is the tier
   (`engines/qfn/src/program/generate.cpp:13339`) and the STAT line is the same tier after a give-back
   (`:13996,:14003`). It is wrong for `engine_kind: "ik2"`, where the two figures never measure the same thing:
   the INFO fact is the engine's whole pinned expert set (`serve/server.py:1033-1035`, its
   "experts in pinned (mmap+register) memory: 14.7 GiB" line) while the STAT's is that minus the VRAM expert cache
   (`serve/server.py:1060-1064`, `ram_gb=info.ram_gb-info.cache_gb`) - a 10 GiB structural gap that has nothing to
   do with RAM pressure, and this branch's own test pins the two apart: `serve/test_server.py:3416` (14.7) against
   `:3424` (4.7). `scratch/ram-check.mjs` over `serve/web`: the offload page's RAM cell is
   `984 · 4.7 / 14.7 GB`, tooltip "… Full size 14.7 GiB at the start.", and with every expert in VRAM the cell reads
   `0 · 0.0 / 14.7 GB` with the same sentence - a claimed 14.7 GiB give-back on a tier that holds nothing. No
   give-back can ever accompany it: the summed line (`serve/server.py:1499`) is QFN's own
   (`engines/qfn/src/core/layer.cpp:1023-1026`), so ik2 shows the gap with no explanation, and its old card printed
   the STAT figure alone (`984 · 4.7 GB`). `REPORT-m5-monitor-context.md:152`'s open question - "the RAM cell shows
   current / full only when they differ … mangonel today is equal" - holds only for the engine it checked. Fix:
   contrast the pair only where the INFO figure is the tier's full size (`eng.engine_kind === "qfn"`), or only with
   a give-back to name; the engine gate is the safer of the two, because the other QFN relief route
   (`layer.cpp:1129`, reported as `engines/qfn/src/core/vmm_grow_test.cpp:289`'s "asked to give way … gave 512 MiB"
   line) shrinks tiers with no matching line, so a `gave > 0` gate can hide a real one. `serve/test_dashboard.py:2117`
   already renders an ik2 page; extend it (or the tooltip test at `:2079`) with these STAT figures so the cell is
   pinned back to one figure.
2. **[NIT] `row2` leaves a whole column empty when one of the two cards is not on the page.** `serve/web/monitor.js:1085`
   always wraps Context and Experts in `div.row2`, whose two fixed tracks (`serve/web/monitor.css:137`) put a single
   child in the left one: the other card is absent whenever the engine reports no expert tiers - a dense model (no
   STAT at all, `serve/web/monitor.js:498`), an Inkling 2 STAT carrying only its drafting figures
   (`:501`, rendered by the branch's own `serve/test_dashboard.py:2117`, which asserts there is no Experts card), or a
   Hy4-Flash with `experts=0` - and the Context card then runs half-width with `gap: 16px` of nothing beside it,
   where it used to span the page. `ref/mockup.html:382` only ever shows the row complete, so the mockup gives no
   cover for it. `.row2 > :only-child { grid-column: 1 / -1; }` (and the same at the 1020px fold, `monitor.css:61`)
   keeps the two-up look when both are there; the reverse case (no `max_context`, `monitor.js:337`) is theoretical.
3. **[NIT] The task report now trails the branch it describes.** `REPORT-m5-monitor-context.md:126` still claims
   "final" runs of `serve.test_dashboard` (94); the module runs 97 here (three page-logic tests came after that
   line), and the "Tests updated and added" list at `:94-107` names only `test_memory_pressure_gets_a_banner` for
   `serve/test_dashboard.py` - `test_the_context_card_is_a_headline_a_bar_a_legend_and_a_disclosure` (`:2170`),
   `test_the_ram_tooltip_names_its_give_back_once_and_in_one_unit` (`:2079`) and
   `test_tier_advice_never_prints_without_the_experts_card` (`:2117`) are documented only in `FIX-REPORT.md`, while
   the plan asks `REPORT-<task>.md` to list what changed per PROPOSAL item (tests included, as it does for
   `serve/test_server.py` and the node helper).

## Round 2's findings: all four fixed

1. **The Hy4-Flash crash before the first STAT - fixed (78659207d), and the fix is really exercised.**
   `serve/web/monitor.js:501` is `if (t && t.now && !hasExpertTiers(t, eng))`, the shape of its neighbours at `:488`
   and `:498`. Run the current file and `78659207d^`'s through the same render (`scratch/r3-check.mjs` over copies in
   `scratch/w-a`): HEAD renders `aria-label="Experts"`; the old one throws
   `TypeError: Cannot read properties of null (reading 'now')`. The same page is in
   `serve/test_dashboard.py:2117`, whose node render throws inside the harness, so that test fails before and passes
   after.
2. **Dead tile CSS - gone (6fbec445a).** `.tiles`, `.tiles--4`, `.tile`, `.tile__sub`, `.tile .spark` are out of
    `serve/web/monitor.css`, and a repo-wide grep for `ctxbar`, `tierbar`, `ctx__chat`, `ctx__nums`, `sw--vram`,
    `sw--disk`, `tile__sub` finds no producer and no consumer anywhere in `serve/` or `tools/`; `.sw--free`
    (monitor.css:191) stays for the GPU map, and `Num`, the tile's only JS user, went with it - `models.js`' own `Num`
    (`serve/web/models.js:230`) is a different local. `REPORT-m5-monitor-context.md:63` is now true.
 3. **The low-RAM banner's park-budget gate - fixed (b5ad3278c).** `serve/web/monitor.js:660` hoists one
   `budget = +pk.budget_bytes > 0` that both rules use, with the reason in its comment. Over the same synthetic
   under-floor page (`scratch/r3-check.mjs`): HEAD's `memoryPressure` returns `[]` and the page carries no banner,
   `b5ad3278c^`'s returns the "close other programs" line and prints it; `serve/test_dashboard.py:2023` asserts both
   halves, so it fails before and passes after. The quantities themselves are right: `hardware.ram_used` is
   `vm.total - vm.available` (`serve/telemetry.py:1057`), so `ram_total - ram_used` is the same MemAvailable the
   engine's relief reads, and the floor is the engine's own `park_free_mib`.
4. **One unit in the tooltip - fixed (40afa6339).** `serve/web/monitor.js:522-523` build the sentence in GiB; the
   render reads "Full size 96.0 GiB at the start; 4.25 GiB given back to keep RAM free." and `40afa6339^` prints
   "96.0 GB at the start", which `serve/test_dashboard.py:2079`'s `assertNotIn("GB", …)` catches. The cell's own
   `71.2 / 96.0 GB` label stays `gb()`'s card-wide spelling, as the fix report says.

## Checked and clean

- **Generated file rule**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the range (10 files:
  two reports, the review, `serve/server.py`, three tests, `serve/web/monitor.{js,css}`, the node helper), and nothing
  in it is owed to the generator - `tools/saguaro/extract_qfn_engine.py` extracts `StrataEngine`/`Vision` out of
  `engines/qfn/serve/server.py` only, while `ExpertRamGaveback` is the shared server's. Verified by running the
  generator: it rewrites `serve/qfn_engine.py` byte-identical (git status clean after the run), so the committed
  file is exactly what its source produces.
- **Locks**: `ExpertRamGaveback.lock` (`serve/server.py:1508`) is a fresh non-reentrant `threading.Lock` taken only in
  `poll` (`:1515`), which nothing else calls; `poll` is reached from `metrics()` at `:5356`, outside both
  `status_lock` blocks of that method (`:5274-5290`, `:5345-5346`), and `metrics()` has exactly one caller - the
  `/metrics` handler at `serve/server.py:8450`, which holds no lock. Nothing nests.
- **Threads, stdout, interleaving**: no new thread and no `print` in the diff; the reading is a private `open(path,
  "rb")` on the engine's log, so no shared pipe and no line can interleave. Whole lines only (`:1531-1532`:
  `pos += rfind(b"\n")+1`, the remainder left for the next poll), each byte counted once per window, the sum reset
  with `pos` when the file shrinks (`:1522-1523`), and a new `(path, start)` starting from `log_start` (`:1518-1519`).
  Both drivers really carry those attributes (`serve/qfn_engine.py:741,777`, `engines/qfn/serve/server.py:1186,1222`),
  the parsed line really reaches that file (stderr is the log or is copied into it line by line,
  `serve/qfn_engine.py:806-809`, `serve/logctx.py:136-144`), and the regex matches the fprintf's literal
  (`engines/qfn/src/core/layer.cpp:1023-1026`), whose second half `serve/test_server.py:913` pins from the source.
- **Feature OFF byte-identical**: `tiers.ram_gaveback_gb` is written only above zero and only inside the
  `if stat:` block (`serve/server.py:5351-5359`); an engine without `log_path`/`log_start` (every engine of
  `serve/server.py`'s own driver class, which sets neither) makes `poll` return `0.0` before opening anything
  (`:1516-1517`, and `self.key` can never equal `(None, None)`, so it is 0.0 and not a remembered sum), pinned by
  `serve/test_server.py:887,893`; `prometheus()` enumerates fixed `PROM_STAT` names off the raw STAT dict
  (`serve/server.py:5470-5471`), so the new `tiers` key cannot reach the exposition format.
- **The mockup, rule for rule**: `ref/mockup.html:92,180-209,254-283,382-425` against
  `serve/web/monitor.css:61,137-191,347-352` and `monitor.js:307-333,485-566` - `.row2` with its 1020px fold, `.big`
  / `.sbar` (12px, per-cent widths) / `.lgrid` 4-up with `.lgrid--3` and the 767px 2x2 fold, `.lcell`, `.dl`,
  `.t-saves`, `.mtiles`/`.mtile`/`.is-zero`, the free cell's `&nbsp;` and the `sw c-*`/`sw e-*` swatches. The two
  documented departures hold up: `.mtiles--4` (DeepSeek's four, folded to two on a phone) and the spark tint through
  the app's own `data-tone` (`monitor.css:90-91`) instead of the mockup's `.tone-*` classes. Every colour is an
  existing `--st-*` token, and the ten swatch classes the two cards emit all carry a `.sw.<x>` rule of (0,2,0), which
  is what has to beat the later base `.sw` (`monitor.css:190`); the generic new names collide with nothing in the
  other stylesheets (`.num` is components.css:18's `tabular-nums`, `.slot`/`.w4`/`.lbl`/`.u` are monitor.css:45-51's).
- **No conditional geometry, tooltips carrying the prose**: the Context card's legend cells (four on the
  engine's bar; three on the fallback, where no cache reading exists to show) and the Experts card's three always
  render (a zero is a zero, an unknown GB a "–"); the tiles are always `TIER_SETS`' own, and the sentences the tiles
  and the bar used to print are `title` text (`monitor.js:348-357,524-532,552-560`), with the advice in the Banners
  slot and gated on a live reading (`monitor.js:89-92,459-479`) and on the card's own `hasExpertTiers` rule
  (`monitor.js:455-456`). The deleted per-chat bars are carried by the Conversations card's Cache column
  (`monitor.js:1026`), as PROPOSAL:127 requires.
- **Disclosure scoping**: `.card details:not([class])` (`monitor.css:157-164`) matches only `monitor.js:316`; the
  app's other `<details>` all carry a class (`chat-view.js:122,247`, `sidebar.js:177`) and `chats.js:687,691` are
  Markdown export text.
- **The banner's figures on the real payload**: 86.6 GiB free as `gb()` reads `ram_total - ram_used` (the
  report's "93 GB" is the same bytes in decimal GB) over the 16 GiB floor, and 26.1 GiB parked under an 81.6 GiB
  budget, so `memoryPressure` returns `[]` - and "swapping" is
  honestly absent, since `/metrics` carries no swap reading (`park_swap_mib` is a threshold, `serve/telemetry.py`
  reports none), as the report's open question says.
- **Diff hygiene**: no absolute paths, no secrets, nothing outside the ten files, and `serve/`, `tools/`, `tests/`
  hold no leftover reference to what the branch removed.
- **Tests run (the plan's modules, one at a time, this checkout)**: `serve.test_new_engines_ui` 38 OK,
  `serve.test_dashboard` 97 OK, `serve.test_server` 188 OK, `tools/test_helper_dashboard.mjs` PASS. Pre-fix
  verification in `scratch/` (gitignored; no repository file touched): `r3-check.mjs` against `serve/web` and copies
  of `78659207d^`, `b5ad3278c^`, `40afa6339^` in `scratch/w-a|w-b|w-c`, and `ram-check.mjs`/`ram-check` for finding 1
  and the `row2` case. Writes `REVIEW-RESULT.md` only.
