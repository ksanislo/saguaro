# M5 - Monitor: the Context and Experts cards, explanations out of the live view (REPORT)

Saguaro 1.2.5, branch `saguaro/q1-m5-monitor-context` on M4's branch. Scope per PLAN: PROPOSAL's change
list item "6 - Context" (headline, 4-column legend grid, `contextFacts` behind a closed `<details>`, the
turn saves as a table, the same shape on the fallback path) and item "7 - Experts" (fixed sub, 3-column
legend grid, mini tiles without sub text, advice to Banners) - with ADDENDUM 6 (the expert RAM tier's
current size vs its full size and "gave back N GiB", the figure added in `serve/server.py` from what the
engine already logs) and ADDENDUM 7 (a memory-pressure banner in the page's existing Banner style). No
servers started, no GPUs touched, no sub-agents, `serve/qfn_engine.py` untouched (the new reading parses
in `serve/server.py`, as the plan allows). Matched against `ref/mockup.html` rule for rule and the real
`ref/metrics-mangonel.json`; verified by rendering the real page in Node, not by eye over
`ref/shot-*.png` (see Open questions).

## What changed

### The Context card - PROPOSAL change 6 (commit 2b24c3b52)

`serve/web/monitor.js` (`ContextCard` rewritten; new internal `pct1`, `ctxHead`, `ctxCell`,
`ctxFactsBlock`; `contextFacts` returns rows), `serve/web/monitor.css` (`.row2`, `.big*`, `.sbar`,
`.c-*`, `.lgrid*/.lcell`, the disclosure, `.dl`, `.t-saves`).

- **Headline, one bar, fixed grid**: `1.62M / 8.39M tokens` (`compact`, capacity's unit in the label) with
  the share at one decimal on the right; ONE 12px segmented bar (`.sbar`, `c-vram | c-ram | c-parked |
  c-free`); a fixed four-column legend grid - swatch and label, the tokens (`compact`), the GB (1 dp), and
  `· 9 chats` on Parked - that never comes or goes with the state: a zero reads 0 and an unknown GB reads
  "–". The sub names the binding limit (`limit 8 × 1M positions` / `limit memory (RAM)`).
- **The sentences became tooltips**: `enote`, the window/advice tips and the per-chat cache bars
  (`ctx__chats`, which made the card grow when a second chat started - the Conversations Cache column
  carries them) are gone; what they said sits in the legend cells' `title`s.
- **K/V memory and turn saves behind a closed disclosure**: `contextFacts` returns ROWS now
  (`{pinned, budget, saves[]}`, a `now` argument for a deterministic age) instead of sentences, and the
  card lays them out in a `<details>`: a two-line `<dl>` (RAM pinned for the K/V host copies, context
  memory budgeted on the cards) and a fixed-layout `<colgroup>` table of the saves - slot | tokens |
  size GB | took s | when (`agoShort`), newest first. The disclosure style is scoped
  `.card details:not([class])`, so the chat view's `.tool`/`.think` details are untouched.
- **Same shape without `m.context`** (an engine printing no VRAM lines): the reused/read-new/written/free
  fallback keeps the headline, bar and grid, the KV streaming VRAM window stays a marker on the bar, and
  per-segment GB appears when the engine reports `kv_bytes_token`.
- **The two cards share a row**: `MonitorPage` puts Context and Experts in a two-up `.row2` (one column
  below 1020px, the legend 2×2 on a phone). The `.ctx__nums/.ctx__big/.ctx__pct/.ctxbar*/.ctx__chat*` and
  `.sw--reused/fresh/written` rules went with the old card.

### The Experts card - PROPOSAL change 7 (commit 6177e5bf2)

`serve/web/monitor.js` (`Tiers` rewritten, new pure exported `tierAdvice`, internal `ecell`),
`serve/web/monitor.css` (`.e-*`, `.mtiles/.mtile`, `.big__p.dim`).

- **Title "Experts"** (the DeepSeek helper card keeps "Primary cache and RAM backing"), a fixed sub
  `24,576 routed · live` - a stale reading says `· last answer`, the same length class, no extra prefix;
  before the first reading, `· no answer yet`.
- **Headline `67.9% in VRAM`** with the CPU lane's part as its dim partner ("CPU computes the rest", the
  ds4/mm3/qfn/hy4/ik2 engines), ONE `.sbar` (e-vram | e-ram | e-ssd, widths as per-cent) and the fixed
  three-column legend grid: the count with its GB (1 dp) - Hy4's two-tier legend folded into the same
  grid (its SSD cell a "–"), DeepSeek's unreported bytes a "–".
- **Mini tiles without sub text**: the engine's per-token readings (the unchanged `TIER_SETS` order) as
  `.mtile`s - label, value in a `slot w4` with `/tok` (or `ms/tok`) as its unit, the sparkline; a zero
  dims its sparkline (`is-zero`), an unmeasured reading is a dash with "not measured on this system" in
  the tooltip. The sentence each tile used to print IS its tooltip now (capitalised, ", per generated
  token" appended where it was not already said; DeepSeek's n-gram RAM-cache detail stays in it).
- **Advice left the card**: the threshold rules became pure exported `tierAdvice(n, eng, now)` - same
  wording as the old note, firing only on a live reading - rendered by `Banners`; the helper card's pool
  note stays (state, not advice), without the sentence explaining the bar. The
  `.tierbar/.tiles/.tile/.tile__sub` rules and the `sw--vram/ram/disk` swatches went with the old card.

### The expert RAM tier: current vs full, "gave back N GiB" - ADDENDUM 6 (commits 6177e5bf2, 29d7432b0)

`serve/web/monitor.js` (the RAM legend cell), `serve/server.py` (new pure `EXPERT_RAM_GAVEBACK` regex and
`ExpertRamGaveback` tail, wired into `Service.metrics`).

- **The card**: on QFN (round-3 finding 1: the only engine whose INFO `ram_gb` IS the tier) the RAM cell's GB
  reads the tier's CURRENT size (STAT `ram_gb`) against the FULL size its INFO line claimed (`engine.ram_gb`)
  when they differ - `71.2 / 96.0 GB` - and when the sum of the
  engine's "the expert RAM tier gave X GiB back (%.2f asked)" lines is above zero the tooltip says
  "Full size 96.0 GiB at the start; 4.25 GiB given back to keep RAM free." (both figures are binary, so the
  sentence keeps one spelling - GiB, as this ADDENDUM and the engine's log line spell it).
- **The server**: `ExpertRamGaveback` reads the engine's log incrementally from where its current start
  began (`log_path`/`log_start`, whole lines only, each line once, the newest MiB when the log grows
  faster than the Monitor polls - the same tail the QFN driver uses for its conversation-cache lines,
  reset at another start), and `metrics()` puts the sum on `tiers.ram_gaveback_gb` when it is above zero.
  `serve/qfn_engine.py` was not touched; nothing was extracted.

### The memory-pressure banner - ADDENDUM 7 (commit fd416b5b5)

`serve/web/monitor.js` (new pure exported `memoryPressure`, wired into `Banners`).

- Two readings the page already has, each a warn line in the existing Banner style: **low RAM** - free
  RAM under the floor the engine keeps free for parking (`hardware.ram_total - ram_used` against
  `engine.park_free_mib`), saying to close other programs; and **parks over budget** - `context.parked.bytes`
  over `budget_bytes`, saying the parked conversations are what the engine drops first. Both are gated on
  `budget_bytes` over zero: the engine prints its park floor with the 16 GiB default whatever
  `--conversation-cache-mib` is, and with 0 nothing can park. The real mangonel page (93 GB free over a
  16 GB floor, parked chats at a third of their budget) shows neither.
- "Swapping" is deliberately not read: `/metrics` carries no swap figure (see Open questions).

### Tests updated and added

- `serve/test_new_engines_ui.py`: the `contextFacts` assertions moved to the row shape over a fixed
  `now` (pinned/budget/saves exact).
- `tools/test_helper_dashboard.mjs`: pins the new markup - the three bar widths as per-cent (helper
  copies still not added to primary residency), `24,000 routed · live`, the `33.3% in VRAM` headline,
  `Experts` vs `Primary cache and RAM backing`, the helper note's state sentences, and the advice on a
  rendered Banner rather than in the card.
- `serve/test_dashboard.py`: `sysNone`'s old `>VRAM<` absence check became tile-specific (the Experts
  legend legitimately says "VRAM" now); new `PageLogic.test_memory_pressure_gets_a_banner` (real page:
  no line; synthetic page under the park floor and over the budget: both lines, `warn`, on Banners;
  parking off: both silent), `PageLogic.test_the_context_card_is_a_headline_a_bar_a_legend_and_a_disclosure`
  (the mangonel card: the headline and share, the one bar's four widths and their aria reading, the four
  fixed legend cells, the closed disclosure's `<dl>` lines and save rows newest-first, and the
  no-VRAM-lines fallback's same shape with three cells),
  `PageLogic.test_tier_advice_never_prints_without_the_experts_card` (the drafts-only ik2 STAT: no card
  and no advice, one tier figure brings both back; the hy4 page before its first STAT renders its card
  from the INFO placement instead of throwing), and
  `PageLogic.test_the_ram_tooltip_names_its_give_back_once_and_in_one_unit` (the give-back sentence named
  once, above zero only, in GiB throughout; and the ik2 INFO/STAT pair never contrasts - the cell stays
  one figure).
- `serve/test_server.py`: `ExpertRamGiveback` - feeds the engine's real line format (pinned against
  `engines/qfn/src/core/layer.cpp`) and pins that an earlier start's line is not this run's, a half line
  waits for its newline, each line counts once, and another start sums from zero.

## Files

`serve/web/monitor.js`, `serve/web/monitor.css`, `serve/server.py`, `serve/test_dashboard.py`,
`serve/test_server.py`, `serve/test_new_engines_ui.py`, `tools/test_helper_dashboard.mjs`, this report.
`lib.js`: not touched - `compact`/`gb`/`ctxfmt`/`agoShort`/`GIB` were exactly what the cells needed.
`tokens.css`/`components.css`: not touched - the new rules use existing `--st-*` tokens, in both themes,
at phone width. `serve/qfn_engine.py`, `engines/qfn/serve/server.py`: not touched.

## Tests run (one module at a time) and results

| Module | When | Result |
|---|---|---|
| `serve.test_new_engines_ui` (38), `serve.test_dashboard` (93), `serve.test_server` (186), `tools/test_helper_dashboard.mjs` | baseline, before any edit | OK / OK / OK / PASS |
| `serve.test_new_engines_ui` (38), `serve.test_dashboard` (93) | after step 1 (Context card) | OK, OK |
| `tools/test_helper_dashboard.mjs`, `serve.test_dashboard` (93) | after step 2 (Experts card) | PASS, OK |
| `serve.test_server` (186 + 2 new) | after step 3 (give-back) | OK |
| `serve.test_dashboard` (93 + 1 new), `tools/test_helper_dashboard.mjs` | after step 4 (banner) | OK, PASS |
| `serve.test_dashboard` (97), `serve.test_server` (188), `serve.test_new_engines_ui` (38), `serve.test_conversations` (14), `serve.test_read_heartbeat` (19), `serve.test_right_now` (7), `tools/test_helper_dashboard.mjs` | final (after the review-fix rounds: 94 plus the three page-logic tests listed above) | OK ×6, PASS |

Rendering verified in Node (then pinned by the tests): over the mangonel payload the Context card reads
`limit 8 × 1M positions`, `1.62M / 8.39M tokens` `19.3%` with the four legend cells (`300k · 3.5 GB` In
VRAM, `1.32M · 15.5 GB` Streamed in RAM, `2.22M · 26.1 GB · 9 chats` Parked, `4.56M` Free) and the
disclosure carrying the real HMEM/KMEM lines and both turn saves; the Experts card reads `24,576 routed
· last answer` (the payload's reading is older than 30 s, as it must), `67.9% in VRAM · CPU computes the
rest`, `16,677 · 48.7 GB | 7,899 · 71.7 GB | 0 · 0.0 GB` and tiles `Promoted 0.00 · From RAM 12.1 ·
From SSD 0.00 /tok` - the mockup's figures; the synthetic pressure page carries both banner lines.

## Open questions

- **"Swapping" cannot be bannered yet**: the ADDENDUM names low RAM / swapping / parks dropped, but
  `/metrics` carries no swap reading (`engine.park_swap_mib` is a park *threshold*, and `telemetry`
  reports no swap used/total). The moment telemetry exposes swap, `memoryPressure` gains a third line;
  today the banner covers the two pressure readings that exist.
- **`ref/shot-*.png` were not inspected by eye**: this session cannot view images (attachments exceeded
  the provider's limit), so the match was made against `ref/mockup.html`'s markup and CSS rule for rule
  and pinned by Node renders - not against the screenshots. A visual pass remains.
- **Tile order**: the mockup's Experts tiles read From RAM, Promoted, From SSD; `TIER_SETS` (unchanged,
  per-engine) orders QFN's as Promoted, From RAM, From SSD. The order is the engine's story, not a
  redesign target, so it was kept; one `TIER_SETS` reorder if the mockup's order is wanted.
- **DeepSeek's 4-tile row**: `.mtiles--4` keeps four tiles at desktop width and folds to two on a phone
  (the mockup only ever shows three); four at 767px would be unreadably narrow.
- **The give-back sum is per start**: like the engine's own tier, it resets when the engine restarts
  (`log_start`), not to zero at the page's start - a page opened after the event still shows the total.
- **The RAM cell's "current / full" appears only on QFN, and only when the two figures differ**: the pair is
  the INFO tier against that same tier after a give-back only there - Inkling 2's INFO `ram_gb` is its whole
  pinned expert set and its STAT's is that minus the VRAM expert cache (round-3 finding 1), a structural gap
  no give-back explains, so its cell stays one figure; the "vs" would otherwise print `71.7 / 71.7 GB`, and
  mangonel's pair is equal, so its page shows the plain GB figure.
