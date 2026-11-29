# FIX-REPORT - CLI2 saguaro top: the sections (fixes to REVIEW-RESULT.md)

Every FIX-FIRST finding fixed; all three nits were cheap, so all fixed. One numbered step, one
commit each. The four named modules run one at a time, all green at the end:
test_caps 14, test_render 12, test_graphs 15, test_view 15. `serve/` and `engines/` untouched
(nothing to regenerate - the view lives only in `tools/saguaro_top/`).

## High

1. **`_cut` measured ANSI escapes** (view.py) - **fixed** (commit 4cda577).
   `_cut` now cuts on *visible* width (`visible_width`/`ANSI_RE` from render.py): escapes never
   count, the walk keeps whole escape sequences only, an ellipsis cut inside a styled run stays
   in that run's style, and a style left open by the cut is closed with `rend.reset` (so vt100
   gets `ESC [ m`, never a half-written `ESC [ 38;2;...`). Signature became `_cut(rend, s, n,
   uni)`; every call site passes `rend`. The four styled call sites the review named (KPI strip,
   Now counters, Experts/Context, system strip) now show the same cells at every colour level:
   at 80x24 truecolor the Now line keeps `Queued  0` and the KPI keeps `MTP kept`/`Requests`,
   and at 200x60 the Experts bar is no longer chopped mid-bar. The `n <= 1` degenerate branch
   returns the ellipsis rather than raw leading bytes (which could be a partial escape).
   The 27 coloured goldens moved; the 9 none goldens are byte-identical.

2. **Tests pinned the broken output** (test_view.py) - **fixed** (commit 9ec0184, before the
   fix, TDD order as the review asked). Added `test_visible_text_is_the_same_at_every_colour_
   level` (strip_ansi of the truecolor/256/16 frames must equal the none frame, at all three
   sizes x graphs, for the payload *and* the mutated payload) and `test_no_dangling_escape_
   sequences` (no `\x1b` survives `strip_ansi`, i.e. every escape is a complete sequence).
   Both failed on the old view (proving they catch it), pass after fix 1; the goldens were
   re-pinned only after the new tests were in.

## Low

3. **Drop-loop budget could hard-truncate the GPUs section** (view.py) - **fixed** (commit
   4e5ae4c). The `for _ in range(len(head) + len(thru) + 64)` budget is gone: `while True`,
   which terminates because every pass either drops a section or decrements a cap. With 80
   chats at 80x24 the frame now trims the Now rows to fit and keeps the GPU header, all four
   GPU rows and the All line (previously the budget ran out and `lines[:height]` ate them).
   Pinned by a new `test_hundreds_of_requests_still_keep_the_gpu_section` (chats x 40).

4. **GPU rows had no width guard** (view.py) - **fixed** (commit 8929b12). New `_slot(v,
   digits, cells, sep)` (drop the decimals, then go compact) guards power (`1234.5 -> 1235`),
   power limit, load (`37.0 -> 37%`, never `37.0%`) and PCIe MB/s (`12,345,678 -> 12.3M`) on
   both the GPU rows and the All line. The mutate test now *widens* those fields (a 1234.5 W
   GPU with a 1200 W limit, a float util, 12.3M/123M MB/s, a 101 C temp) as well as nulling
   them, so nothing-jumps covers both directions; widths stay identical line for line.

5. **`+N more idle` mislabelled the overflow** (view.py) - **fixed** (commit cf95030). The
   Conversations overflow line now says `+N more conversations` (the overflow can hold active
   conversations: rows are active-first, then idle). The 24 goldens at 120x40/200x60 moved.

## Nits

6. **Unused import `visible_width`** - **fixed** (inside commit 4cda577): fix 1 made `_cut`
   use it, so the import is live rather than deleted.

7. **Slot widths that shift on absurd magnitudes** (view.py) - **fixed** (commit f8ecf14).
   `compact()` stays inside 5 cells for negatives (`-1234 -> -1.2k`, one less digit) and for
   round-up edges (`9999999 -> 10M`, and a clamped `999M` for magnitudes past the scale);
   new `_cnt(v, cells)` clamps the `chats` count (2 cells), the parked `x N` (2) and the
   draft kept/off counts (3) at 99/999 instead of shifting columns; the pill body is capped
   at 14 cells so the pill is always exactly 17. Goldens unchanged (payload values are in
   range).

8. **`gm_*` palette roles unpinned** (test_render.py) - **fixed** (commit 072eaf1). Added
   `test_gpu_part_rgb_matches_the_css_tokens` (every `gm_*` rgb against monitor.css :144-146,
   with `gm_pool`/`gm_used` = `--st-accent` and `gm_rest` pinned as its color-mix value,
   ink-muted 60% over surface-3 = #7e7165) and `test_16_gpu_part_escapes` (the whole
   `gm_*` sixteen-colour map).
