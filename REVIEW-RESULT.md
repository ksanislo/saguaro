# Review result - T1 braille graphs on the dashboard (PLAN/REPORT-t1-dash-braille.md)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff 9637c63de..HEAD` (commits `8efd51bf5` code, `f1bc078f9` report; the diff touches exactly
the seven files the report names). All six test modules the plan names were re-run green on CPU, one at a
time, as listed below.

## Verified against the brief

- **Feature OFF unchanged (byte-identical path).** `spark()`'s block branch (`tools/setup_dash.py:277-286`) is
  the pre-change code verbatim; `tall` is added but block ignores it (`tools/test_setup_dash.py`
  `test_the_tall_form_is_two_rows_of_eight_levels` asserts no `\n` in block). The whole-screen golden
  `tools/goldens/dashboard-mangonel.txt` is untouched by the diff, and `Snapshot` now pins block form
  (`tools/test_setup_dash.py:845-851`), so the existing golden proves the old rendering. The new goldens
  recompute exactly from the code: `graphs.braille(SERIES, 8)` / `(…, 8, 2)` and the block peak-downsample
  reproduce `dashboard-graphs-braille.txt` / `dashboard-graphs-block.txt` to the character (re-derived by
  hand in this review).
- **Reuse, not copy.** `spark_braille` calls `saguaro_top.graphs.braille()` / `_window()`
  (`tools/setup_dash.py:258-259`); `tools/saguaro_top/graphs.py` is not modified, so the plain renderer is
  untouched (test_view 19 OK).
- **Default / switch / colour.** `graph_mode()` = caps' own `utf8_output()` rule, cached once
  (`tools/setup_dash.py:224-230`); `b` cycles on the `Dashboard` widget (both screens) with an app-level
  fallback on `MonitorApp` (`tools/setup_dash.py:912,975-980,1060-1061,1092-1093`); a widget-handled key does
  not also fire the app binding, and the attach test pins one cycle per press
  (`tools/test_setup_dash.py:914-929`). Colour = the higher of the cell's two samples, faint while neither
  rises (`tools/setup_dash.py:265-266`) - the block rule per pair, as the plan asked.
- **Locks / threads / stdout.** No lock is added or acquired anywhere in the diff (the dashboard uses none);
  the poll thread (`tools/setup_dash.py:964-973`) only stores `self.metrics`/`self.fails`, the mode is read
  and cycled on the UI thread only, and no `print` is added - no new interleaving surface. `action_graphs`
  forces a redraw through the existing `put()` shape check (`tools/setup_dash.py:1035-1046`), so only boxes
  whose shape changed re-layout.
- **Generated file.** `serve/qfn_engine.py` is not in the diff (checked `git diff --name-only`); this change
  never needed the generator.
- **No paths outside the repo, no secrets** in the diff; scratch install (`scratch/pylibs`) is covered by
  `.gitignore:21` and the tree is clean.
- **Tests really exercise the change.** New `GraphModes` asserts the dots equal `graphs.braille`'s own output,
  the higher-of-two spans, the 2-row form, the cycle, the caps default, which card grows, and the goldens;
  the attach test drives `b` through a real keypress; `test_main` pins the `--graph` pass-through.
- **Report honesty.** The "which graphs got what" table matches the code (only the tok/s hero is `tall=True`,
  `tools/setup_dash.py:389`); the three open questions are real and are flagged below as the nits they are.

## Tests run here (CPU only, one module at a time, venv python + `PYTHONPATH=scratch/pylibs`)

- `tools/test_setup_dash.py` - 45 OK
- `tools/saguaro_top/test_main.py` - 26 OK
- `tools/saguaro_top/test_graphs.py` - 15 OK
- `tools/saguaro_top/test_caps.py` - 14 OK
- `tools/saguaro_top/test_render.py` - 12 OK
- `tools/saguaro_top/test_view.py` - 19 OK

No GPU touched: nothing built, no engine, no CUDA/HIP binary, no nvidia-smi.

## Findings

**Medium (accepted-as-designed, but say so to Ken):**

1. **Braille drops old samples where block compresses them.** `graphs.braille` keeps a fixed
   newest-`2*width` window (`tools/saguaro_top/graphs.py:24-31`), while the block sparkline peak-downsamples
   the *whole* series into `width` buckets (`tools/setup_dash.py:278-280`). The server keeps up to 120 stat
   samples (`serve/server.py:2160`), so on a card narrower than 60 columns the braille graph actually shows
   *less elapsed time* than the block graph did, not twice. "Twice the history in the same width" holds only
   while the series fits `2*width` samples. This is `graphs.braille`'s documented btop semantics, and the
   plan said reuse it - but the report's wording overstates it for long histories.
2. **`top=` is silently ignored in braille mode.** The System strip passes it positionally
   (`tools/setup_dash.py:774`, e.g. CPU `top=100`, RAM `top=ram_total`); braille scales over the window's own
   min/max, so those tiles change character between modes: a flat or single-value series rides the dot-row
   middle instead of reading at its true fraction, and an all-zero series draws a faint mid-line of dots
   where block draws the faint floor row (`tools/saguaro_top/graphs.py:41-45,69`). The coder flagged exactly
   this as open question 1 and proposes the shared-primitive fix there - right call to flag, not to silently
   edit `graphs.py`.

**Nits:**

3. `spark_braille` reaches into the private helper `graphs._window()` (`tools/setup_dash.py:259`) to align
   colours with cells - correct today (same window call, same order), but a rename in `graphs.py` would break
   it silently rather than at import; exporting a public `window()` would be the tidy follow-up.
4. `MonitorApp`'s docstring gained a stray indent after the quotes: `"""    `./saguaro.sh monitor`` 
   (`tools/setup_dash.py:1050`) - pre-change it opened directly with the text.
5. With the dashboard focused, `b` cycles the graphs even while a y/n/choose prompt is pending, because
   `SetupApp.on_key` (`tools/setup_tui.py:412-421`) only stops `y`/`n`/digits - harmless, slightly surprising.
6. `--graph ascii` on the dashboard is silently ignored (`tools/setup_dash.py:1069-1070`,
   `tools/saguaro_top/main.py:41-45`); the report explains why (no ascii graph; default already covers ascii
   terminals), but an explicit "ignored" line would be kinder than silence.
7. Empty-series rendering diverges cosmetically between modes: block returns unstyled spaces, braille
   faint-styled spaces (`tools/setup_dash.py:255-267` vs `282`) - invisible on screen, noted for completeness.

## Left for the manager (per the REPORT - display checks, not GPU checks)

No GPU test is owed: nothing in the diff touches the GPU, nothing was built, no server beyond the tests' own
fake `/metrics`. The report's four eyeball checks remain: (1) dots render on a real UTF-8 terminal, blocks on
an ascii/`--vt100` one; (2) `b` redraws live without a layout jump and the `[b->Graphs]` hint is right;
(3) the 2-row tok/s hero looks balanced and the Throughput card still folds at 80 columns; (4) the per-pair
sunset/info-blue colour reads right on a truecolor terminal.
