# S12 (1.2.5) - the console dashboard's two nits (after S10, dev dd0986913)

Coder report. Branch `saguaro/q1-s12-dashboard-nits`, two step commits (one per numbered nit) + this report.
Everything is console-side: no `serve/`, no `engines/`, no `serve/server.py`, no web page and no `serve/qfn_engine.py`
touch (nothing here needed the engine's extractor).

## 1. The info box names the model (commit 7e832b5a9)

`ref/dash-after.png` showed `Model: UD-Q4_K_XL · 1024K context` - the quant alone, and a context the web never says
that way. The cause was in the attached viewer: `MonitorApp.tick` filled the card's `label` with `model_quant`, and
`setup_look.serving_card` prints the label *instead of* the quant (that pairing is right for the setup's own card,
whose label is `"MiniMax M3.1 · Maya-XS"` - both parts in one string).

Now the card uses the fields the web page uses, in the web's order (`serve/web/lib.js` `modelLabel` +
`serve/web/monitor.js` `monitorModelLine`):

| before | after |
| --- | --- |
| `Model: UD-Q4_K_XL · 1024K context` | `Model: Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context` |
| (no pretty name from an older server) | `Model: glm-5.3-flash · Maya-S24 · 64K context` (the id, as before) |
| the setup screen's own card | `Model: GLM-5.3 · Maya-S24 · 64K context` (the config label, unchanged) |

- `tools/setup_dash.py` `MonitorApp`: the serving dict carries `name` (from `/metrics`' `engine.model_name_pretty`)
  instead of a second copy of the quant, and `quant` keeps `engine.model_quant` - the same two fields the web header
  and `tools/saguaro_top/view.py:252` (the plain renderer, which already led with them) read.
- `tools/setup_look.py` `serving_card`: name -> label -> model id, then the quant beside a pretty name (a label already
  carries it), then the context; new `ctx_words()` mirrors `serve/web/lib.js` `ctxfmt` exactly (whole megas say M, so
  1048576 is **"1M"**; whole kilos say K; anything else the kilo count with a decimal), replacing `// 1024` + `"K"`.

## 2. The Conversations table spells its priority out (commit d812980d6)

The web's P cell is an 18px badge with the words only in its `title` (`monitor.js` `PRIO`, `monitor.css` `.prio`);
in a terminal "N" is a riddle. The column now says the web's words in a fixed slot, `tools/setup_dash.py`:

```
before                                          after
 STATE    P  #ID   CONVERSATION        ...       STATE    PRIORITY #ID   CONVERSATION     ...
 Thinking N  #11   Read ./PLAN-u84a-…  ...       Thinking Normal   #11   Read ./PLAN-u84a-…  ...
 Idle     –  #5    Read ./PLAN-u84a-…  ...       Idle     –        #5    Read ./PLAN-u84a-…  ...
```

- new `PRIO_WORD` + `prio_word()` beside the existing `PRIO` / `prio_tag()`: `High` / `Normal` / `Low`, in a fixed
  `PRIO_W = 8` cells; the "set here" dot rides in the same slot (`Normal•`) and the dash of a row that carries no
  priority stays (`–`, padded to the same 8), so the columns never move when a conversation starts, changes level or
  goes idle. Colour roles are unchanged (`prio_role`: accent / ink-soft / muted / muted).
- the header is `PRIORITY` (8 cells, exactly the slot), so the column reads without a tooltip; the web's header keeps
  its `title` because a page has one.
- the cells come out of the one elastic column (the conversation's first words): `vw = max(width - 72, 4)` where it
  was `max(width - 66, 4)`. In a box narrower than the word fits, the *header* word shortens (`CONVERSATION` -> `CONV`)
  rather than any slot, so a whole row still fits the 80 columns the screen folds at - at box 75 the header and every
  row are exactly 75 wide (S10 needed 77 there and wrapped). `test_it_folds_to_80_columns` still passes on 80 / 95 / 115.
- what did **not** change: **Now** and **Recent requests** keep the compact `H` / `N` / `L` badge S10 shipped - the web
  shows the badge in those rows too, they have no P header to widen, and the nit is the one column the review named
  ("`-` for an idle conversation stays" only makes sense for the Conversations table). The plain renderer
  (`tools/saguaro_top/view.py`, stdlib-only, `--once` / `--plain` / `--vt100`) is untouched, letters and all.

## Files

- `tools/setup_look.py` - `serving_card`'s model line, new `ctx_words()`
- `tools/setup_dash.py` - `MonitorApp`'s serving dict / `tick`; `PRIO_WORD`, `PRIO_W`, `prio_word`; `_conv_row`,
  `convs` (header and `vw`)
- `tools/test_setup_tui.py` - `Screen.test_the_info_box_names_the_model_and_says_its_context_in_the_web_words` (new)
- `tools/test_setup_dash.py` - `Boxes.test_the_conversations_priority_is_spelled_out` (new: the words, the dot, the
  dash, the column that never moves), `Mangonel.test_the_conversations_table` (`PRIORITY`, `Thinking Normal   #11`,
  and the bare badge letter pinned out), `Attach` (the card's Model line against the mangonel fixture)
- `tools/goldens/dashboard-mangonel.txt` - re-pinned with `SAGUARO_SNAPSHOT=1`; only the `== conversations ==` section
  moved (6 lines); `== now ==` still shows the badge letter
- `docs/MONITOR.md`, `CHANGELOG.md` - one bullet each, in the 1.2.5 draft's "Server, Monitor and tools" section

## Tests run (one module at a time, **with Textual - not skipped**)

The plan's Python: `python -m venv scratch/venv` + `pip install --no-index --find-links=third_party/wheels textual rich`
-> **textual 8.2.8, rich 15.0.0** (the wheels `./saguaro.sh` installs); `scratch/` is gitignored.

- `scratch/venv/bin/python tools/test_setup_tui.py` -> **Ran 25 tests, OK (skipped=1)** - the skip is the psutil
  process-group case, which the module skips when psutil is absent. 24 before this change; +1 new card test. The
  `Screen` class (Textual) ran, so nothing here was skipped for want of Textual.
- `scratch/venv/bin/python tools/test_setup_dash.py` -> **Ran 32 tests, OK** - 31 before; +1 new priority-column test.
  Includes the fixture's section texts, the re-pinned golden, the fold test on 80/95/115 columns and the attach test,
  which now pins the card's `Model: Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context` against
  `serve/fixtures/metrics-mangonel.json`.
- by hand, no other module run: `setup_look.serving_card` against the two cases `tools/test_maya_quants.py:333-334`
  pins (`GLM-5.3 · Maya-S24 · 64K context` from a label, `glm-5.3-flash · Maya-S24 · 64K context` without one) still
  hold, so that module - not named by the plan, and not run - is not broken by nit 1.
- the screen was driven once against the fixture through `MonitorApp` (`run_test`, 120x44) and the card read
  `Model: Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context`; the Textual screenshot stayed in `scratch/` (not shipped).

## Open questions

1. **Only the card got the M-aware context formatter.** `setup_dash.ctxfmt` (the Context card's
   "limit 8 × 1024K positions", "/ 1024K tokens", the reload banner) still says `1024K` where `lib.js` `ctxfmt` says
   `1M`: the nit names the info box, S10's review pinned those strings, and the two modules cannot share one `ctxfmt`
   without `setup_look` importing from `setup_dash` (the import runs the other way). The same wording lives on in the
   setup's plan lines (`tools/qfn_fit.py`, `tools/ik2_fit.py`: "a 1024K context"). Say the word and the M branch goes
   into `setup_look` for all of them in one follow-up.
2. **The foreground screen never learns the pretty name.** Its card comes from `server_command`'s INFO (`model_name`,
   the config label, `--max-context`), and its only HTTP probe (`/health`) asks "up?" and drops the body, so on a
   hand-made config with no label the foreground card still leads with the model id while the attached monitor leads
   with the name. Letting `probe()` keep `/health`'s `model_name_pretty` / `model_quant` is three lines; it was not in
   the nit and would change a path no test covers today.
3. **Now and Recent requests keep `H` / `N` / `L`** (see 2 above). If the review wants the whole screen in words,
   `now()`'s row loses 4 cells of words and the requests table's `P` column becomes `PRIORITY` - both are one-line
   changes now that `prio_word()` exists.
4. **`CONV` in a narrow box.** The alternative was letting the header wrap (what S10 did at 80 columns); shortening a
   header word keeps every slot fixed. `CONV` is the only abbreviated header on the screen - a review may prefer
   `CHAT`, or wrapping.
