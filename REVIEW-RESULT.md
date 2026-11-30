# S12 review - MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**. Range `0e25e33bfe5b..HEAD` (7e832b5a9 nit 1, d812980d6 nit 2, f2b537df0 report).
Both nits are implemented as PLAN-s12-dashboard-nits.md asks, the tests really exercise them, and no
correctness bug was found; the findings below are claim-accuracy and edge-case nits, none blocking.

## Verified (what was checked and holds)

- **Scope / generated file**: zero commits in the range touch `serve/`, `engines/`, `serve/server.py`,
  `serve/web/`, `serve/fixtures/` or the generated `serve/qfn_engine.py` (verified with
  `git log 0e25e33..HEAD -- <those paths>` = empty), so the extract-generator rule is trivially respected -
  nothing in the diff needed it.
- **Nit 1 wiring**: `MonitorApp.tick` (tools/setup_dash.py:926-928) now carries `model_name_pretty` /
  `model_quant` from the metrics `engine` block - the same fields the web header composes in
  serve/web/lib.js:175-180 via serve/web/monitor.js:913, and the same fields serve/server.py:5532-5533
  publishes; the fixture carries them (engine `max_context` 1048576). `serving_card` composes
  name -> label -> id then quant then context (tools/setup_look.py:216-219); old-label semantics
  (`name=None`) reduce to the pre-change expression.
- **Nit 2 fixed column**: `prio_word` (tools/setup_dash.py:149-151) returns exactly `PRIO_W`=8 for
  every level incl. unknown/None (longest content "Normal•" = 7, dash padded), so the `#ID` column
  cannot move; header `PRIORITY` is exactly 8. Header = 71+vw, rows = 70+vw (setup_dash.py:406-409,
  380-389) - rendered at box 75/76/77/80/92 every line fits the box, no wrap.
- **Tests really exercise it**: `scratch/venv/bin/python tools/test_setup_tui.py` (run as the plan names,
  textual 8.2.8 / rich 15.0.0 from third_party/wheels) -> **Ran 25 tests, OK (skipped=1)**, the skip the
  psutil case at tools/test_setup_tui.py:80-81 - reproduces the report's line. The new test
  (tools/test_setup_tui.py:407-420) pins 1048576 -> "1M", no-pretty -> id, the start's INFO context given
  as text ("131072" -> 128K) and the label case. The Attach test
  (tools/test_setup_dash.py:601-604) drives `MonitorApp.tick` against the fixture over a local httpd and
  pins the full `Model: Qwen3.8 Flash Next · UD-Q4_K_XL · 1M context` line. Boxes/Mangonel
  (test_setup_dash.py:170-181, 497-503) pin the words, the dot, the dash, the never-moving column and the
  absent badge letter. `tools/goldens/dashboard-mangonel.txt` re-pins byte-identically to the current code
  (re-rendered in scratch/review_check.py: equal) and the committed golden diff moves only the six
  `== conversations ==` lines. `test_setup_dash.py` itself was **not run** (the plan names only
  test_setup_tui.py); its changed assertions were verified statically and by direct render, including
  the fold widths the 80/95/115 test checks (setup_dash.py renders 75/89/109-wide headers into 80/95/115).
- **Feature OFF / unchanged paths**: the plain renderer (`tools/saguaro_top/`) and `serve/` are untouched
  (not in the diff); `now()` keeps `prio_tag` (setup_dash.py:344) and `requests()` keeps the badge - as the
  report states. What *is* shared and *does* move is the setup screen's own card - see nit A.
- **Locks / threads / stdout**: the diff adds zero lines with Thread/Lock/acquire/print(); `tick` is a
  `set_interval` callback on the app's own event loop (setup_dash.py:913); the Attach test's httpd thread
  is pre-existing S10 scaffolding. No nested lock acquisition is possible because no lock is involved.
- **Paths / secrets**: added lines reference only repo-relative paths and 127.0.0.1; no secret-looking
  strings; the Attach test writes no files. Commit hygiene: one commit per numbered nit + report, no
  Co-Authored-By / Claude-Session / Assisted-by trailers.

## Nits (by severity)

1. **(Low) The "setup screen's own card unchanged" claim is only true for whole-K contexts.**
   `serving_card` is shared with the foreground setup screen (tools/setup_tui.py:507), and `ctx_words`
   (tools/setup_look.py:192-201) replaces `int(ctx)//1024` + "K" on every path: with a config label and
   `--max-context 1048576` the setup card now says "1M context" where S10 said "1024K", and 100000 now
   says "100k context" where it said "97K context" (rendered: scratch/review_check.py). The plan's
   "keep everything else as S10 left it" arguably keeps the *wording* only for K-whole values; the
   pinned case test_maya_quants.py:333-334 is 64K so nothing breaks, but the REPORT's table row
   (REPORT-s12-dashboard-nits.md:21 "unchanged") overstates, and no test pins the setup card at a
   whole-M context. Same improvement, different card than the nit named - either say so in the doc or
   gate `ctx_words` behind the pretty-name path.
2. **(Low) Report prose off by one cell**: REPORT-s12-dashboard-nits.md:50 "at box 75 the header and
   every row are exactly 75 wide" - measured header 75, rows 74 (rows are `70+vw`, setup_dash.py:380-389;
   header `71+vw`, :408-409). The code is fine (everything fits); only the claim is wrong.
3. **(Info) `ctx_words` "mirrors `ctxfmt` exactly" is true only for power-of-two contexts**
   (setup_look.py:192-201 vs serve/web/lib.js:10-11): JS groups thousands in the K/M branches, so 12964864
   renders "12,661K" on the web and "12661K" here. Also JS `ctxfmt(0)` -> "0" while Python would say "0M" -
   unreachable, since `s.get("context") and ...` (setup_look.py:219) skips a zero/absent context. No
   realistic context diverges; tighten the claim or match the grouping if a non-power-of-two context ever
   ships.
4. **(Info) Fallback chain differs from the web's on pre-pretty servers**: card is name -> label -> raw
   model id (setup_look.py:217) while `modelLabel` is pretty -> `model_label` -> words of the id
   (lib.js:176-178), and `/metrics`' engine block does carry `model_label` (serve/server.py:5532) that a
   pre-pretty server would still report. The REPORT's table (:20) documents the id as intended ("as
   before"), so this is only a parity gap against old servers - worth a line in MONITOR.md if that
   matters.
5. **(Info) Checked, not a defect**: f2b537df0's "Force-added: REPORT-*.md rides in the ignore list" was
   verified true - `git check-ignore --no-index` says `REPORT-*.md` and `REVIEW-RESULT.md` are excluded by
   lines 28/42 of the **common** repo's `.git/info/exclude` (invisible from the worktree's `.git` file and
   absent from .gitignore; the sibling reports are untracked by design in the other worktrees, this branch
   simply chooses to track its own). The same force-add applies to this file.
6. **(Info) Consistent-but-worth-knowing**: `setup_dash.ctxfmt` still says "1024K" on the Context card,
   the quota lines and the reload banner (setup_dash.py:90-91) while the card above them now says "1M" -
   the report's open question 1 owns this, and the plan's "keep everything else as S10 left it" makes it
   the right call for this step.

## Not run / limits

- Only the plan-named module was executed (`tools/test_setup_tui.py`, one at a time); `test_setup_dash.py`
  and `test_maya_quants.py` were reviewed statically and their key assertions re-checked by direct render
  in `scratch/review_check.py` (gitignored), not executed.
