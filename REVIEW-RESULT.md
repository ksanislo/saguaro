# Review: P13 - hardware names instead of host names in public files (git diff 44df46fc..HEAD)

**Verdict: MERGE** - all ten `mortar` mentions now read as "the 9070 XT box" with the meaning, the dates and the
numbers kept, the change is provably comments and docstrings only (no non-comment code changed anywhere in the
diff), the grep the plan opens with is empty, the six named modules are green with exactly the report's counts,
and nothing else was touched. Nothing to fix; the notes below are informational.

**Is any meaning lost?** No. Every site keeps what was being said about the 16 GB RX 9070 XT card/box; the
word-level diffs are only the name swaps listed below. **Is any non-comment code changed?** No - verified
token-by-token (method under "What was checked").

## Findings, by severity

**High / Medium / Low: none.**

## Info (documented, accepted, no change requested)

1. `serve/test_server.py:3178` and `:3209` were edited (docstring + comment) but are not in the plan's Run-ONLY
   list, so the module was not run - the coder said so (`REPORT-p13-host-names.md:53-55`). Fine: both edits are
   comment/docstring-only (signature check below) and the file parses clean.
2. The plan's "One commit." holds for the pass itself: `d385db116` carries exactly the eight files of the
   report's table, and the report got its own commit (`efac42c68`) as in house precedent (e.g. `9ddbd6692`).
   No Co-Authored-By / Claude-Session / Assisted-by lines in either commit.
3. `tools/qfn_fit.py:41` "the 9070 XT box's Monitor" - the Monitor was already an unnamed tool at base (the same
   comment block's `:45` cites "the plan's '2.8 GB' Monitor line"), so attributing it to the box keeps the
   meaning; the report flags it itself (`REPORT-p13-host-names.md:59-60`).
4. `REPORT-p13-host-names.md:38` quotes the interpreter path `/opt/llm/saguaro/.venv/bin/python` - the one
   out-of-repo path the diff adds, in a report line, with precedent (`docs/DIVERGENCE.md`). No secrets anywhere
   in the diff.
5. No other host names were searched (plan names only `mortar`, report says so). The remaining capitalized
   name nearby, "Strata's figures" (`docs/INKLING2-MINI.md:57`), reads as the upstream vendor, not this host.

## The ten mentions, as they now read at HEAD

`docs/INKLING2-MINI.md:59` (mortar -> the 9070 XT box's), `serve/test_inkling2_frontend.py:282`,
`serve/test_new_engines_ui.py:337`, `serve/test_server.py:3178`, `serve/test_server.py:3209` (comment),
`tools/qfn_fit.py:41` (comment) and `:291`, `tools/test_docs_new_engines.py:59`,
`tools/test_setup_ik2.py:533` (all -> the 9070 XT box), and `tools/test_setup_amd.py:187`
("mortar's RX 9070 XT beside an iGPU" -> "the RX 9070 XT beside an iGPU" - the card stays identified).

## What was checked

- `git grep -inE 'mortar' -- . ':!CHANGELOG.md'` is empty at HEAD; `CHANGELOG.md` contains no mention either and
  is not in the diff; no filename contains the word (nothing to rename).
- `scratch/p13_review.py`: per edited .py file, tokenized base vs HEAD and compared the code signature (comments
  removed, docstrings replaced by a placeholder) - identical for all seven files, so no non-comment code changed;
  every differing token is a COMMENT or a STRING starting at an `ast` docstring position; the whitespace- and
  comment-marker-normalized word diff of each file shows only the ten intended swaps. The max line length of
  every file is unchanged and no changed line has trailing whitespace; the re-wraps all fall at word boundaries
  (the markdown re-wrap in `docs/INKLING2-MINI.md` is a soft break inside the same paragraph).
- Generated file: `serve/qfn_engine.py` is not in the diff and holds no `mortar`/`9070 XT box` mention;
  `tools/saguaro/extract_qfn_engine.py` does not reference `tools/qfn_fit.py` (its source is
  `engines/qfn/serve/server.py`), so there was nothing to re-extract - the report's reasoning is right.
- Locks / threads / stdout interleaving and the feature-OFF byte-identical requirement have no surface here:
  no executable code changed at all.
- The six named modules, run one at a time with `/opt/llm/saguaro/.venv/bin/python`:
  `tools.test_docs_new_engines` 7 OK, `tools.test_qfn_fit` 47 OK, `tools.test_setup_amd` 35 OK,
  `tools.test_setup_ik2` 54 OK, `serve.test_inkling2_frontend` 22 OK, `serve.test_new_engines_ui` 38 OK -
  exactly the report's counts. The reworded docstrings are inert (no assertion reads them, and test method names
  are unchanged); `git grep` finds no other file quoting the reworded strings (`ab-runs/r7`, "expert in its own
  codec").
