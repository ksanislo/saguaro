# REPORT - C5: CHANGELOG "### Saguaro 1.2.14 (unreleased)" - the lines for what dev merged since 1.2.13

Branch `saguaro/q1-c5-changelog-1214`, base `aef295ff3` (dev at plan time; the section and VERSION 1.2.14-dev
already existed there). Docs-only change: one commit, no GPU, nothing outside the worktree.

## What changed

`CHANGELOG.md`, the 1.2.14 section only (commit `eef1d48ad`, 32 insertions, 1 deletion):

- **Headline fixed** (the section's first line, 288 chars, limit 300): from "Inkling drafts on the Mac, prices for
  every model, and fixes." to one sentence covering every item below - Mac drafting, prices for every offered model,
  the server's recovery after failed engine starts, setup keeping reasoning effort, cached_tokens within the prompt,
  SETTINGS.md covering the Qwen4 engine, and the new llama.cpp accuracy tool.
- **One user-facing line each** for the merges the plan names, in the file's style (bold lead, what changed for the
  user, measured numbers only from the branches' reports), grouped under bold headings:
  - **Prices** (p1, merge `bbf5307d6`): the sidebar's Saved line now prices every family the setup offers -
    data/api-prices.json as of 2026-12; MiniMax-M3.1-Flash 0.075/0.0075/0.3 -> 0.15/0.015/0.6 per 1M (MiniMax's own
    page; the old figures were OpenRouter's half-price window), Hy4-Flash 0.07/0.003/0.281, Inkling-2-Mini
    0.06/0.012/0.24, ling-3.2-air and ernie-5.5-flash-preview added, DeepSeek kept at its first-party 0.15/0.003/0.6
    (peak 2.0) over OpenRouter's promotional 0.02; the test pins every served name to exactly one entry.
  - **Server and setup** (f2, merge `d5f786e24`): recovery after failed engine starts - the P40 12-04 shape (card
    held, all three QFN restart tries failed, permanent 503 "the model is starting" until a manual restart, empty
    body after kill -9); now a clean 503 naming the reason with the 30 s back-off (`SAGUARO_START_RETRY_S`, 0
    disables), the failed QFN restart keeps the last context, and a driver death mid-answer is a clean 503.
  - **Server and setup** (f3, merge `650f6023d`): one bullet for its four fixes - reasoning_effort kept on a setup
    again; build.sh picks the host compiler CUDA 12.x takes (g++-12; the P40's CUDA 12.0 on Ubuntu 24.04) instead of
    nvcc's mid-compile "unsupported GNU version"; usage's cached_tokens clamped to prompt_tokens at the source (the
    Mac's Inkling engine claimed 86 reused for a 25-token prompt); the bit-exact CPU parity tests skip with a clear
    message when the engine's and ggml's ISA levels differ.
  - **Docs and tools** (d2/d3, merges `7527a147c` + `58de6db57`): SETTINGS.md's new "Qwen4-35B-A3B (runtime
    engine)" section - the driver's command line, its user-facing knobs, every SAGUARO_Q36_* / SAGUARO_Q4M_* name
    (the split and pipeline knobs included) - plus the SAGUARO_START_RETRY_S row, and the test that requires a row
    under the exact name for every name in the engine's sources.
  - **Docs and tools** (k2, merge `736242250`): tools/accuracy/vs_llamacpp.py - teacher-forced next-token
    distributions over the fixed ~2K/~16K-token set (the method behind GitHub #1's KLD 0.018 / 94.6 % same-top vs
    the llama.cpp Q8_0 reference) plus the attribution mode (one run per suspect switch), alignment proven before
    scoring.
- The **Mac** group (Inkling 2 Mini drafting, community contribution) was already in the section - left untouched,
  as the plan says ("the Mac's Inkling drafting is already there"). Its headline clause is kept.

Number sources: p1/f2/k2/d2 reports recovered from git history into `scratch/report-*.md` (they were dropped from
dev by `d25d4af8f`, `1261d5156`, `a1f739b83`; untracked, scratch only). f3 has no report file on its branch - its
facts come from the five f3 commit messages (`88aaf9d60`, `f8388bddf`, `04cfdd36c`, `a4bda684f`, `9a0f7a5ab`),
which the plan's base carries. No number was invented; nothing measured is quoted that the branches did not report.

## Files

- `CHANGELOG.md` - the only tracked change (commit `eef1d48ad`).
- `scratch/report-p1.md`, `scratch/report-f2.md`, `scratch/report-k2.md`, `scratch/report-d2.md` - recovered
  references, gitignored, not committed.
- No engine, serve, tools or docs code touched; `serve/qfn_engine.py` owes no re-extraction (nothing extracted was
  edited).

## Tests run (CPU only, one module at a time, /opt/llm/saguaro/.venv/bin/python 3.13.5)

The plan names "tools/ + serve test_update". Read as: `serve/test_update.py` (the named module - it reads the
CHANGELOG's top heading against VERSION) plus the one tools test that reads CHANGELOG content:

1. `python -m unittest serve.test_update -v` - **17 tests, OK** (0.79 s), including
   `test_version_file_is_the_changelog_s_release` (VERSION 1.2.14-dev <-> the top `### Saguaro 1.2.14` heading, the
   regex the edit had to keep matching - it does) and the summary/first-sentence parsing.
2. `python -m unittest tools.test_docs_new_engines -v` - **7 tests, OK** (0.04 s): the CHANGELOG-reading checks
   (setup ids, the measured speeds the CHANGELOG and MODELS.md must still quote, links, no upstream names) all pass
   with the new lines in place - the edit adds lines and removes none, so no quoted figure moved.

No other test module was run (the plan names none; the remaining CHANGELOG-mentioning tools tests - test_changed,
test_rename_upstream - use CHANGELOG.md only as a fixture path, not content). No GPU: nothing built or run on a
card, no nvidia-smi.

## GPU tests left to the manager

None for this change - docs only, no GPU code. (The k2 branch's card runs - build on the tokenizer box, ref/ref-vs
--exec, run + attribution - are listed in the k2 branch's own report and are unchanged by this changelog pass.)

## Open questions / notes for the manager

1. **f2/d2/d3 were merged before the v1.2.13 tag**, not inside `v1.2.13..saguaro/dev`: dev's first-parent chain has
   `d5f786e24` (f2), `7527a147c` (d2), `58de6db57` (d3) below `0abf9afb9` (v1.2.13), so the plan's premise that the
   range lists them does not hold literally. They got no line in the 1.2.13 section either (checked: it covers the
   Qwen4 split/pipelining, Mac pictures/context, Inkling 3.4x, Pascal, docs/CI only), so per the plan's enumeration
   they are announced here in 1.2.14 - i.e. changes that shipped in 1.2.13 are first documented in 1.2.14's notes.
   If they should instead be back-ported into the 1.2.13 section, that is a small edit; I followed the plan.
2. **dev has moved since the plan was written** (`saguaro/dev` is now `447eaf80f`): the a3 merge
   (`155e26575`, the MMQ row-table over-read audit - fixes in engines/qfn's prefill, src/ds4/ds4_iq.cu and the
   src/hy4 copy, SAGUARO_DS4_MMQ_IDS_PAD default 512) and docs/NEW-MODEL-CHECKLIST.md. Neither is in the plan's
   enumeration, so neither has a line; I did NOT fast-forward the branch (it stays at plan-base + one commit, so
   the diff is exactly the changelog). If the manager wants a3 covered - it is the latent over-read class the 1.2.12
   MMQ-pad line announced for Qwen4, now audited across the engines - that is one more bullet plus a headline tweak.
3. **"One user-facing line each" read as one bullet per merge**: f3's four fixes are one bullet (semicolons, the
   file's own dense-bullet style), d2/d3 one bullet. Splitting f3 into four bullets was considered and refused -
   the plan lists f3 as one merge.
4. **The d2/d3 bullet quotes no name count**: d2's report says 47 names documented, but d3 then added 10 rows (the
   nine SAGUARO_Q36_* split/pipeline knobs + SAGUARO_START_RETRY_S), so the bullet says "every ... name the engine
   reads" instead of a stale figure.
5. **Headline length**: 288 chars (limit 300), one physical line like the 1.2.13 headline; it keeps the old
   headline's "Inkling drafts on the Mac ... prices ... and fixes" spine so the diff reads as a fix-up, per the plan.
6. The p1 line's "A test pins every served name to exactly one entry" is the branch's OfferedFamilies test
   (serve/test_savings.py); the f3/d2-d3/k2 lines' test mentions are likewise the branches' own - none were run
   here beyond the two modules above.