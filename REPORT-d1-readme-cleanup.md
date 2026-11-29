# REPORT - D1 README cleanup (Saguaro 1.2.5)

Docs only: README.md, a few docs pages, and the links between them. No code, no builds, no servers.

## 1. The README as it is (before)

`README.md`, 448 lines. Section by section - length and who it is for:

| # | Section | Lines | For whom |
| --- | ---: | --- | --- |
| 1 | Title, tagline, HF download badges | 13 | everyone |
| 2 | Intro: what Saguaro is, the fork and its lineage | 10 | everyone |
| 3 | Feature bullets (9, long) | 18 | everyone |
| 4 | Quick start (two commands) | 11 | everyone |
| 5 | Supported models: the 6-model x hardware table + quant-picking prose | 26 | everyone (the table), a buyer (the prose) |
| 6 | Quality: how each quant is measured, `tools/quality_score.py`, Maya bench results, DIVERGENCE | 14 | the careful evaluator |
| 7 | How fast is it?: 5 `<details>` benchmark tables (GLM 73 rows, DeepSeek 39, MiniMax, Hy4, Inkling) + Measured on Saguaro + several-chats table | 198 | the careful evaluator - 44 % of the page |
| 8 | Using it: browser UI, Saved line, APIs, Responses API, thinking, pictures, remote, tuning, per-model options | 30 | an installed user |
| 9 | What you need: GPU/OS/RAM/disk table | 13 | everyone before installing |
| 10 | Install: first run, per-OS links, `--import-model`, RAM-pinning note | 20 | an installer |
| 11 | Updating | 6 | an installed user |
| 12 | Something went wrong?: `--report` + 6 fixes | 19 | a stuck user |
| 13 | Support | 7 | everyone |
| 14 | Credits and licenses (Project Maya, Strata, ggml, EXL3, model licenses, fonts, MIT) | 50 | lawyers and the curious - must stay |

What the shape does wrong: sections 6-8 and 10 are pages of extended information in front of the two things a
first-time visitor needs (what it is, install it); the speed tables alone push everything below them off the page.

## 2. Proposed new outline (after)

Learned from `ref/strata-README.md`'s shape (learn, not copy): a short front page with a one-line nav, the
model/hardware tables at a glance, install in a few commands, and every long table behind one link.

Front page of README.md:

1. Title, tagline, badges, one-line nav (Install · Models · Speed · Using it · Help · Credits).
2. What Saguaro is - intro paragraphs, trimmed but every fact kept (lineage, hardware span, six families).
3. Feature bullets - the same nine, tightened to one line each; the numbers they drop are all in the tables below
   or in docs/BENCHMARKS.md.
4. Quick start - the two commands, first run, `--setup`, Windows.
5. Supported models - the 6 x hardware table stays (it is the "at a glance"); the recommendation paragraph stays
   (it names the AMD 12 GB / 16-23 GB runs); the quant-naming and quant-picking prose moves to
   docs/MODELS.md#how-the-quants-are-named, which already has that section.
6. Quality - three short lines + a link: full section moves to docs/MODELS.md (new "Quality" section there).
7. How fast is it? - a few headline numbers + link. The 5 benchmark tables, Measured on Saguaro and the
   several-chats table move to a new **docs/BENCHMARKS.md** (anchors `#how-fast-is-it` and `#measured-on-saguaro`
   live there now).
8. What you need - the hardware table stays (it is the hardware half of the glance).
9. Install - short: the commands again as the path, Windows/AMD/Arc/Mac links, `--import-model` one-liner, the
   RAM-pinning note. The prose moves into **docs/SETUP.md** (already has first-run, import-model, the RAM note).
10. Using it - browser, API endpoints and coding agents in 3-4 short lines; the full section (Saved line,
    Responses API, thinking, pictures, remote, tuning, per-model options) moves to a new **docs/USING.md**,
    keeping the `deepseek-*` anchors that ride on it.
11. Updating - two lines + link to docs/SETUP.md#next-time-and-updating.
12. Something went wrong? - `--report` intro + the 2 most common fixes; the full list moves to a new
    **docs/TROUBLESHOOTING.md**; the `#something-went-wrong` anchor stays in the README (docs/WINDOWS.md links it).
13. Support - stays.
14. Credits / NOTICE / MIT lines - stay in full (plan step 3).
15. Where to go next - a short link list (docs/SETUP.md, MODELS, SETTINGS, USING, BENCHMARKS, TROUBLESHOOTING,
    AMD_SAGUARO, WINDOWS, METAL, INTEL_ARC, CONTRIBUTING).

Nothing is deleted; every moved block keeps its text in one of: docs/BENCHMARKS.md (new), docs/USING.md (new),
docs/TROUBLESHOOTING.md (new), docs/MODELS.md, docs/SETUP.md.

### Links to keep honest

Inbound anchor links found in the repo:

- `README.md#how-fast-is-it` from CONTRIBUTING.md, docs/DGX_SPARK.md (x2), docs/DGX_SPARK_BUILD.md (x2) -> repoint
  to `docs/BENCHMARKS.md#how-fast-is-it`.
- `README.md#what-you-need`, `README.md#something-went-wrong` from docs/WINDOWS.md -> both sections stay in the
  README, links keep resolving.
- README-internal links (`#credits`, `#install`, `#how-fast-is-it`, `#measured-on-saguaro`, `#quick-start`) ->
  retarget with the moves.

Constraints from `tools/test_docs_new_engines.py` (a docs test that reads README.md) that the new README must keep
satisfying: the five setup ids `hy4-flash-maya-s/-xs/-m/-l`, `inkling-2-mini`; the measured-speed forms
`~32`, `~40`, `~51` (or "about n"); the phrases "one AMD RDNA 3 / 4 GPU of 12 GB or more" and
"16-23 GB AMD RDNA 3 / 4 GPU"; the setup ids after `--model ` must be resolvable; HY4/INKLING/MODELS.md/README.md
links must resolve. All of these sit in the model table and the recommendation paragraph, which stay.
(Per the task rules no test module is run; the plan names none. These assertions are checked by grep instead.)

Step 2 will run a small link checker (scratch/) over README.md and the touched docs: every `](path)` /
`](path#anchor)` resolves; anchors checked against the headings/`<a name>` of the target file.

## 3. Results

### The README now (after)

`README.md`, 448 -> 242 lines. Nav line added; front page = intro, nine tightened bullets, Quick start, the
6 x hardware model table + recommendation paragraph, Quality (3 lines + link), How fast is it? (headline
numbers + link), What you need table, short Install, short Updating, short Using it, short Something went wrong?,
Where to go next, Support, Credits (verbatim, 50 lines, MIT + NOTICE lines kept).

### Where the moved text went

| Old section | New home |
| --- | --- |
| How fast is it? - 5 `<details>` tables, Measured on Saguaro, several-chats table (README 99-296) | **docs/BENCHMARKS.md** (new, 200 lines), verbatim; headings `# How fast is it?` + `## Measured on Saguaro` keep the `#how-fast-is-it` / `#measured-on-saguaro` anchors |
| Using it (298-327) | **docs/USING.md** (new, 32 lines), verbatim; its three `<a name="deepseek-*">` anchors ride along; `docs/` link prefixes fixed for its new depth |
| Something went wrong? - the full fix list (371-389) | **docs/TROUBLESHOOTING.md** (new, 21 lines), verbatim, `docs/` prefixes fixed; the README keeps `#report` + the two most common fixes and the `#something-went-wrong` anchor (docs/WINDOWS.md links it) |
| Quality (84-97) | **docs/MODELS.md** `## Quality` (added at the end + TOC entry); `tools/` and `bench/` links re-pathed to `../` |
| Picking-a-quant prose (79-82) + "community quants keep their own names" | **docs/MODELS.md** `## How the quants are named` |
| Install / Updating prose | stayed short in the README; their detail already lives in **docs/SETUP.md** (first run, `--import-model`, the RAM note, "Next time, and updating"), which the README now links |

The verbatim moves were done from `git show HEAD:README.md` with a scratch script; a diff of the old section
against docs/BENCHMARKS.md is empty (only the heading level changed).

### Files changed (both commits)

- `README.md` - rewritten to the new outline.
- `docs/BENCHMARKS.md`, `docs/USING.md`, `docs/TROUBLESHOOTING.md` - new.
- `docs/MODELS.md` - Quality section + picking-a-quant facts + TOC entry.
- `CONTRIBUTING.md`, `docs/DGX_SPARK.md`, `docs/DGX_SPARK_BUILD.md` - the five `README.md#how-fast-is-it` links
  repointed to `BENCHMARKS.md#how-fast-is-it` ("the README's speed tables" -> "the speed tables").

### Link check

`scratch/check_links.py` (scratch, not committed): resolves every relative `](path)` and `](path#anchor)` in
README.md, the three moved docs, docs/MODELS.md, docs/SETUP.md, docs/WINDOWS.md, docs/DGX_SPARK(_BUILD).md,
docs/RESPONSES.md, docs/SETTINGS.md and docs/AMD_SAGUARO.md - files exist, and every `#anchor` matches a heading
slug or an `<a name=...>` of the target: **177 links checked, 1 broken** - and that one (`docs/SETTINGS.md:2034 ->
AMD_MAYA.md`) was already broken before this change (`git show HEAD:docs/SETTINGS.md` has it too), is in a file
this task did not touch, and is left as an open question.

One anchor fixed on the way: the README's old link to
`SETTINGS.md#live-api-prices-live_prices-saguaro_live_prices--off-by-default` had two hyphens where the heading
slug has three (`...---off-by-default`); the moved docs/USING.md copy now resolves.

### Checks run (no test module - the plan names none; no builds, no servers)

- `scratch/check_links.py` as above.
- The README's facts kept reachable: `tools/test_docs_new_engines.py`'s README assertions verified by grep -
  the ids `hy4-flash-maya-s/-xs/-m/-l` + `inkling-2-mini`, the speed forms `~32` / `~40` / `~51` (matching
  hy4_fit's 32 and ik2_fit's 40 / 51), the phrases "one AMD RDNA 3 / 4 GPU of 12 GB or more" and
  "16-23 GB AMD RDNA 3 / 4 GPU" - all present; `Credits` and `Quick start` sections and the model table verified
  identical to the old ones by diff; the recommendation paragraph word-identical; What-you-need differs only in
  the "17.8 tok/s above" row, whose "above" no longer made sense (it now links
  docs/BENCHMARKS.md#measured-on-saguaro).
- No code touched; `serve/`, `tools/`, `engines/` untouched; grep found no code referencing the moved README
  anchors (only the `HY4_MEASURE_DOCS` path "README.md", still valid).

### Open questions

- `docs/SETTINGS.md:2034` links to `AMD_MAYA.md`, which does not exist (pre-existing). Probably meant
  `AMD_SAGUARO.md`; left untouched as outside this task's scope - confirm and fix separately?
- REPORT-*.md is listed in this clone's `.git/info/exclude`, so this report is committed with `git add -f`.

