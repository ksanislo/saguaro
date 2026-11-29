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

(filled in as steps 2-3 complete)
