# REPORT - model-pages-b-142

Plan: PLAN-model-pages-b-142.md (base saguaro/q1-merge-142b). Five user-facing model pages, docs only, no engine
code. Done; six commits, one per page plus this report.

## What changed

Five new pages under `docs/models/`, each following ref/glimmer.md's pattern (same headings, same order, plain
words, 87-103 lines): what the model is, what to know first (machines, pictures/text, one speed line), the licence
with its notice, the files the setup offers (sizes, the default), where the experts live, context, several cards,
thinking and sampling, not supported yet, links back to ../MODELS.md and ../../README.md.

| File | Lines | Commit |
| --- | ---: | --- |
| docs/models/qwen3.8-flash-next.md | 96 | e0de00da30 |
| docs/models/qwen4-35b-a3b.md | 103 | cb5423e57e |
| docs/models/inkling-2-mini.md | 88 | 9da482f1d0 |
| docs/models/ling-3.2-air.md | 87 | 8f9c4fbdeb |
| docs/models/ernie-5.5-flash.md | 88 | 9b0c1a80e1 |

Lines are `wc -l` after the review fixes (FIX-REPORT.md); the commits are where each page landed. (The first
report counted qwen3.8-flash-next.md by content lines - 94, the file having no trailing newline - while the other
four used `wc -l`; now all five are `wc -l`.)

Nothing else was touched: README.md and docs/MODELS.md are untouched (model-pages-link-142 does the links), no text
was moved or deleted, no engine details carried over (the pages link to SETTINGS.md, TUNING.md, METAL.md,
AMD_SAGUARO.md, WINDOWS.md, P100-TESTING.md, SETUP.md, INKLING2.md, INKLING2-MINI.md, LING.md, ERNIE55.md instead).
No word "new" and no version history on any of the five pages (checked by grep -w; the ERNIE page's one
functional use - "its next turn reads only its new tokens" - was reworded after the review, see FIX-REPORT.md).

## Sources

Per the plan: docs/MODELS.md's sections; the models' own documents (INKLING2-MINI.md, LING.md, ERNIE55.md);
docs/USING.md, docs/SETUP.md; and the CODE - families/qfn.py, qwen4.py, ik2.py, ling.py, ernie.py,
tools/maya_quants.py (MODEL_DEFAULTS, QFN_QUANTS, ERNIE_QUANTS, IK2_STRATA), saguaro.py's menus and steps
(set_up_qfn / qwen4_choice / set_up_ernie / ernie_recommended_context / ik2_model_step), serve/frontend.py's
effort maps, and the manifests tools/qfn/download.json, tools/qwen4/models.json, tools/ik2/download.json,
tools/ling/download.json, tools/ds4/download_ernie55.json. Speeds only from ref/SPEEDS.md and ref/BENCHMARKS.md
(both identical to the docs/ copies for these five models' cells); each page links ../SPEEDS.md - the ERNIE page
links ../BENCHMARKS.md, because ERNIE has no SPEEDS.md column (its rows are the community P40 reports there). One
figure is from neither file: the Qwen4 page's "one Tesla T4 with 70 % of them in pinned RAM writes 43.6 tokens/s"
is docs/MODELS.md's Qwen4 figure (also quoted in SETUP.md and CHANGELOG.md), with its machine; the 1x-Tesla-T4
Qwen4 cell in SPEEDS.md / BENCHMARKS.md is empty. The page names MODELS.md beside the figure.

## Text vs code (the code is right; the pages follow the code)

1. **Inkling's Strata pack sizes.** MODELS.md's at-a-glance row says "10.5 / 14.4 / 19.4 GB";
   tools/ik2/download.json pins 10.5 / 14.3 / 19.3 GB (SQ-10 10,471,526,400 B; SQ-15 14,348,316,672 B;
   SQ-20 19,346,685,952 B). INKLING2-MINI.md agrees with the code. The page uses 19.3 / 14.3 / 10.5.
2. **Qwen4's n-gram table sizes.** MODELS.md's Qwen4 prose says "21.8 GB for UD-Q6_K_XL and UD-Q8_K_XL";
   tools/qwen4/models.json shows UD-Q6_K's table is also 21.8 GB (and its download 50.9 GB, as MODELS.md's ladder
   table says). The page says "21.8 GB with UD-Q6_K and above".
3. **ERNIE's context default.** ERNIE55.md §2's example config shows `--max-context 131072`; the code
   (families/ernie.py DEFAULT_CONTEXT 32768, saguaro.py ernie_recommended_context) recommends the largest offered
   context whose worst-case caches fit the PC's VRAM + RAM beyond the quant's files, else 32768. The page states
   the rule, not a number.
4. **ERNIE's files are not downloadable yet.** tools/ds4/download_ernie55.json lists every quant with empty
   "files"; saguaro.py's ernie_model_step refuses and tells the user to put the shards in a folder
   (`--model-dir`). The page says so in its first bullet and in "Not supported yet" - until the files are pinned
   that bullet and item need rewriting.
5. **Inkling's two-T4 figures.** ref/SPEEDS.md / ref/BENCHMARKS.md give 72.3 / 1456 for "tensor parallel 2, 128K
   context, no drafting"; INKLING2-MINI.md's own two-card row is ~51 / ~1100 (the split, 131K). The plan says
   speeds come only from SPEEDS.md / BENCHMARKS.md, so the page quotes 72.3 / 1456; the two documents describe
   different two-card layouts and may want reconciling by whoever owns those files.
6. **METAL.md anchors.** MODELS.md (and now these pages, following it) link METAL.md#qwen4 and METAL.md#inkling;
   docs/METAL.md carries both anchor tags (line 27 `<a id="qwen4"></a>`, line 115 `<a id="inkling"></a>`), so they
   resolve. (This note first said they did not: a link/anchor check by script - every relative link and anchor on
   the five pages against heading slugs and `<a id>` tags - resolves both METAL.md anchors.)
7. **The QFN Turbo skip (MODELS.md:466).** MODELS.md's Qwen4 section says "no live Turbo (the engine skips no
   experts)". The code says otherwise: the QFN engine applies the live per-request Turbo's expert skip - its s1
   residency-table skip (engines/qfn/src/program/generate.cpp prints "INFO turbo_skip=1" at load, and
   engines/qfn/src/core/verify.cpp's TurboRoute carries the skip rows) - and reports it over the pipe
   (serve/server.py's turbo_skip_supported), so the page offers the Skip choice (serve/web/turbo.js,
   serve/web/chat-view.js; hidden only for a QFN from before the skip build). Both Qwen pages carried MODELS.md's
   stale claim and strengthened it ("the page hides the Skip choice" is in no document); their bullets are
   rewritten to what the code does. MODELS.md itself stays untouched (plan item 4).
8. **Inkling's AMD pick floor (MODELS.md:54, SETUP.md:130, AMD_SAGUARO.md:16).** Those three say the setup
   recommends Inkling 2 Mini on "one 16-23 GB AMD RDNA 3 / 4 GPU". The code's floor is 12 GB: families/ik2.py's
   AMD_MIN_GB = 11.0 ("a 12 GB AMD card as the driver reports it") and its amd_unsupported() wants one RDNA 3 / 3.5
   / 4 card of 12 GB or more, and saguaro.py's pick takes exactly one such card under 24 GB where no QFN quant runs
   (QFN needs 15 GB or more: families/qfn.py's MIN_VRAM_GB) - so the pick range is 12-23 GB, not 16-23. The page
   says 12-23 GB, matching its own intro bullet. The three documents are outside this job's scope; AMD_SAGUARO.md's
   own sentence contradicts the 16 GB floor (a 16 GB card with 96 GB of RAM gets Qwen3.8-Flash-Next there).

## Tests run and results

None. The plan names no test modules and the change is documents only - no code, no build, nothing to run.
Checks done instead: every relative link target exists (MODELS.md, SPEEDS.md, BENCHMARKS.md, README.md,
P100-TESTING.md, WINDOWS.md, METAL.md, AMD_SAGUARO.md, SETTINGS.md, SETUP.md, TUNING.md, INKLING2.md,
INKLING2-MINI.md, LING.md, ERNIE55.md, LICENSE.qwen-community-1.0, LICENSE.qwen4, LICENSE.ernie55); the page
headings and order match ref/glimmer.md; line counts are inside 60-130; no "new", no version numbers (grep).

## GPU / HIP / CUDA

Nothing to check: the change touches no source file, so there is no HIP part (no file changed needs a HIP syntax
check) and no CUDA target was built. No GPU was run - none is owed: **a card run has nothing to show for this
change**, it is five markdown files. The manager owes no card run for this branch.

## Open questions

1. ERNIE page: when download_ernie55.json gets its pinned files, the "not downloadable yet" bullet and the matching
   "Not supported yet" item must be rewritten (and the download sizes added).
2. The MODELS.md at-a-glance Inkling sizes (14.4 / 19.4) differ from the manifest (14.3 / 19.3) - MODELS.md is not
   this job's to touch; model-pages-link-142 or a docs fix should correct it.
3. The Inkling two-T4 layout name ("tensor parallel" in BENCHMARKS.md vs "the split" in INKLING2-MINI.md) - left
   as the sources say; not this job's to reconcile.