# Review - model-pages-link-142

FIX-FIRST

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree; change is documents and Python doc tests only).

Diff reviewed: `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (22 files, docs + tools only - no engine, CUDA or HIP code, no `serve/qfn_engine.py` change). Merges first done as planned: 84145ca588 (a-142, 4 pages) and 96655b590b (b-142, 5 pages, --no-ff); all 11 pages present.

## Plan conformance

1. README.md links every model in top list and "Tested on", Ling-3.2-air and ERNIE-5.5-Flash added to top list - done (2472d23c1a). Verified: `README.md` differs from `ref/README.md` only by linkification of the model names plus the two added top-list names; table ticks unchanged.
2. docs/MODELS.md shrunk to comparison table + shared parts + one-paragraph-per-model links; facts moved to pages, nothing lost - NOT DONE (see High 1). The three `MODELS.md#` repoints the report lists were checked, but other `MODELS.md#` links were also repointed (docs/SETTINGS.md:2666,2799, docs/SETUP.md:100,199, docs/TUNING.md:107, CHANGELOG.md:3048); no `MODELS.md#` links remain outside REPORT/REVIEW files.
3. Test in tools/: every README-table model has a page, every page linked, relative links/anchors work - done (367c65b7ed, tools/test_model_pages.py: 3 tests, pass). Weakness: Low 2.
4. docs/NEW-MODEL-CHECKLIST.md: page before release; engine move updates page + SPEEDS.md - done (367c65b7ed, docs/NEW-MODEL-CHECKLIST.md:84-88, 96-101).
5. Pages read as user: same headings/words - done (c7e4fb65c4). Verified independently: all 11 pages in docs/models/ carry the same eight `## ` headings in the same order.

## Findings

### High - fact loss in step 2 (docs/MODELS.md -> docs/models/deepseek-v4.1-flash.md)

The old DeepSeek section's UD-IQ2_XXS row carried a measurement and a benchmark result that exist nowhere in the tree after the shrink:

- "On four Tesla T4: 13.9 tok/s for one chat, 23.4 for four together (Maya-S 14.4 / 22.9)" - grep for 13.9 / 23.4 finds no such DeepSeek figure (docs/SPEEDS.md DeepSeek column is empty; docs/models/deepseek-v4.1-flash.md:13-14 quotes only GSQ-RCO IQ2_XS figures). Not in the report's audit list.
- "GPQA-Diamond without thinking 155 of 198 (Maya-S 145)" - grep finds no 155 of 198 anywhere. Not disclosed in the report's open questions (which cover UD-Q8_K_XL / UD-IQ1_M size differences only).

The DeepSeek engine options the report's audit implies were checked (load cache drop, Engram read-ahead, locked Engram, direct reads, routed prompt experts on AMD) do survive in docs/SETTINGS.md (e.g. docs/SETTINGS.md:1882, 2042, 2323), which the page links generically (docs/models/deepseek-v4.1-flash.md:27, 84) - but the two figures above survive nowhere. Plan item 2 says "Nothing may be lost"; the report's claim that the audit added everything missing is inaccurate for these. Restore both figures on the DeepSeek page (or SPEEDS.md, with the page pointing there) and disclose the audit's full result.

### Low - test coverage nit (tools/test_model_pages.py)

`test_every_model_of_the_readme_table_has_a_page` (tools/test_model_pages.py:52-66) compares the set of *linked* page hrefs in the table/top list against files on disk. A "Tested on" row naming a model with no link to its page would not be caught, because the row is simply absent from the linked set. Map each row/top-list name to its page file (or assert every row in the table contains a docs/models/ link). The shipped README is fully linked, so this is a test-strength nit, not a current failure.

### Low - dropped assertion, repointed (tools/test_docs_new_engines.py)

The old test asserted Hy4/Inkling speed figures in both CHANGELOG.md and docs/MODELS.md; the new one asserts them in CHANGELOG.md plus the Hy4/Inkling pages (one figure each) and drops the docs/MODELS.md check and one Inkling figure from the pages. Acceptable now that MODELS.md no longer carries speeds - not a weakening of coverage of the figures themselves, but note it rather than describing it as a straight repoint.

## Checks run (CPU only, one module at a time)

- `python3 -m unittest tools.test_readme_models` - 1 test, OK
- `python3 -m unittest tools.test_model_pages` - 3 tests, OK
- `python3 -m unittest tools.test_models_doc` - 7 tests, OK
- `python3 -m unittest tools.test_docs_new_engines` - 7 tests, OK

No CUDA build and no HIP check owed: no changed file has a HIP part and no CUDA target was touched (documents + Python doc tests only). No GPU tests owed for the same reason; none run.

Other checks: no paths outside the repo in changed files; no secrets; no code, locks, threads or stdout interleaving touched; D-069 clean (card names in pages are measurements on named machines, not product-name decisions).

## GPU tests for the manager

None owed - documents and doc tests only.
