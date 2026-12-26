MERGE-WITH-NITS

# Review - model-pages-link-142 (second pass, after the FIX-FIRST fixes)

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree; change is documents and Python doc tests only).

Diff reviewed: `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (24 files, docs + tools only - no engine, CUDA or HIP code, no `serve/qfn_engine.py` change). This pass re-verifies the fixes for the first review's `4e8c7f556c` (FIX-FIRST) against `FIX-REPORT.md` (`817a4c956c`), on top of the original coder commits.

## Plan conformance

1. README.md links every model in the top list and in "Tested on"; Ling-3.2-air and ERNIE-5.5-Flash added to the top list - done (2472d23c1a). Re-verified: `README.md` differs from `ref/README.md` only by linkification of the model names plus the two added top-list names (including the released Glimmer row ticks); ticks unchanged.
2. docs/MODELS.md shrunk to comparison table + shared parts + one-paragraph-per-model links; facts moved to pages, nothing lost - done (abd81484bc, plus fix 6374e9bbc9). The first review's two lost DeepSeek figures are restored at docs/models/deepseek-v4.1-flash.md:50-51, matching the pre-shrink text at `abd81484bc^:docs/MODELS.md:152` (UD-IQ2_XXS 13.9 / 23.4 on four Tesla T4, Maya-S 14.4 / 22.9; GPQA-Diamond without thinking 155 of 198, Maya-S 145). The extra AMD page-file fact restored with its link (docs/models/deepseek-v4.1-flash.md:72-74; target verified at docs/AMD_SAGUARO.md:471-478). No `MODELS.md#` links remain outside REPORT/REVIEW/FIX files; all 11 pages present with the same eight `## ` headings in the same order.
3. Test in tools/: every README-table model has a page, every page linked, relative links/anchors work - done (367c65b7ed, tools/test_model_pages.py: 3 tests, pass). The first review's test-strength nit is fixed (aa851576cf): every ticked "Tested on" row and every top-list entry must itself carry a `docs/models/` link (tools/test_model_pages.py:50-68), not just the linked-set comparison.
4. docs/NEW-MODEL-CHECKLIST.md: page before release; engine move updates page and SPEEDS.md - done (367c65b7ed, docs/NEW-MODEL-CHECKLIST.md:84-88 and 96-101).
5. Pages read as a user: same headings/words - done (c7e4fb65c4), re-verified above.

## Findings

### Nits (neither blocks the merge)

- Low - the note on the dropped Inkling two-card assertion overstates what happened. FIX-REPORT.md:56-57 and the comment at tools/test_docs_new_engines.py:54-57 say the page carries only the one-card figure and the two-card figure is SPEEDS.md's "(checked above)". In fact docs/models/inkling-2-mini.md:14 carries a two-card figure (2x Tesla T4 72.3 / 1456 - a different, newer measurement than the old MODELS.md figure 51 / 1100 at families/ik2.py:78), and the SPEEDS.md loop at tools/test_docs_new_engines.py:50 does not assert `IK2F.MEASURED[2][0]` (51). The old MODELS.md check was already accepted as droppable by the first review (MODELS.md no longer carries speeds, and 51 is still asserted in CHANGELOG.md), so this is wording only: correct the comment/FIX-REPORT wording so a future reader does not trust it as a repoint.
- Low - FIX-REPORT.md:11,13 calls the two restored DeepSeek figures "verbatim"; they were split from one semicolon sentence into two sentences with a colon added (docs/models/deepseek-v4.1-flash.md:50-51). The numbers and qualifiers are identical to `abd81484bc^:docs/MODELS.md:152`; cosmetic only.

## Checks run (CPU only, one module at a time)

- `python -m unittest tools.test_readme_models` - 1 test, OK
- `python -m unittest tools.test_model_pages` - 3 tests, OK
- `python -m unittest tools.test_models_doc` - 7 tests, OK
- `python -m unittest tools.test_docs_new_engines` - 7 tests, OK

No CUDA build and no HIP check owed: the changed files are Markdown and Python doc tests only; no file with a HIP part and no CUDA target was touched, so there was nothing to build or syntax-check. No GPU tests owed for the same reason; none run and none left for the manager.

Other checks: no paths outside the repo in changed files; no secrets; no code, locks, threads or stdout interleaving touched; D-069 clean (card names in the pages are measurements on named machines, not product-name decisions); the `tools/test_models_doc.py` and `tools/test_docs_new_engines.py` repoints keep the same assertions against the model pages, with only the two already-accepted drops (MODELS.md speed checks) noted above.

## GPU tests for the manager

None owed - documents and doc tests only.
