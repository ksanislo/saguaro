# FIX-REPORT - model-pages-link-142 review fixes

Fixes for `REVIEW-RESULT.md` (base `4e8c7f556c`), one commit per fix, CPU only.

## Findings

### High - fact loss in step 2: two DeepSeek figures lost in the MODELS.md shrink

Fixed, commit `6374e9bbc9` (`docs/models/deepseek-v4.1-flash.md`, "The files"):

- Restored, verbatim: "UD-IQ2_XXS on four Tesla T4: 13.9 tok/s for one chat, 23.4 for four
  together (Maya-S 14.4 / 22.9)."
- Restored, verbatim: "GPQA-Diamond without thinking: 155 of 198 (Maya-S 145)."
  (Put on the page, not SPEEDS.md, whose DeepSeek column is empty; the page's Speed bullet
  still quotes the separate GSQ-RCO IQ2_XS figures.)

Audit's full result (re-checked here, fact by fact, against the pre-shrink
`docs/MODELS.md` at `abd81484bc^` vs. the page, `docs/SETTINGS.md` and
`docs/AMD_SAGUARO.md`). The original `REPORT-model-pages-link-142.md` claim that the audit
added everything missing was inaccurate for the two figures above; that is the only loss
found, and the original report's open questions (UD-Q8_K_XL / UD-IQ1_M size differences)
did not cover them:

- Survive on the page: pinned prompt encoder, UD/Maya/EXL3/abliterated file table and
  sizes, defaults, 92.6% Maya-S next-token match, expert placement / NVMe, DSpark drafter
  (8 GB), vision tower / `--no-vision`, context menu, parallel gains x1.57 / x1.26,
  conversation keeping, thinking levels, Turbo, EXL3-on-AMD and abliterated-on-AMD limits.
- Survive in `docs/SETTINGS.md`, which the page links generically: load cache drop
  (`SAGUARO_DS4_LOAD_DROP_CACHE`, SETTINGS.md:1882), Engram prompt read-ahead
  (SETTINGS.md:2042), locked Engram / explicit RAM residency (SETTINGS.md:1346),
  direct reads (SETTINGS.md:1947-1960), routed prompt experts on AMD
  (`SAGUARO_DS4_EXPERT_MMQ`, SETTINGS.md:2319).
- One further fact was in `docs/AMD_SAGUARO.md` (page-file on a Windows Strix / Gorgon
  Halo, SETTINGS-adjacent :471-478) but unlinked from the page; restored in the page's
  "Where the experts live" with a link to `AMD_SAGUARO.md` in the same commit.
- Not changed: the pre-existing size discrepancies already disclosed as open questions in
  `REPORT-model-pages-link-142.md` (UD-Q8_K_XL download 508 GB on the page vs 467 GB in
  the old section; UD-IQ1_M hold ~140 GB vs ~150 GB; UD-IQ3_S hold ~262 GB vs ~270 GB).
  They were not part of the FIX-FIRST finding, and the pages were taken as authoritative
  there; changing them needs a check against the setup's tables, not a restore.

### Low - test coverage nit (`tools/test_model_pages.py`)

Fixed, commit `aa851576cf`. `test_every_model_of_the_readme_table_has_a_page` now also
asserts that every data row of the "Tested on" table (a row with a tick) itself carries a
`docs/models/` link, and that every entry in the top list's model line is a `docs/models/`
link. A row or entry naming a model in plain text with no link now fails, where the old
linked-set comparison would have passed. The shipped README is fully linked; no README
change needed.

### Low - dropped assertion, repointed (`tools/test_docs_new_engines.py`)

Not a weakening, and no assertion restored, per the review. Noted, commit `b201fab5c4`:
a comment at the repointed Hy4/Inkling page checks now states it is not a straight
repoint - the old check also asserted these figures in `docs/MODELS.md` (dropped, because
MODELS.md no longer carries speeds) and the Inkling two-card figure on its page (the page
carries only the one-card figure; SPEEDS.md carries the two-card one, checked above).
`REPORT-model-pages-link-142.md`'s description of this as a straight repoint is corrected
by this note.

## Tests run (CPU only, one module at a time)

- `python -m unittest tools.test_readme_models` - 1 test, OK
- `python -m unittest tools.test_model_pages` - 3 tests, OK
- `python -m unittest tools.test_models_doc` - 7 tests, OK
- `python -m unittest tools.test_docs_new_engines` - 7 tests, OK

No CUDA build and no HIP check owed: only documents and Python doc tests changed, no
changed file has a HIP part and no CUDA target was touched. No GPU tests owed for the
same reason; none run, and none are left for the manager.
