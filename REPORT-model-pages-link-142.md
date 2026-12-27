# REPORT - model-pages-link-142

Documents only. No engine code, no GPU run, no CUDA/HIP build: no changed file has a HIP part
and no CUDA target was touched. Base: `saguaro/q1-merge-142b` (d4bdf7d066).

## Merges first

- `git merge --no-ff saguaro/q1-model-pages-a-142` (84145ca588): 4 new pages (deepseek, glm, hy4, minimax).
- `git merge --no-ff saguaro/q1-model-pages-b-142` (96655b590b): 5 new pages (ernie, inkling, ling, qwen3.8, qwen4).
  Conflict in the branch-artifact files FIX-REPORT.md / REVIEW-RESULT.md (both branches added/rewrote them);
  resolved by dropping both branches' copies and restoring REVIEW-RESULT.md from the base (201e12e385),
  matching the earlier merge cleanup (3f9fbc2d7c). Net vs base: the 9 pages only.
- All 11 pages present: the 9 above plus the base's `docs/models/nemochonk.md` and `glimmer.md`.

## Step 1 - README.md (2472d23c1a)

- Top list and "Tested on" taken from `ref/README.md` (released text), then every model name linked to
  its `docs/models/*.md` page. Ling-3.2-air and ERNIE-5.5-Flash, previously only in the table, are now
  in the top list too. The base's extra "two newest" sub-paragraph (superseded by the released table) dropped.

## Step 2 - docs/MODELS.md shrunk (abd81484bc)

- Comparison table, "How the quants are named", "Community quants of GLM-5.3-Flash" and "Quality" kept.
  Each of the 11 model sections is now one paragraph linking its page; the `## ` headings are retained
  so existing anchors still resolve. 553 -> 140 lines.
- Fact-by-fact audit (setup ids, sizes, percentages, speeds) of each removed section against its page
  and its own document (GLM5-FLASH, HY4-FLASH, INKLING2-MINI, LING, ERNIE55, METAL, AMD_SAGUARO, TUNING).
  Almost everything was already on the pages. Added what was not:
  GLM: Maya-S24 decode +14%, Maya-M calibration, `--kv-streaming` 512K figures, parallel gains
  (x1.41/x1.35 V100, x1.67/x2.02 Gorgon Halo), DFlash2 gains (+44%/+12% Maya-L, +19% RTX 3090, +9% 8060S);
  DeepSeek: parallel gains x1.57/x1.26 and a SETTINGS pointer; MiniMax: Maya-XS fits a 128 GB PC whole;
  Ling: the `saguaro-ling-3.2-air-<size>.json` config name and `--gguf` in place; Qwen4: engram/ folder
  precisions, DMTP reference numbers (3.99/2.74 vs MTP 1.93/1.82, HumanEval 3.82, Alpaca 2.62),
  Q8_0 KLD 0.036 / 94.0% same top token; ERNIE: RTX 5070 Maya-S figures (~18-20 writing, ~280-350 reading);
  Hy4: the `HY4_AMD_RECOMMENDED` gate, previously only in the comparison table.
- Anchor links to MODELS.md corrected to the model pages: docs/TUNING.md, docs/SETTINGS.md (x2),
  docs/SETUP.md (x2), CHANGELOG.md (1). No `MODELS.md#` links remain.
- `tools/test_models_doc.py` repointed from MODELS.md sections to the model pages (quant names and the
  one "the menu runs from N to M tokens" statement are now checked on the page), plus a test that
  MODELS.md links every page. `tools/test_docs_new_engines.py` speed check now reads the Hy4/Inkling
  pages instead of MODELS.md.

## Step 3 - test (367c65b7ed)

- New `tools/test_model_pages.py` (3 tests): every model in README's "Tested on" table has a page and
  the top list links the same set; every page is linked from docs/MODELS.md; every relative link and
  `#anchor` in every page resolves (GitHub heading slugs).

## Step 4 - docs/NEW-MODEL-CHECKLIST.md (367c65b7ed)

- Section 6: a new model has its `docs/models/<model>.md` page (shared shape) linked from README and
  MODELS.md before its release, with `test_model_pages.py` / `test_models_doc.py` passing.
- New section 8: moving a model to another engine updates its page, the MODELS.md table row and
  paragraph, and SPEEDS.md (re-measured, old-engine rows replaced not appended); README "Tested on"
  re-verified on the new engine.

## Step 5 - pages read as a user (c7e4fb65c4)

- Every page now has the same eight headings in the same order: What it is, The licence, The files,
  Where the experts live, Context, Several cards, Thinking and sampling, Not supported yet
  (added "What it is"/"Several cards" to NemoChonk, "Where the experts live" to GLM, DeepSeek, MiniMax,
  Hy4, Glimmer - dense, no experts - and reordered the rest).
- Intro bullets use the same four labels (Machines, Pictures and text, Speed, The default file);
  speed phrasing normalized to "writing / reading in tokens/s"; first thinking bullet is "**Thinking:**"
  on every page. NemoChonk/Glimmer Context now states "The menu runs from 32768 to 1048576 tokens".

## Tests run (CPU only, one at a time)

- `python -m unittest tools.test_readme_models` - 1 test, OK.
- `python -m unittest tools.test_model_pages` - 3 tests, OK.
- `python -m unittest tools.test_models_doc` - 7 tests, OK.
- `python -m unittest tools.test_docs_new_engines` - 7 tests, OK.

No GPU tests are owed: the change is documents and two Python doc tests, no engine or kernel code.
No CUDA or HIP build needed for the same reason (stated here rather than run).

## Open questions

- `ref/glimmer.md` and `ref/nemochonk.md` (released snapshot) carry newer 1.4.1 speed figures than
  `docs/models/glimmer.md` / `nemochonk.md` (e.g. Glimmer 42/73/80 and NemoChonk 40/54/65 for 1/2/4 chats,
  matching `ref/SPEEDS.md`). The plan only made `ref/README.md` authoritative, so the two base pages
  were left as written; refresh their Speed bullets and `docs/SPEEDS.md` from the released figures if
  the 1.4.1 speeds are to ship.
- Some branch pages quote figures that differ slightly from the old MODELS.md sections
  (DeepSeek UD-Q8_K_XL download 508 GB on the page vs 467 GB in the old section; UD-IQ1_M hold
  ~140 GB vs ~150 GB; Inkling SQ-20/SQ-15 19.3/14.3 GB vs 19.4/14.4 GB). The pages were taken as
  authoritative and the old MODELS.md figures were not re-litigated; worth one check against the
  setup's tables.
