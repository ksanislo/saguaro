# Review: model-pages-a-142

MERGE-WITH-NITS

## Findings

### High

None.

### Medium

None.

### Low / nits

- `REPORT-model-pages-a-142.md:34-36` still states the link check passed; it was run from the wrong base directory (`docs/` instead of `docs/models/`). The three broken links it missed were fixed and re-verified in `FIX-REPORT.md:13-18` and commits `f83ccc213a`, `9ca7088b47`, `2c37f00b2d`; the stale claim is superseded, not a live defect. Updating the report would remove the confusion.
- Hy4 saved conversations: `docs/models/hy4-flash.md:74` follows `docs/HY4-FLASH.md:114` (off unless a folder is named) over `docs/MODELS.md:254` ("no saved conversations yet"). The conflict and reason are recorded in `REPORT-model-pages-a-142.md:83-86`; the linker should pick one wording.

## Re-verification of the prior FIX-FIRST

All three broken relative links are fixed and resolve from their own file: `docs/models/hy4-flash.md:31` (`../../LICENSE.hy4-flash`), `docs/models/minimax-m3.1-flash.md:28` (`../../LICENSE.minimax-m31`), `docs/models/glm-5.3-flash.md:52` (`../../bench/results/MAYA-S.md`). I re-resolved every relative link in all four new pages against `docs/models/`: all 23 targets exist. The Maya-S size nit is also fixed: `docs/models/minimax-m3.1-flash.md:39` now says 122 GB, matching `docs/MODELS.md:222` and `saguaro.py:17726`; no `122.5` remains in `docs/models/`.

## Plan conformance

- 1. Four pages (`docs/models/glm-5.3-flash.md`, `deepseek-v4.1-flash.md`, `minimax-m3.1-flash.md`, `hy4-flash.md`), each with what it is (size, active parameters where named, maker, link), what to know first (machines, pictures/text, one speed line linking `../SPEEDS.md`), licence, the setup's files with sizes and default, where the experts live, context, several cards, thinking and sampling, not supported yet, and links back: done. Heading order matches `ref/glimmer.md`; lengths 81 / 94 / 75 / 76 lines, inside 60-130.
- 2. Sources used (`docs/MODELS.md`, `docs/GLM5-FLASH.md`, `docs/HY4-FLASH.md`, `docs/deepseek-prompt-format.md`, `docs/USING.md`, `docs/SETUP.md`, `families/`, setup menus, `download*.json`); text/code differences listed in `REPORT-model-pages-a-142.md:50-79`, pages follow the code: done. Spot-checked defaults: `families/glm.py:21`, `families/deepseek.py:25` (stale `gguf-q8`, setup's `ds4_default_quant` at `saguaro.py:10415` wins), `families/minimax.py:23` (setup's `choose_mm3_quant` at `saguaro.py:11770` wins), `families/hy4.py:24`; UD-Q8_K_XL 508 GB / ~306 GB hold at `saguaro.py:10336-10349`.
- 3. Speeds only from `ref/SPEEDS.md` / `docs/SPEEDS.md`, each with its machine: done; all eight quoted cells match (`ref/SPEEDS.md:8,11,14`, identical for these models in `docs/SPEEDS.md`).
- 4. No engine details on the pages (links to `GLM5-FLASH.md` / `HY4-FLASH.md` / `deepseek-prompt-format.md` instead); nothing moved or deleted; `README.md` and `docs/MODELS.md` untouched: done. `git diff d4bdf7d066..HEAD --name-status` touches only the four new pages plus `REPORT-model-pages-a-142.md`, `FIX-REPORT.md`, and this review.
- 5. No word "new" (case-insensitive, whole word) and no version history on any of the four pages: done.
- Finish with `REPORT-model-pages-a-142.md`: done (`5bb4f1505c`), with `FIX-REPORT.md` (`b92bf1ac11`) covering the review-fix round.

Rules checked: none touched (no `plans/arch-next/SPEC-saguaro.md` in this worktree; docs-only change). D-069 checked: no code, and no generation/memory/figure decision by card product name was added; product names appear only as measured machines and support lists, as in `docs/MODELS.md`.

## Other checks

- Generated file: `serve/qfn_engine.py` untouched; no code at all changed, so no generated-file rule is engaged.
- Locks, threads, stdout interleaving: not applicable, no code.
- Tests that really exercise the change: not applicable, no code; the link/wording/line-count checks were re-run independently and pass (see above).
- Secrets and paths outside the repo: none found; all links are relative and inside the repo.
- Behaviour with the feature OFF: not applicable, no behaviour changed.

## Builds, tests, GPU

- No code changed: no CUDA build, no HIP syntax check, and no test modules apply (the plan names none). The four pages have no HIP part, so no HIP check is needed.
- GPU tests owed to the manager: none — documents only. No GPU was used.
