# Review: model-pages-a-142

FIX-FIRST

## Findings

### High

- Broken relative links (one directory short) in three pages. From `docs/models/`, `../LICENSE.*` and `../bench/...` resolve under `docs/`, where neither exists; the targets live at the repo root (`LICENSE.hy4-flash`, `LICENSE.minimax-m31`, `bench/results/MAYA-S.md`). The existing pages use the same root-relative pattern from `docs/` (`docs/MODELS.md:41-42,93-94`), so these need `../../`:
  - `docs/models/hy4-flash.md:31` — `../LICENSE.hy4-flash`
  - `docs/models/minimax-m3.1-flash.md:28` — `../LICENSE.minimax-m31`
  - `docs/models/glm-5.3-flash.md:52` — `../bench/results/MAYA-S.md`
  - The report claims "Every relative link target exists (`test -e` on all of them...)" (`REPORT-model-pages-a-142.md:34-36`); that check was run as if from `docs/`, not from `docs/models/`, and misses all three. Fix the three links and re-verify each link relative to its own file.

### Low / nits

- `docs/models/minimax-m3.1-flash.md:40` lists Maya-S at 122.5 GB; `docs/MODELS.md:222`, `saguaro.py:2906,17726` and `tools/test_maya_quants.py:432` all show 122 GB. 0.5 GB is within rounding, but align it to avoid a second figure for the same file.

## Plan conformance

- 1. Four pages, each with model intro, first-know items, licence, files/defaults, experts, context, several cards, thinking/sampling, not-supported, links back: done (except the three broken links above).
- 2. Sources and code-truth differences listed in the report: done; spot-checked DeepSeek/MiniMax/GLM/Hy4 defaults against `families/*.py` (`deepseek.py:25`, `minimax.py:23`, `glm.py:21,27`, `hy4.py:24`).
- 3. Speeds only from `ref/SPEEDS.md` / `ref/BENCHMARKS.md` with machine: done; all eight quoted cells match `ref/SPEEDS.md:8,11,14` (identical in `docs/SPEEDS.md` for these models).
- 4. No engine internals, no move/delete, `README.md` / `docs/MODELS.md` untouched: done; `git diff d4bdf7d066..HEAD --stat` touches only the four new pages plus the report. Heading order matches `ref/glimmer.md`; 60-130 lines each (81/94/75/76); no "new" (case-insensitive, whole word).
- 5. No word "new", no version history: done.
- Finish with `REPORT-model-pages-a-142.md`: done (`5bb4f1505c`).

Rules checked: none touched (no `plans/arch-next/SPEC-saguaro.md` in this worktree; docs-only change).

## Builds, tests, GPU

- No code changed: no CUDA build, no HIP syntax check, and no test modules apply (the plan names none). Files with no HIP/CUDA part need no such check.
- GPU tests owed to the manager: none — documents only.
