# Fix report: model-pages-a-142 review (REVIEW-RESULT.md)

## FIX-FIRST findings

- `docs/models/hy4-flash.md:31` — `../LICENSE.hy4-flash` -> `../../LICENSE.hy4-flash`.
  Changed: the target lives at the repo root, one directory above `docs/`, not in `docs/`.
  Commit: `f83ccc213a`.
- `docs/models/minimax-m3.1-flash.md:28` — `../LICENSE.minimax-m31` -> `../../LICENSE.minimax-m31`.
  Changed: same reason, target at repo root. Commit: `9ca7088b47`.
- `docs/models/glm-5.3-flash.md:52` — `../bench/results/MAYA-S.md` -> `../../bench/results/MAYA-S.md`.
  Changed: same reason, target at repo root. Commit: `2c37f00b2d`.

Re-verification: re-ran a relative-link check resolving every markdown link against the
directory of its own file (not `docs/`), over all of `docs/models/*.md` (25 links).
Before: 3 MISSING. After: 0 MISSING; all 25 OK, including the three fixed links and all
pre-existing `../SPEEDS.md`, `../MODELS.md`, `../../README.md` links. This supersedes the
earlier `test -e` check in `REPORT-model-pages-a-142.md:34-36`, which resolved from the
wrong base directory.

## Low / nits

- `docs/models/minimax-m3.1-flash.md:39` — Maya-S size `122.5 GB` -> `122 GB`.
  Changed: aligned with `docs/MODELS.md:41,222`, `saguaro.py:2906,17726`, and
  `tools/test_maya_quants.py:432`. Commit: `f2a1e5c764`. Verified: no `122.5` remains
  in `docs/models/`.

## Not done / owed

- Builds and tests: none. The change is documentation only — no code, no HIP or CUDA
  part, so no HIP syntax check, no CUDA build, and no test modules apply. Files with no
  HIP part need no HIP check.
- GPU tests owed to the manager: none — documents only. No GPU was used.
