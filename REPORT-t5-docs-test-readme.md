# T5 (1.2.5) - tools/test_docs_new_engines.py against the redesigned README

## What the plan asked for

The README redesign (ed3d1fa61, 509ef1c7a, 1c58bc3b5, 99cd8a3dd, db836dff1) turned the front page into a short pitch
plus feature boxes, a "Runs here on" table and links into `docs/`, and moved the speed table to `docs/SPEEDS.md`.
Three tests in `tools/test_docs_new_engines.py` still read the OLD README's sentences and failed on dev:
`test_inkling_on_amd_is_said_alike_everywhere` ('one AMD RDNA 3 / 4 GPU of 12 GB or more' not in README),
`test_setup_ids_are_the_setups` ('hy4-flash-maya-s' not in README), `test_speeds_are_the_measured_ones`
('(about |~)32' not in README). The README text is intended, so the README was left alone and each assertion was
pointed at the page that carries the fact now.

## Which page really says what (checked, not assumed)

- Speeds: `docs/SPEEDS.md` - machine rows x model columns, writing / reading per cell; its `~` cells are the model
  pages' figures ("Figures with ~ come from the model's own page"): `~32` / `~590` (Hy4-Flash Maya-S, 4x Tesla T4),
  `~40` / `~840` (Inkling 2 Mini, 1x Tesla T4), `~71` / `~1670` (RX 9070 XT), which are `hy4_fit.MEASURED` and
  `ik2_fit.MEASURED` / `MEASURED_AMD`. README links the page twice (`](docs/SPEEDS.md)`).
- `--model` ids: `docs/MODELS.md` lists all five in its at-a-glance table (`hy4-flash-maya-s` / `-xs` / `-m` / `-l`,
  `inkling-2-mini`). `docs/SETUP.md` says only `hy4-flash-maya-s` and `inkling-2-mini` (the other sizes appear there as
  `--hy4-quant maya-xs|maya-s|maya-m|maya-l`, not as `--model` ids), so MODELS.md is the page that really says them.
- The AMD sentence, "one AMD RDNA 3 / 4 GPU of 12 GB or more": `docs/SETUP.md` (the Inkling bullet), `docs/MODELS.md`
  (the Inkling row) and `saguaro.py`'s `--help` head. `docs/AMD_SAGUARO.md` words the same fact as
  "one 16-23 GB RDNA 3 / 4 card" (what the setup recommends, already asserted by this test) and, for the engine,
  "an RDNA 3 / 3.5 / 4 GPU (gfx11 / gfx12) of 12 GB or more" - a wider phrasing the test does not pin.
- "16-23 GB AMD RDNA 3 / 4 GPU": `docs/SETUP.md` (the recommendation line) and `docs/MODELS.md` (the note under the
  table).
- README: states no hardware requirement and no speed at all now - it says "NVIDIA and AMD are equals" and links
  `docs/SETUP.md#what-you-need`, `docs/MODELS.md` and `docs/SPEEDS.md`.

## What changed (one file: tools/test_docs_new_engines.py)

- `docs/SPEEDS.md` added to `PAGES`, so the Speeds page's links are resolved and its text checked for upstream program
  names like the other user-facing pages.
- `test_setup_ids_are_the_setups`: the five ids are now asserted in `docs/MODELS.md` (still each one `Q.resolve`d), plus
  that the README links `docs/MODELS.md`. The `--model <id>` must-resolve sweep over all pages is untouched.
- `test_speeds_are_the_measured_ones`: the model pages' `about N tok/s` checks are untouched; the cross-page sweep lost
  README and keeps CHANGELOG + `docs/MODELS.md` (32 / 40 / 51), `docs/SPEEDS.md` is checked for the figures its `~`
  cells quote (32 / 40 / 71), and README is checked for linking `docs/SPEEDS.md`.
- `test_inkling_on_amd_is_said_alike_everywhere`: the two requirement sentences moved from README to `docs/MODELS.md`
  (`docs/SETUP.md` and the setup's `--help` were already asserted); README is now checked for what it does say
  ("NVIDIA and AMD are equals") and for the two links that carry the reader to the requirement. The two "the old claim
  is gone" guards (no "on NVIDIA under Linux", no "(20-40 minutes plus the download)") and the rest of the test are
  kept, and the docstring now names SETUP/MODELS instead of README.

No README, docs page, or code was edited: the README content is intended, and the plan's "do NOT put the old text back"
was taken literally.

## Tests run

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_docs_new_engines -v` -> `Ran 7 tests ... OK`
  (before the change: `Ran 7 ... FAILED (failures=3)`, the plan's three).
- `/opt/llm/saguaro/.venv/bin/python tools/test_docs_new_engines.py` -> `Ran 7 tests ... OK`; `py_compile` clean.
- `ls tools/test_docs*` -> `tools/test_docs_new_engines.py` is the only `tools/test_docs*.py`, so nothing else to run.
- `scratch/check_speeds_bind.py` (mutation check): with `hy4_fit.MEASURED` / `ik2_fit.MEASURED` / `MEASURED_AMD`
  changed to bogus numbers the speeds test fails again (1 failure), so the moved assertions still bind to the measured
  figures instead of passing vacuously.
- Grep for other tests reading the README's old text (`README` in `tools/*test*.py`, `tests/**`): `tools/test_changed.py`
  only maps the path to a test group and `tools/test_setup_amd.py` mentions it in a comment, so no other test was left
  asserting the pre-redesign front page.

## Commits

- `20345834a` T5 step 1: the test change.
- this report (force-added, since `REPORT-*.md` rides in the shared `info/exclude`, as the sibling reports).

## Open questions

- `docs/SPEEDS.md`'s 2x Tesla T4 cell for Inkling 2 Mini says `72.3 / 1456` (BENCHMARKS.md's tensor-parallel-2,
  128K-context measurement) while `ik2_fit.MEASURED[2]` - the layout the setup writes, quoted by INKLING2-MINI.md,
  MODELS.md and the CHANGELOG - is 51 / 1100. Both are measurements of different layouts, and the page's `~` convention
  says its unmarked figure is its own, so the test checks the Speeds page on the `~` cells and leaves the 51 figure to
  the pages that quote it. Worth a decision: does the Speeds table want the setup's 2-card figure (or a note saying the
  cell is the 128K-context run) so the two numbers are not read as a contradiction?
- `docs/AMD_SAGUARO.md` says "an RDNA 3 / 3.5 / 4 GPU (gfx11 / gfx12) of 12 GB or more" for the engine while SETUP,
  MODELS and `--help` say "RDNA 3 / 4". The test only pins the pages that use the narrow wording; whether the AMD page
  should add RDNA 3.5 everywhere, or the others, is a docs call left to the release owner.
- The README no longer states any hardware minimum, so the test can no longer prove the front page is truthful about
  requirements - only that it does not overclaim (no NVIDIA-only claim, no install-time claim) and links the pages that
  carry the facts. If the redesign later adds a requirements line back, this test will not notice it disagreeing with
  `docs/SETUP.md`; the phrase would have to be added to the "said alike" list then.
