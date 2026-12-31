# FIX-REPORT-quant-no-surprise-download-145 - REVIEW-RESULT.md's findings, fixed

REVIEW-RESULT verdict FIX-FIRST rests on F1 alone; all four findings are addressed below. No BLOCKED.md: every
finding was fixable in this worktree. Commits: `b468eb5e7e` (F1), `9e95e7ff3f` (N2), `215cbec3c5` (N1), this
report. Base for the diff: saguaro/q1-int-145-m2 = 1f42152e826c.

## F1 (HIGH, FIX-FIRST) - the preview's drafter_step patch kept the one-argument shape: FIXED

- What: the branch made `drafter_step` ask before it downloads, so it takes `(a, models)` now (saguaro.py:7683,
  caller :11095), but tools/setup_preview.py:438 still patched it with the old `lambda models:` - so
  `--setup --preview --draft dflash2` (GLM) died with a TypeError at the caller instead of the preview's summary.
- Changed (b468eb5e7e): the patch lambda now takes `(a, models)` like the function it stands in for - one line.
- Pin: tools/test_setup_preview.py gains TestDFlash2DrafterPreview - a real `run_preview` walk with
  `draft="dflash2"`, `model="Maya-S24"`, `--preview-pc 1x24gb` (the review's combination): it says
  "would download the DFlash2 drafter (5.9 GB)" again and ends with the summary; the module's own contract
  (no traceback, no changed file, no new listener) holds for the walk its 26 tests never made.
- Verified: the reviewer's repro (scratch/rv-repro-preview.py) before the fix - the exact TypeError at
  saguaro.py:11095; after - rc 0, no traceback, the drafter's line and the speed-calibration line in the preview.
- Tests: tools.test_setup_preview 27 ok (26 + the pin), run after the fix and re-run after N2.

## N1 - the report's test arithmetic: FIXED

- Changed (215cbec3c5): REPORT-quant-no-surprise-download-145.md's "+13" is "+12" - QuantOptionOwnNames 3 +
  TreeLeafTakeAsks 4 + TreeLeafTakeGivenDir 5 = 12, and the module went 53 -> 65. The rest of the report's
  accounting stands as written (the review re-ran it and it matches).

## N2 - the preview's line less true under --gguf-dir / --model-dir: FIXED

- What: tree_leaf_take's preview/check guard returned before item 3's given-dir block, so a preview run with the
  option and a catalog pick still said "would download ... into the models folder" where the real run looks in
  the given folder first - used in place when the files are the ones, else a plain refusal.
- Changed (9e95e7ff3f): saguaro.py's guard now says that - "the real run would look in that folder first - the
  files used in place when they are the ones, else a plain refusal naming what is missing" - when --gguf-dir /
  --model-dir is given with a plan; the models folder's download line stands only where the option is not given.
  The `given` read moved above the guard and is shared with item 3's block; the real path is untouched (the
  guard still returns before it), and the open-item note still says itself in both cases.
- Pin: tools/test_quant_tree_wiring.py TreeLeafSetupPreview.test_preview_with_a_given_dir_says_the_real_run_would_
  look_there_first - preview + --gguf-dir: the folder and "used in place"/"refusal" are said, "would download" is
  not, and tree_download / fetch / fetch_files / models_folder fail the test if reached.
- Tests: tools.test_quant_tree_wiring 66 ok (65 + the pin); tools.test_setup_preview re-run 27 ok (saguaro.py
  changed); tools.test_setup_menus 22 ok (it patches tree_leaf_take whole, but it is one of the named modules and
  names it - run for completeness).

## N3 - test_maya_metal under the system python3: NOT FIXED - nothing in the branch to fix

- Environmental, as the review says: the system `python3` lacks jinja2 (serve/server.py's import chain), the diff
  touches no serve/ file, and the base would fail the same way here. Under /opt/llm/saguaro/.venv/bin/python the
  module passes 28/28 (the review's run; the report's "90 ok" for test_maya_metal + test_maya_models stands).
  No change makes sense for it in this branch.

## Tests run (CPU only, one module at a time, venv python; no GPU, no network, no engine)

- tools.test_setup_preview: 27 ok (after F1, re-run after N2) - the full preview suite: every pretend PC x every
  model walk, the guard, the Windows path, the new dflash2 pin.
- tools.test_quant_tree_wiring: 66 ok - the plan's own test module (the table test over every own quant of every
  family, the asks, the given-dir), plus the new N2 pin.
- tools.test_setup_menus: 22 ok. The other six named modules (test_quant_tree, test_setup_quant_choices,
  test_setup_download, test_unattended_start, test_maya_metal, test_maya_models) do not run the code these three
  commits touch - the diff since the review's green runs is the preview patch's shape, tree_leaf_take's
  preview/check guard, tests and the report's arithmetic - so the review's runs stand for them.

## GPU runs owed to the manager

None: the fixes are pure Python setup routing, asking and display - no engine, no card binary, no nvidia-smi /
rocm-smi load, nothing for a card to show. The mangonel reproduction stays a CPU-side setup run, as the report
says; the manager may re-run it to see the question and the preview's lines.

## HIP / CUDA

The branch's whole diff (1f42152e826c..HEAD, the review's four item commits + CHANGELOG + report + the three fix
commits: 7 files) is Python and Markdown only - no .cu / .cuh / .hip / .cpp / .hpp, no CMake target, no
compile_commands.json change. No file has a HIP part, so no HIP -fsyntax-only check is owed (the full 668-file
sweep belongs to integration, per ref/RULES.md); no CUDA target the change touches, so no nvcc run.

## Conformance notes

- ref/RULES.md: no new SAGUARO_* setting (nothing for config/env_reads_allow.txt or tools/gen_env_switch_table.py);
  no AI attribution lines in any commit; this report committed named-path -f past the shared git-dir exclude (the
  standing pattern - the manager's merge drops it); no push (the manager's job).
- D-069: clean - nothing in the fixes lets a card's product name decide anything; the new figures are the option's
  own folder and the catalog's sizes.
- Relative paths only; scratch/ for every artifact (the repro and the diff the review left stand there); no cd
  out, no git stash, no pkill/pgrep -f, no sub-agents; test modules one at a time; no GPU of any kind.