# REVIEW-RESULT-quant-no-surprise-download-145 (re-review after the fixes)

VERDICT: MERGE-WITH-NITS

Re-review of the whole diff `git diff 1f42152e826c0c70892b52415a4c63ff6a1dbf12..HEAD` at 5898bfa0b7: the four item
commits (df956dcc53 / fbffc3a1ea / 76a2c58029 / bf062d79db), the CHANGELOG (eaee9d0bf7) and the report (53e8b28b93,
corrected by 215cbec3c5), plus the three fix commits answering the previous review's FIX-FIRST (b468eb5e7e - F1,
9e95e7ff3f - N2, 215cbec3c5 - N1) and the FIX-REPORT (5898bfa0b7). Every previous finding is fixed and verified
here; no new finding above nit level; all ten test modules green (counts below); the F1 repro runs green
end to end. The plan's four items, its header requirements and the "Found 12-30 22:25" addendum are all done -
the conformance table below. The nits (L1, L2) are reporting/wording observations; neither needs a code change.

Diff reviewed: 8 files - saguaro.py, tools/setup_preview.py, tools/test_quant_tree_wiring.py,
tools/test_setup_preview.py, CHANGELOG.md, REPORT-quant-no-surprise-download-145.md, FIX-REPORT.md,
REVIEW-RESULT.md. All Python and Markdown.

## Fixes for the previous review's findings - verified at HEAD

### F1 (was HIGH, FIX-FIRST) - FIXED and verified

- tools/setup_preview.py:438 now patches `maya.drafter_step` with `lambda a, models:` - the shape of the function
  it stands in for, `drafter_step(a, models: Path) -> Path | None` (saguaro.py:7690), and of its caller
  `dflash = drafter_step(a, models) if draft == "dflash2"` (saguaro.py:11102).
- Pin: tools/test_setup_preview.py:539-556 TestDFlash2DrafterPreview - a real `run_preview` walk with
  `draft="dflash2"`, `model="Maya-S24"`, `preview_pc="1x24gb"` (the previous review's combination): no exception,
  rc 0, the summary and the drafter's "would download the DFlash2 drafter (5.9 GB)" line. The suite's contract
  (tools/test_setup_preview.py:5-9) now holds for this walk too.
- Re-run here: the previous review's repro (scratch/rv-repro-preview.py) prints the real signature
  `(a, models: 'Path') -> 'Path | None'`, rc 0, no traceback, the DFlash2 drafter line and the speed-calibration
  line in the preview. tools.test_setup_preview 27 ok.

### N1 (report arithmetic) - FIXED

- REPORT-quant-no-surprise-download-145.md:27 now says "+12" (QuantOptionOwnNames 3 + TreeLeafTakeAsks 4 +
  TreeLeafTakeGivenDir 5; module 53 -> 65, 66 with the N2 pin). The rest of the report's accounting matches the
  runs below.

### N2 (preview's line under --gguf-dir / --model-dir) - FIXED

- The guard now reads `given` above it (saguaro.py:7498, the same expression item 3's block uses at :7519) and,
  for a plan with the option given, says the real run would look in that folder first - files used in place when
  they are the ones, else a plain refusal naming what is missing (saguaro.py:7501-7506); the models folder's
  "would download" line stands only where the option is not given (:7507-7510). The real path is untouched: the
  guard still returns at :7516 before item 3's block, and the open-item note still says itself in both cases
  (:7514-7515).
- Pin: tools/test_quant_tree_wiring.py:197-229 test_preview_with_a_given_dir_says_the_real_run_would_look_there_first
  - preview + --gguf-dir: the folder and "used in place" / "refusal" are said, "would download" is not, and
  tree_download / fetch / fetch_files / models_folder raise if reached. tools.test_quant_tree_wiring 66 ok.

### N3 (jinja2 under the system python3) - environmental, confirmed

- Re-confirmed here: the system `python3` lacks jinja2 (serve/server.py's import chain); under
  /opt/llm/saguaro/.venv/bin/python tools.test_maya_metal passes 28/28. The diff touches no serve/ file (0 lines);
  the base fails the same way. Not a branch item.

## Low observations (new this review - not FIX-FIRST grounds)

- L1 (reporting completeness): neither REPORT-quant-no-surprise-download-145.md nor FIX-REPORT.md names the PLAN's
  "Found 12-30 22:25" addendum (the ik2 `--model-dir` case) explicitly. Its substance is done and tested, which is
  what the addendum binds ("do this too, or say which item already covers it"): item 1 (df956dcc53) routes
  "UD-Q4_K_XL" - any case - to ik2's own flow, the table test covering ik2's own quant `ud-q4_k_xl` / shown
  `UD-Q4_K_XL` in every form (tools/quant_tree.py:313-315 - the table's own blurb names the exact trap, "the
  catalog's UD-Q4_K_XL is the repo's newer publish"; tools/test_quant_tree_wiring.py:1256-1271); the disk side is
  existing code, pinned: ik2_dir honours --model-dir first (saguaro.py:17097-17098) and the family's own search
  finds <models>/Inkling-2-Mini-UD-Q4_K_XL (saguaro.py:17104-17105) - tools/test_setup_model_folder.py
  Ik2DefaultFolder (test_model_dir_still_wins :131-134; test_the_model_step_finds_it_there_with_no_download
  :144-156, offer_download patched to raise if reached), 35/35 ok re-run here; "one more family": TreeLeafTakeGivenDir
  (GLM, item 3's disk behaviour, new) plus the existing QfnDefaultFolder / Qwen4DefaultFolder in the same module.
  The report's silence is a completeness nit, not a skipped item - the behaviour and its tests are on the branch.
- L2 (commit-message wording, history): the previous REVIEW-RESULT commit (ae89cb36b8) ends by naming the
  no-attribution rule in its message; ref/RULES.md (12-29) says not to mention that rule in commit messages
  either. Wording in already-committed history, no functional impact; noted for the manager at merge. This file and
  its commit avoid it.
- L3 (environment, carried): test_maya_metal needs the venv python (jinja2) - see N3 above; not the branch's.

## Plan conformance

Every item the PLAN (PLAN-quant-no-surprise-download-145.md) requires, with the commit that did it:

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | A name of one of the family's own quants - any case, `publisher:<name>` where our pins are that maker's - takes the family's own path; EVERY own quant of EVERY family checked through quant_option / tree_leaf_is_flow, a table test | done (df956dcc53; QuantOptionOwnNames, tools/test_quant_tree_wiring.py:1226-1294, every own quant of every family x leaf/upper/lower/shown/publisher forms, re-run green) |
| 2 | tree_leaf_take asks before it downloads like offer_download - size, folder, free space in the question; --yes answers no, --download-model answers yes; without a yes the setup ends with the command; every other setup download path looked for and said in the report | done (fbffc3a1ea; TreeLeafTakeAsks 4 tests; drafter_step asks at saguaro.py:7711-7719; the audit re-checked site by site below) |
| 3 | --gguf-dir / --model-dir given and the pick a published file: the files there used in place when they are the ones, else a plain refusal naming what the folder lacks; the option never ignored | done (76a2c58029; TreeLeafTakeGivenDir 5 tests, tools/test_quant_tree_wiring.py:703-790) |
| 4 | A pick the setup cannot write a config for yet: said BEFORE the download question | done (bf062d79db; saguaro.py:7556-7560 before the ask at :7561; pinned by TreeLeafTakeAsks.test_the_open_item_is_said_before_the_question) |
| 5 | Tests for each point (fake the fetch, no real download) | done (12 new tests in tools/test_quant_tree_wiring.py + the two fix pins; every new test fails on the base - the table test would route UD-Q4_K_XL to the catalog, the ask tests would download without asking, the given-dir tests would ignore the option) |
| 6 | CHANGELOG line under 1.4.5 | done (eaee9d0bf7; CHANGELOG.md:26-33 under "### Saguaro 1.4.5 (not released)" at :14) |
| 7 | Report REPORT-quant-no-surprise-download-145.md, max 40 lines | done (53e8b28b93, arithmetic corrected by 215cbec3c5; 35 lines) |
| Addendum (PLAN "Found 12-30 22:25": the ik2 `--model-dir` case; --model-dir never ignored silently; fakes for ik2 and one more family) | done - covered by item 1 (df956dcc53: "UD-Q4_K_XL" any case routes to ik2's own flow, table test over ik2 in every form) + the existing ik2_dir handling (--model-dir first, saguaro.py:17097; family search :17104-17105) + item 3 (76a2c58029) for the published-file pick; tests: QuantOptionOwnNames (ik2 routing) + TreeLeafTakeGivenDir (GLM, fakes) + the existing tools/test_setup_model_folder.py pins (ik2/qfn/qwen4, fakes; 35/35 re-run green). The report does not name the addendum - observation L1 |
| Fix F1 (previous review) | the preview's drafter_step patch keeps (a, models); a dflash2 GLM preview walk pinned | done (b468eb5e7e; TestDFlash2DrafterPreview; repro green - above) |
| Fix N1 (previous review) | the report's new-test arithmetic | done (215cbec3c5) |
| Fix N2 (previous review) | the preview's line for a given-dir pick says what the real run would do | done (9e95e7ff3f; pin added - above) |
| N3 (previous review) | test_maya_metal under the system python3 | environmental - not a branch item (venv python passes 28/28, re-confirmed) |

Nothing above is absent or deferred by the coder; the verdict rests on the nits L1-L3 alone.

## What was checked, and how

- Item 1 routing re-verified at HEAD (the fix commits do not touch it): own_pin_owner (saguaro.py:7314, the pin
  owner read from the family's own manifest - ik2 at :7345-7348 from tools/ik2/download.json, never the catalog),
  own_quant_leaf (:7365, case-folded over the family's own leaves and shown names, the publisher form answering
  only where the pin is that maker's), quant_option_own (:7407), quant_option (:7430), tree_leaf_is_flow (:7294,
  the own fallback at :7309 cannot flip the five gate call sites - a catalog key carries the "owner/repo:" prefix,
  so the publisher form's owner never equals a catalog key's pub), tree_route (:7589). The previous review's
  line-by-line analysis stands; the mangonel and mirror-image cases are pinned (tools/test_quant_tree_wiring.py:1273-1294).
- Item 2 re-verified: tree_leaf_take's question carries the size, the folder and the free space with the exact
  resumable curl commands (saguaro.py:7544-7555); `--download-model` short-circuits (:7561), `--yes` takes the
  default no (:7563, via setup.py's `if yes: return default`), a no ends the setup with the command said
  (:7564-7569). Independent re-grep of every fetch/download site in the setup: every model fetch routes through
  offer_download (asks at saguaro.py:7016-7021, the fetch_files inside it at :7024), tree_leaf_take's question
  (:7561) or drafter_step's question (:7711-7719); what fetches unasked is the metal-cpp build header, the glimmer
  licence files and llama.cpp's source - not model downloads. The report's audit is accurate.
- Item 3 re-verified: the given folder is looked in first, before models_folder and before the question
  (saguaro.py:7519-7537); tree_file_missing names not-there / the size / the sha256; the refusal names the folder,
  the file and the reason; the success path says "used in place" and still ends with the open-item note. Pinned:
  ask and models_folder patched to fail the test (tools/test_quant_tree_wiring.py:719-733).
- Item 4 re-verified: the open-item note (saguaro.py:7556-7560) is said before ask (:7561); pinned by event order.
- Tests really exercise the change: the F1 pin's walk dies with a TypeError without the lambda fix (the previous
  review's repro proved it; the repro is green now), the N2 pin's assertNotIn("would download") fails against the
  pre-fix guard line, the given-dir and table tests fail on the base. All ten modules run one at a time, CPU only,
  venv python, no network, no GPU, no engine: tools.test_quant_tree_wiring 66 ok, tools.test_setup_preview 27 ok,
  tools.test_setup_menus 22 ok, tools.test_quant_tree 17 ok, tools.test_setup_quant_choices 8 ok,
  tools.test_setup_download 5 ok, tools.test_unattended_start 7 ok, tools.test_maya_metal 28 ok,
  tools.test_maya_models 62 ok, tools.test_setup_model_folder 35 ok (the addendum's ik2/qfn/qwen4 pins).
- The one changed existing test (TreeLeafSetupPreview.test_without_preview_routes_to_tree_download,
  tools/test_quant_tree_wiring.py:231-255) keeps its assertions (tree_download called with the right mid/leaf,
  rc 0, the folder names the leaf) and only answers the plan's new question with --download-model - a fixture
  adapted to a mandate, not a weakened assertion. No test turned from answered to refused.
- CUDA / HIP: the change touches no CUDA or HIP code - the eight changed files are Python and Markdown, no
  .cu/.cuh/.hip/.cpp/.hpp, no CMake target, no compile_commands.json change - so no file has a HIP part needing a
  -fsyntax-only check and no CUDA target the change touches needs an nvcc run (the 668-file sweep belongs to
  integration, per ref/RULES.md). Nothing to build, nothing to check; this is stated, not deferred.
- GPU: no GPU of any kind was used or is owed - the change is pure Python setup routing and asking; no engine, no
  card binary, no nvidia-smi/rocm-smi load in this review or the branch. The report's "GPU runs owed to the
  manager: None" stands.
- Generated files: serve/qfn_engine.py is not in the diff (the serve/ part of the diff is 0 lines) - as it must
  be, its generator being gone.
- Locks / threads / stdout: no lock, no thread, no nested acquire in the change; the new output is whole say()
  lines and one ask() prompt in the setup's single-threaded flow - no interleaving risk.
- Behaviour with the feature not in play unchanged: there is no switch to turn off; the relevant check is that
  untouched paths are byte-identical - the fix commits touch only the preview's patch shape, tree_leaf_take's
  preview/check guard line (the real path returns before it) and the tests/report; item 1's routing is the
  case-folded superset the previous review verified, re-spot-checked at HEAD.
- Paths / secrets: the new code reads only in-repo manifests (ROOT / tools/...) and the user's own --gguf-dir /
  --model-dir (the options' own semantics); no secrets, no tokens in the diff.
- D-069: clean - no card product name in the diff decides anything; the new figures are the catalog's sizes and
  shutil.disk_usage's free space, never a card's name.
- ref/RULES.md: no new SAGUARO_* setting (the diff's only SAGUARO_ mentions are report prose - nothing for
  config/env_reads_allow.txt or tools/gen_env_switch_table.py); no attribution lines in the branch's commits or
  files (the one commit-message mention is L2); the report files are committed named-path per the branch's standing
  pattern (the manager's merge drops them); the PLAN file itself is excluded through the shared git-dir exclude
  (/data/llm/maya/.git/info/exclude:3162) and stays untracked; the tests clean up their own temp folders
  (tempfile.TemporaryDirectory with addCleanup / with-blocks).
- Push: not done and not owed - pushing is the manager's job; the branch is local.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree - verified; ref/RULES.md
and the brief's D-069 checked instead).

---
Reviewer run notes: re-review after the coder's fix commits; relative paths only; no cd out; no git stash; no
pkill/pgrep -f; no sub-agents; scratch/ for the repro re-run (scratch/rv-repro-preview.py, the previous review's);
the test modules run one at a time as the plan's tests allow; no GPU test binary, no engine, no nvidia-smi/rocm-smi
load; no CUDA build and no HIP syntax check owed (the diff is Python and Markdown - stated above, not deferred);
nothing edited but this file; REVIEW-RESULT.md the only file written and committed (named-path, the standing
pattern); no attribution lines in this file or its commit; nothing pushed (the manager's job).