# REVIEW-RESULT-quant-no-surprise-download-145

VERDICT: FIX-FIRST

The plan's four items are all done and genuinely tested (12 new tests, all passing, over every own quant of every
family), and the download audit in the report is accurate - but the branch changed `drafter_step`'s signature and
left one caller behind: `tools/setup_preview.py` still patches it with a one-argument lambda, so
`--setup --preview --draft dflash2` (GLM) now dies with a TypeError. It worked at the base. One line to fix; the
coder can do it, so this is not a BLOCKED matter.

Diff reviewed: `git diff 1f42152e826c0c70892b52415a4c63ff6a1dbf12..HEAD` (base = saguaro/q1-int-145-m2, as the
plan names), 6 commits, 4 files: saguaro.py, tools/test_quant_tree_wiring.py, CHANGELOG.md,
REPORT-quant-no-surprise-download-145.md.

## Findings by severity

### F1 (HIGH - FIX-FIRST): the preview's `drafter_step` patch kept the old one-argument signature - `--preview --draft dflash2` crashes

- tools/setup_preview.py:438 patches `maya.drafter_step` with `lambda models: ...` (one argument).
- The branch changed the function to `drafter_step(a, models: Path) -> Path | None` (saguaro.py:7683) and its one
  in-tree caller to `drafter_step(a, models)` (saguaro.py:11095, `_set_up`), but not the preview's patch.
- Under `--preview`, `_set_up` runs against the patched module, so `draft == "dflash2"` reaches the one-argument
  lambda with two arguments: `TypeError: Preview._patch_actions.<locals>.<lambda>() takes 1 positional argument but
  2 were given` - a raw traceback instead of the preview's summary.
- Reproduced here (CPU only, every preview action patched, nothing downloaded, no GPU): a real
  `setup_preview.run_preview` walk with `draft="dflash2"`, `model="Maya-S24"`, `--preview-pc 1x24gb` - the traceback
  lands exactly at saguaro.py:11095 (repro script kept at scratch/rv-repro-preview.py; the preview cleaned up its
  own scratch/preview-* folder).
- It is a regression of this branch, not of the base: at 1f42152e82 both sides were one-argument
  (`def drafter_step(models: Path)`, `dflash = drafter_step(models)`, `lambda models:`) and the walk completed.
- The preview suite's own contract is broken for this combination: tools/test_setup_preview.py:5-9 - "a run that
  reaches its config ends with the summary ...; anything else (a traceback, a changed file, a new listener) fails
  the test". The module's 26 tests pass because none of them walks with `--draft dflash2` (preview_args carries
  `draft=None`, tools/test_setup_preview.py:98), which is how this slipped through the report's green runs.
- Fix (coder, one line + a pin): make the patch lambda take `(a, models)` like the function it stands in for, and
  add a preview walk with `draft="dflash2"` so the patch's shape is pinned. The drafter's "would download" line
  then says itself again in the preview.

### Low observations (not FIX-FIRST grounds)

- N1 (report arithmetic): the report says "65 ok (+13: QuantOptionOwnNames 3, TreeLeafTakeAsks 4,
  TreeLeafTakeGivenDir 5 ...)" - the three classes hold 3 + 4 + 5 = 12 new tests, and the module went 53 -> 65.
  The "+13" is off by one; everything else in the report's test accounting matches what ran here.
- N2 (preview fidelity, same family as F1, not a plan item): under `--preview` / `--check`, `tree_leaf_take`
  returns at saguaro.py:7497-7508 before the given-dir block at saguaro.py:7511, so a preview run with
  `--gguf-dir` / `--model-dir` and a catalog pick still says "would download ... into the models folder" without
  mentioning that the real run would use the given files in place or refuse. Plan item 3 binds the real setup's
  behaviour (which is right); the preview line is just less true than it could be. Worth a glance beside F1's fix,
  not required by the plan.
- N3 (environment, not the branch): `tools.test_maya_metal` errors under the system `python3`
  (`ModuleNotFoundError: jinja2` from serve/server.py's import chain) and passes 28/28 under
  /opt/llm/saguaro/.venv/bin/python. The diff touches no serve/ file; the base would fail the same way here. The
  report's "90 ok" for test_maya_metal + test_maya_models is right under the venv python.

## Plan conformance

Every numbered item the PLAN (PLAN-quant-no-surprise-download-145.md) requires, with the commit that did it:

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | A name of one of the family's own quants - any case, `publisher:<name>` where our pins are that maker's - takes the family's own path; EVERY own quant of EVERY family checked through quant_option / tree_leaf_is_flow, a table test | done (df956dcc53) |
| 2 | tree_leaf_take asks before it downloads like offer_download - size, folder, free space in the question; --yes answers no, --download-model answers yes; without a yes the setup ends with the command; every other setup path that could start a download looked for and said in the report | done (fbffc3a1ea) |
| 3 | --gguf-dir / --model-dir given and the pick a published file: the files there used in place when they are the ones, else a plain refusal naming what is missing; the option never ignored | done (76a2c58029) |
| 4 | A pick the setup cannot write a config for yet: said BEFORE the download question | done (bf062d79db) |
| 5 | Tests for each point | done (12 new tests in tools/test_quant_tree_wiring.py, all pass here) |
| 6 | CHANGELOG line under 1.4.5 | done (eaee9d0bf7, under "### Saguaro 1.4.5 (not released)") |
| 7 | Report REPORT-quant-no-surprise-download-145.md, max 40 lines | done (53e8b28b93; 34 lines) |

Plan header constraints: no card runs (no GPU of any kind here - see "GPU" below), no real download (the tests fake
fetch_plan / tree_download / ask; nothing fetched), no push (the branch is local; pushing is the manager's job).
Base matches: saguaro/q1-int-145-m2 = 1f42152e826c.

Nothing above is absent or deferred by the coder; the FIX-FIRST verdict rests on F1 alone - a correctness bug the
branch introduced, which the coder can fix here.

## What was checked, and how

- Item 1 routing (saguaro.py:7314 own_pin_owner, :7365 own_quant_leaf, :7407 quant_option_own, :7430 quant_option,
  :7294 tree_leaf_is_flow, :7582 tree_route): `own_quant_leaf` is a case-folded superset of `QT.resolve`'s
  case-sensitive exact-own step - exact own keys and alias flow keys set the very same flags as the base (the
  quant_option_own refactor at :7407-7428 is line-for-line the old inline code), so every input that worked before
  still works; the changed routings are exactly the plan's mandates (any-case names, publisher form where our pins
  are that maker's). A catalog leaf can never answer `own_quant_leaf`: catalog keys carry the "owner/repo:" prefix,
  so the publisher form's owner ("unsloth") never equals the key's pub ("unsloth/repo"), and a full key never equals
  an own leaf or shown - so the `tree_leaf_is_flow` fallback at :7309 cannot flip any of the five gate call sites
  (saguaro.py:13679, 15200, 17016, 18510, 18571), which only ever pass exact tree leaves. Pin owners read from the
  family's own pin manifests (MODELS, tools/ds4/download*.json, tools/mm3/download*.json, tools/qfn/download.json,
  tools/qwen4/models.json, tools/ik2/download.json, tools/glimmer+tools/nemochonk/models.json - all structures
  verified against the files); an unreadable pin yields None and the publisher form then never routes own. The
  mangonel 12-30 command and its mirror image (qwen4's "unsloth:Q8_0" stays the catalog's file) are pinned by
  tests; the table test walks every own quant of every family x leaf/upper/lower/shown/publisher forms.
- Item 2 (saguaro.py:7534-7562): the question carries the size, the folder and the free space (:7555); `--yes`
  reaches setup.py:89-91's `if yes: return default` so it answers "n" with no input (pinned by
  TreeLeafTakeAsks.test_yes_answers_the_question_no through the real ask); `--download-model` short-circuits the
  question (:7554); a no ends the setup with the exact curl commands (:7557-7562). The commands mirror what
  tree_download would fetch (same hf_url(repo, revision, "", path) as saguaro.py:7288). Independent audit of every
  fetch/download site in the setup: offer_download asks (saguaro.py:7016) and carries the DS4 drafters
  (:11412, :11438, :11446, :11459, :11466), qfn's MTP layer (:13875), mm3's companions (:13262, :13265), ik2's
  drafter (:17337), nemochonk's and glimmer's packs (:18658, :18698); vision_step asks (:8155); tree_leaf_take and
  drafter_step now ask (this branch). What fetches unasked is not a model download: metal_cpp_step's 1 MB Apple
  build header (:3865), glimmer_license_step's licence files (:18729), llama.cpp's build source (get_llama_cpp).
  The report's audit says exactly this - accurate and complete.
- Item 3 (saguaro.py:7509-7530): the given folder is looked in first, before models_folder and before the question;
  tree_file_missing (:7466) names not-there / the size / the sha256; the refusal (:7520) names the folder, the file
  and the reason, and points at leaving the option out; the success path says "used in place" and still ends with
  the open-item note (the family's pack/config wiring for a published file is what item 4 is about). Tests pin the
  option reaching neither the download question nor the models folder (ask and models_folder patched to fail the
  test).
- Item 4 (saguaro.py:7549-7556): the open-item note is said before ask; pinned by
  TreeLeafTakeAsks.test_the_open_item_is_said_before_the_question (event order).
- Tests really exercise the change: each new class fails on the base (the own-name table test would route
  UD-Q4_K_XL to the catalog, the ask tests would download without asking, the given-dir tests would ignore the
  option). All nine modules the report names, run one at a time, CPU only, no GPU, no network: test_quant_tree_wiring
  65 ok (12 new), test_quant_tree 17 ok, test_setup_quant_choices 8 ok, test_setup_download 5 ok, test_setup_preview
  26 ok, test_setup_menus 22 ok, test_unattended_start 7 ok, test_maya_metal 28 ok (venv python; see N3),
  test_maya_models 62 ok. The one changed existing test (TreeLeafSetupPreview.test_without_preview_routes_to_tree_
  download, tools/test_quant_tree_wiring.py:197-209) keeps its assertions (tree_download called, rc 0) and only
  answers the plan's new question with --download-model - a fixture adapted to a mandate, not a weakened assertion.
- CUDA / HIP: the change touches no CUDA or HIP code - the four changed files are Python and Markdown, no .cu/.cuh/
  .hip/.cpp/.hpp and no CMake target - so there is no CUDA target to build and no file needing a HIP -fsyntax-only
  check (files with no HIP part need none; the full 668-file sweep belongs to integration, per ref/RULES.md).
  compile_commands.json was not touched.
- GPU: no GPU of any kind was used or is owed - the change is pure Python setup routing and asking; no engine, no
  card binary, no nvidia-smi/rocm-smi load. The report's "GPU runs owed to the manager: None" stands.
- Generated files: serve/qfn_engine.py is not in the diff (unchanged, as it must be - its generator is gone).
- Locks / threads / stdout: no lock, no thread, no nested acquire in the change; the new output is whole say()
  lines (setup.py:43-46, flush=True) and one ask() prompt; no interleaving risk beyond the setup's existing
  single-threaded flow.
- Paths / secrets: the new code reads only in-repo manifests (ROOT / tools/...) and the user's own --gguf-dir /
  --model-dir (the options' own semantics, expanduser/resolve as --models-dir already does); no secrets, no tokens
  in the diff.
- D-069: clean - no card product name in the diff decides anything; the new figures are the catalog's sizes and
  shutil.disk_usage's free space, never a card's name.
- ref/RULES.md: no new SAGUARO_* setting (nothing to add to config/env_reads_allow.txt); no AI attribution lines
  in any commit; REPORT committed named-path (the standing pattern, the file not in .git/info/exclude); commits
  per piece (four items + CHANGELOG + report).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree - verified; ref/RULES.md
and the brief's D-069 checked instead).

---
Reviewer run notes: relative paths only; no cd out; no git stash; no pkill/pgrep -f; no sub-agents; scratch/ for
every artifact (scratch/rv-test-diff.txt, scratch/rv-repro-preview.py); the test modules run one at a time as the
plan's tests allow; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; nothing edited but this file;
REVIEW-RESULT.md the only file written and committed (named-path -f past the shared git-dir exclude, the standing
pattern, the manager's merge drops it); nothing pushed (the manager's job); no Co-Authored-By /
Claude-Session / Assisted-by lines.