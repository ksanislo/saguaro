# REPORT-all-quants-fix-142 - the new setup menu without going back to an older saguaro.py

Base: saguaro/q1-merge-142b (d4bdf7d066). CPU only - no card run, no engine, no nvidia-smi/rocm-smi load.
Every log under scratch/step4/. One test module at a time, the plan's own scope.

## What changed, per plan step

### 1. The port redone onto today's HEAD (0d53668f85)

3-way merge with the old branch's own root (002d749f45^) as ancestor, HEAD as ours, 582ab38684 as theirs,
for every file the old branch (saguaro/q1-all-quants-port-142) changed - the files its git log and report
name: CHANGELOG.md, docs/MODELS.md, docs/research/MENU-TEXTS-142.md, saguaro.py, serve/model_pull.py,
serve/server.py, serve/test_model_api.py, serve/web/models.css, serve/web/models.js,
tools/gen_models_tree_table.py, tools/glimmer/models.json, tools/glimmer/setup.py, tools/glimmer/supported.py,
tools/qfn/all_quants.json, tools/quant_tree.py, tools/setup_preview.py, tools/test_maya_models.py,
tools/test_maya_quants.py, tools/test_quant_tree.py, tools/test_quant_tree_wiring.py, and the eight
tools/test_setup_* modules. The nemochonk runnability commit stays skipped, as in the port: HEAD's hold on
UD-IQ2_XXS is the stronger verdict.

saguaro.py against HEAD holds only menu work (655 additions, 21 removals - all listed below): UNLISTED,
ds4's 12-23 reshaping and fit default, the sha256 inode/ctime cache and the seven step-4 restorations of the
old port (setup_build_meta, aside_checkout_conflicts, plan_engine_env, put_files_back, engine_knows,
ds4_default_quant, qfn_peer_of) keep their HEAD call sites. Glimmer: the runtime-verdict hold (IQ2 files out
of held_types) layered on today's mmproj-in-default-pack catalog, not the old root's text-only one.
serve/qfn_engine.py untouched (its generator is gone since 12-05).

### 2. The proof (eb09709b53, plus the step-4 fixes in 19c33a8c21)

The diff of saguaro.py against the base holds only menu work; every removed line, with its reason
(all comment/docstring or the line each tree path replaces; none is a behaviour removal):

- 8 lines: GLM's old inline rec ladder (`rec = "Maya-S24" if ...`, the `room` fit fallback) - replaced by
  glm_rec_leaf, one source the tree's mark reads (tree_rec), same rule.
- 2 lines: mm3's old inline rec (`fit = [k for k in keys ...]`, `rec = "exl3" if ...`) - same, replaced by
  mm3_rec_leaf through tree_rec.
- 3 lines + 1 code line: qfn's old docstring + `rec = next((k for k in QFN_RECOMMEND ...), QFN_DEFAULT_QUANT)`
  - replaced by qfn_recommended_quant over the cards tree_rec is handed (one source; the rec is also offered
  through so --yes takes the flow's pick, not the table's).
- 1 line: ik2's `rec = ik2_recommend(cards, amd)` - now read through tree_rec, one source.
- 2 docstring lines (qfn, glm/mm3 choosers) - the tree's docstrings say the same in the tree's words.
- 4 docstring lines (ik2/nemochonk/glimmer "still offered"/"refused" tails) - the tree's refusal wording
  (REVIEW-RESULT's decision A) supersedes them.

A test for each of the seven lost restorations: tools/test_setup_restored.py, 17 tests - a wiring assertion
per function (the call in its caller's own source) plus a behavioural one where cheap. Verified against the
old port tip (scratch/check_wiring.py): no caller there contains any of the calls, so the wiring tests fail
on saguaro/q1-all-quants-port-142; on this tree all 17 pass.

Step-4 fixes (19c33a8c21) - what the runs above forced:

- saguaro.py: tree_rec's ds4-1017 arm now reads ds4_default_quant (the flow's own rule) instead of
  "Maya-S once published" - one computation with choose_ds4_quant's default, so the tree's mark and the -y
  answer cannot drift and -y never downloads a Maya quant unless asked by name; the not-published fallback is
  DS4_DEFAULT_QUANT (gguf-q8), now defined (it was referenced but never defined - a latent AttributeError).
  tree_model_id reads the config before's quant for a bare 1214 re-run (ds4_model_for's rule), so the tree's
  catalog matches the flow's prompt.
- tools/setup_preview.py: the Glimmer picture reader's build folder and stamp are re-pointed into the
  preview's own folder and compile_vision_glimmer is patched to a stub - like QFN's already was - so a
  preview's Glimmer walk no longer writes the real build-vision-glimmer/MAYA-BUILD.json (the guard refused
  it; three tests failed).
- tools/test_setup_ds4.py, tools/test_quant_tree_wiring.py, tools/test_setup_preview.py: the tests that
  pinned the old flat menu's shape or the stale tree_rec wording, aligned with the tree (their invariants -
  the -y rule, the by-hand and before-file defaults, the prompt naming the checkpoint - all still hold).

### 3. docs/research/MENU-TEXTS-142.md (1b734e792d)

Every file:line place corrected to today's HEAD (19 places; two function names corrected to their real ones:
choose_glimmer_pack, choose_nemochonk_pack). The texts themselves stay word for word - Ken has them to
approve. One text-vs-code discrepancy noted, not changed (step 3 is places only): the all-front refusal
under --yes says "{tree.name}'s front list..." in the doc but the code says "every file of {tree.name}'s
front list..." (saguaro.py:6611).

### 4. All setup, menu, download and update tests

Run one module at a time on /opt/llm/saguaro/.venv/bin/python, logs in scratch/step4/:

| module | result |
|---|---|
| tools/test_setup_all_gpus, _amd, _buildlog, _clangcl, _dash, _data_folder, _download (5), _engine_env, _find_models, _glimmer, _hy4, _ik2, _intel, _ling, _memlock, _model_folder, _nemochonk, _plan, _quant_choices, _qwen4, _restored (17), _server_settings, _tui, _vswhere, _menus (21) | OK |
| tools/test_setup_ds4 | 137 OK (after the step-4 fixes; the first run had 8 failures - see above) |
| tools/test_setup_preview | 26 OK (after the fixes; the first run had 3 failures) |
| tools/test_setup_qfn | OK (skipped=1) |
| tools/test_quant_tree | OK |
| tools/test_quant_tree_wiring | 52 OK (after the fixes; the first run had 1) |
| tools/test_update_check, tools/test_update_cli | OK |
| serve/test_update | 31 OK |

No HIP part in this branch: saguaro.py, setup_preview.py and the Python tests only - no HIP check needed,
stated. No CUDA target touched either - nothing to compile.

## Open questions

- The all-front refusal text: MENU-TEXTS-142 says "{tree.name}'s front list...", the code says "every file
  of {tree.name}'s front list..." (saguaro.py:6611). Texts are Ken's to approve; left as the code has it.
- test_setup_qfn's 1 skip is pre-existing (its three serve.server tests skip without the .venv packages;
  this run is on the setup's own .venv python).
- No GPU test binary, engine or card run was done or is needed from this branch; the manager's card checks
  are unchanged by it (Python-side menu only).

## Addendum (12-26, the fix-142 review): the tree and GLM's UNLISTED hold - disclosed and reconciled

REVIEW-RESULT.md findings 1 and 3: the "UNLISTED ... keep their HEAD call sites" above is true of saguaro.py's
flat menu, but was silent about the tree - tools/quant_tree.py's GLM table offered unsloth's UD-IQ2_XXS and
UD-IQ4_XS as front picks, and the unsloth branch listed all four UNLISTED quants, so GLM's A4 hold
(families/glm.py:22; PLAN-glm-unsloth-prep: never offered, never recommended until part B passes) was defeated
on the path the model question now takes, and the pin at tools/test_maya_models.py:55 failed (the branch's
step-4 run had skipped that module - finding 2).

The follow-up commit 638050f2c4 reconciles the two: the tree honours UNLISTED the way the flat menu does.
The two UD-IQ front picks are dropped; unlisted() (tools/quant_tree.py, read from families/glm.py - the one
source) filters the four held quants out of the GLM branch leaves (unsloth: 12 -> 8 files) and out of _file_of,
so no pick, branch file or recommendation names one; tree_rec's glm opts filter UNLISTED like choose_model's
own candidates (saguaro.py), so "never recommended" holds on the recommendation path too.  Every surface reads
the same Tree - the text menu, the TUI and the Models page's download list (serve/model_pull.py) - so the hold
holds on all of them.  Explicit --model / --quant naming still downloads a held quant (A4 keeps that).  The
plan's item-4 test list was then run in full, one module per command, CPU only: all 16 green, including
tools/test_maya_models (62 OK, the pin intact).  Finding by finding: FIX-REPORT.md.
