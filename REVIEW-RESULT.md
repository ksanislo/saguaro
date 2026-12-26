VERDICT: FIX-FIRST

Re-review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (the all-quants setup menu redone onto
today's HEAD, plus the fix round for the previous review's FIX-FIRST findings) against PLAN-all-quants-fix-142.md,
REPORT-all-quants-fix-142.md (incl. its addendum) and FIX-REPORT.md. CPU only: 37 test modules run here, one per
command, on /opt/llm/saguaro/.venv/bin/python, logs under scratch/review2/ - no GPU test binary, no engine, no
nvidia-smi/rocm-smi load. The previous review (fbb4eda2c0) is FIX-FIRST on findings 1-5; this review verifies each
fix and re-checks the whole range at HEAD.

No HIP part and no CUDA target: the diff holds only .py/.js/.css/.json/.md (verified: git diff --name-only has no
file outside those extensions - the fix commits add only .py). There is no compiled file to syntax-check with
-fsyntax-only through compile_commands.json and no target to build with /usr/local/cuda-13.1/bin/nvcc. Stated
here, not deferred. serve/qfn_engine.py (the generated file) is not in the diff (its generator is gone since
12-05); docs/MODELS.md's generated tree-table regenerates byte-identically from tools/gen_models_tree_table.py
(verified by running the tool).

The previous review's two FIX-FIRST findings are fixed and verified: the tree honours GLM's UNLISTED hold
(638050f2c4 - see "Checks that passed"), and the plan's item-4 test list is now met by a run (37 modules, all
green, including the three the previous review flagged as missing: tools/test_maya_models 62 OK with the A4 pin
intact, tools/test_maya_quants 26 OK, serve/test_model_api 32 OK). One required plan item is not met in the final
state, which REVIEW-BRIEF routes to FIX-FIRST whatever the reason.

## Findings

### FIX-FIRST

1. **PLAN item 3 is not met in the final state: docs/research/MENU-TEXTS-142.md's file:line places are stale -
   26 of its 27 distinct places point at the wrong line, and the doc exists so Ken reads the right code before
   approving the texts.**
   - PLAN item 3: "docs/research/MENU-TEXTS-142.md: correct the file:line places; the texts themselves stay word
     for word (Ken has them to approve)." The doc's own header: "Every text shown to the user ... exactly as the
     ported code shows it, with its place. The owner reads this before the texts ship."
   - The places were correct when corrected (1b734e792d - verified: tree_rec at saguaro.py:6480,
     choose_quant_tree at :6575, the all-front refusal at :6611, front_rows at tools/quant_tree.py:783,
     branch_rows at :803, all at that commit). Two later commits on this branch shifted every referenced region
     and nothing re-pointed the doc:
     - 19c33a8c21 (step-4 fixes): +1 line at saguaro.py:257 (DS4_DEFAULT_QUANT), +7 in tree_model_id, +1 in
       tree_rec's docstring, +6 in tree_rec's ds4 arm, +1 in choose_ds4_quant, +9 in choose_qfn_quant.
     - 638050f2c4 (the A4 fix): +2 comment lines in tree_rec's glm arm (saguaro.py:6513-6514); tools/quant_tree.py
       grew unlisted() (~:373-390), the Tree.__init__ held filter (:575-578) and the _file_of held check
       (:611-615).
   - Verified at HEAD (scratch/check_places.py prints every referenced line; the symbol positions come from grep):
     - saguaro.py:6480 claims tree_rec - tree_rec is at 6488 (6480 is a docstring line of tree_model_id).
     - saguaro.py:6552 claims tree_offerable - it is at 6569 (6552 is tree_rec's qfn line).
     - saguaro.py:6575 (x2) claims choose_quant_tree - it is at 6592 (6575 is inside tree_offerable's docstring).
     - saguaro.py:6611 claims the all-front refusal - it is at 6628 (6611 is `default = i` inside
       choose_quant_tree).
     - saguaro.py:6704 claims quant_option - it is at 6721; :6749 claims tree_leaf_take - 6766; :6796 claims
       tree_route - 6813; :6809 (x2) claims tree_choose - 6826 (6809 is inside tree_leaf_take).
     - saguaro.py:3001 claims choose_model's EXL3 gate - the gate lambda is at 3002 (off by one).
     - saguaro.py:10770 claims ds4's EXL3 gate / offered - the gate lambda is at 10789; :12265 claims mm3's
       "not published yet" gate - it is at 12286; :12759 claims qfn_quant_fit - it is at 12777 (12759 is a
       catalog-table line); :12823 claims choose_qfn_quant's fit line - the function starts at 12818 and the
       refusal is ~12870 (12823 is its docstring); :14238 claims qwen4_fit_why - it is at 14265; :14298 claims
       qwen4_choice's fit-why gate - it is at 14328; :16069 claims ik2's "not published yet" - choose_ik2_quant
       starts at 16074 (16069 is inside ik2_recommend); :17498 claims NemoChonk's "not a pinned pack" - it is at
       17525; :17559 claims Glimmer's "not pinned yet" - it is at 17586 (17559 is `return pre`).
     - tools/quant_tree.py:451 claims fit_word - it is at 469; :466 claims state_of - 484; :506 claims File.row -
       524; :530 claims the Tree the Models page reads - class Tree is at 547; :783 claims front_rows - 807 (783
       is a blank line); :803 claims branch_rows - 827 (803 is `def _quant_of_key` - actively misleading).
   - This is the same class of defect the plan's conformance rule exists for: a required item not met in the
     branch's final state (REVIEW-BRIEF: "Any required item missing or 'deferred' by the coder is FIX-FIRST, never
     MERGE / MERGE-WITH-NITS, whatever the reason given"). The first review passed item 3 on the report's claim;
     the places had already drifted by 19c33a8c21 at that point, and the fix round widened the drift. Ken would
     read the wrong code when approving the texts.
   - Fix (coder's reach - mechanical, no scope decision, no missing tool): re-point every file:line place in
     docs/research/MENU-TEXTS-142.md to the current HEAD and verify each (scratch/check_places.py is a starting
     point). What must NOT change: the texts stay word for word (PLAN item 3; Ken's to approve) - in particular
     the GLM appendix texts keep the two UD-IQ picks and "unsloth (12 files)" even though the held tree no longer
     shows them (that text-vs-code discrepancy is disclosed at FIX-REPORT.md:129-136 and is Ken's call, not the
     coder's to reconcile); and the all-front refusal quote stays as the doc has it while the place moves to
     6628, where the code says "every file of {tree.name}'s front list..." (REPORT:69-71 - the discrepancy note
     should move with the place).

### Low

2. **(Carried from the previous review's finding 5, with its citation corrected.) The mm3 dropped row-text pins
   and FIX-REPORT's sibling-pin claim.** tools/test_setup_mm3.py's rewritten test_amd_quants_offered no longer
   pins `assertNotIn("experimental", ...)` or `all("text only" not in r[2], ...)` on the menu rows. FIX-REPORT.md:86
   says both invariants are pinned by siblings "at tools/test_setup_mm3.py:46,457" (experimental) and ":47"
   (text only). Verified at HEAD: the text_only invariant is solidly pinned - test_amd asserts
   `check_hip_pc(text_only=False)` at tools/test_setup_mm3.py:54 (docstring at :47). But the ":46,457" citation
   for the experimental warning is inaccurate: :46 is a docstring and :457 patches warn to a no-op (it pins
   "not refused", not the marker's absence), and test_amd itself asserts `said == []` (:56) - so the negative pin
   "mm3's menu row does not say experimental" now has no direct pin in this module (GLM's equivalent is pinned at
   tools/test_maya_models.py:92,472). Not blocking: the rewritten test still answers (the per-backend
   recommendation exactly, EXL3 and a GGUF on the front), the UI shape changed under it (tree rows), and the
   previous review already judged this not-a-loss. The manager may want the negative pin re-added on the tree's
   rows; the coder may fix the FIX-REPORT citation.

3. **(New.) docs/MODELS.md's "Every published file" intro and the generated table now over-state for GLM, and
   the over-statement is not disclosed.** The intro (docs/MODELS.md:531-540) says "The setup offers them as a
   tree", and tools/gen_models_tree_table.py:9-10 claims "this table and the menu tell one story"; the table
   lists all 12 unsloth GLM files including the four UNLISTED quants (UD-IQ1_S, UD-IQ2_XXS, UD-IQ3_XXS,
   UD-IQ4_XS - families/glm.py:22), while since 638050f2c4 the tree offers 8 (tools/test_maya_models.py:53 pins
   "unsloth (8 files)"). The table itself is right by design - it is the catalog's truth ("Every published
   file"), it regenerates byte-identically (verified), and A4 keeps the four downloadable by --model/--quant name
   (families/glm.py:19-22) - but the "the setup offers them" claim and the one-story claim are no longer true of
   GLM, and neither REPORT's addendum nor FIX-REPORT's Ken note (which covers MENU-TEXTS only) says so. Fix: a
   one-sentence qualification in the section's static intro (the table between the markers stays generated as
   is) and a line to Ken in the report - the same "texts are Ken's" handling as finding 1's GLM appendix.

### Notes (no action required)

- FIX-REPORT.md:98 describes test_setup_qfn's one skip as "the three serve.server tests skip without the .venv
  packages". The actual skip (scratch/review2/tools.test_setup_qfn.out:101) is "ref/ is not in the checkout" -
  the worktree-local ref/ folder test, present in the base at d4bdf7d066's tools/test_setup_qfn.py:1822.
  Pre-existing either way; the conclusion holds, the reason is misstated.
- The MENU-TEXTS GLM appendix texts (two UD-IQ picks, "unsloth (12 files)", the four held quants' branch rows at
  :121-138, :166-183, :211-228, :256-273) are stale against the held tree - disclosed at FIX-REPORT.md:129-136,
  texts frozen per PLAN item 3, Ken's call (re-record against the held tree, or lift A4). When finding 1's
  re-point happens, these texts must not move.

## Checks that passed (no finding)

- **The A4 fix (638050f2c4) is correct and complete.** The tree filters UNLISTED on every offering surface:
  Tree.__init__ skips held catalog quants (tools/quant_tree.py:575-578), _file_of refuses a held quant (611-615),
  the two UD-IQ front picks are dropped (104-110, "unsloth:UD-Q2_K_XL" - not held - stays), and tree_rec's glm
  opts filter UNLISTED exactly as choose_model's own candidates do (saguaro.py:6512 vs :3005), so "never
  recommended" holds on the recommendation path too. unlisted() reads families/glm.py:22 as the one source
  (tools/quant_tree.py:373-390, with a sys.path fallback for a tools/-only import). QT.resolve / QT.matches are
  deliberately unfiltered - A4 keeps the held quants downloadable by --model/--quant name
  (families/glm.py:19-22; tools/test_maya_quants 26 OK pins the aliases). Every surface reads the same filtered
  Tree: the text menu and TUI (saguaro.py:6592 choose_quant_tree), and the Models page's download list
  (serve/model_pull.py:319-325 trees()). The A4 pin (tools/test_maya_models.py:55 assertNotIn "UD-IQ") is KEPT
  and passes; "unsloth (8 files)" is the prescribed fix's consequence, not a weakened assertion.
- **The previous review's finding 3 is resolved:** REPORT-all-quants-fix-142.md:100-117 (addendum, b545e956bf,
  append-only - the cited lines untouched) discloses that the tree offered the four UD quants while the report's
  "UNLISTED ... keep their HEAD call sites" was true only of the flat menu, and how 638050f2c4 reconciles the two.
- **The previous review's finding 4 (feature-OFF qfn rec) - confirmation accepted.** choose_qfn_quant's flat-menu
  rec is qfn_recommended_quant over the chosen cards (saguaro.py:12843, used at :12856), the refusal at ~:12870
  is the flow's pre-existing one over all chosen cards, unchanged. FIX-REPORT.md:59-81 confirms the change is
  intended with evidence: best_gpus is not idempotent on a mismatched --gpus set (16+8, 24+8 reduce to the single
  large card), the base and new recs agree for every QFN_RECOMMEND quant on every probed input, and the
  one-source refactor is what keeps the tree's mark and the -y answer from drifting (pinned at
  tools/test_quant_tree_wiring.py:762-769). The feature-OFF rule is met in behaviour on every probed input; the
  code path is the disclosed refactor. (The previous review asked for exactly this confirmation or a revert; the
  confirmation is given.)
- **Plan item 2's proof holds at HEAD.** saguaro.py's diff against the base is 657 insertions / 21 deletions;
  all 21 removed lines are comment/docstring or the rec computation each tree path replaces (verified line by
  line; the report's enumeration at REPORT:32-42 matches, its group counts approximate). glm_rec_leaf
  (saguaro.py:2565) re-expresses the removed inline ladder rule-for-rule. The seven restorations' nine call
  strings are present in HEAD's saguaro.py and ABSENT from the old port tip (17ff8b30b1 - verified read-only via
  git show + grep, scratch/), so tools/test_setup_restored.py's wiring assertions fail there as PLAN item 2
  requires; 17 OK here. DS4_DEFAULT_QUANT is defined (saguaro.py:257 - the latent AttributeError is fixed).
- **No weakened assertion in the fix round or the test alignments.** test_maya_models' tree-shape rewrite keeps
  the default answer, the A4 pin and the by-hand behaviour; test_setup_ds4's alignment keeps the -y rule, the
  by-hand and before-file defaults and the checkpoint-naming prompt (diff scan: every removed assertion has a
  tree-shaped replacement pinning the same invariant; 137 OK); test_quant_tree_wiring's opts mirror now carries
  choose_model's UNLISTED filter (a strengthening of the mirror's fidelity, 52 OK); test_setup_qfn's rewrite
  keeps the rec/default/refusal invariants and adds the "recommended for this PC" mark pin (237 OK, skipped=1
  pre-existing).
- **Generated file:** serve/qfn_engine.py not in the diff; docs/MODELS.md's tree-table regenerates
  byte-identically (tools/gen_models_tree_table.py run, table compared - match).
- **Locks / threads / stdout:** no new lock or thread in the diff (the diff adds no threading construct);
  Puller.start runs _tree_leaf (trees(), the saguaro import, the card read) BEFORE acquiring Puller._lock
  (serve/model_pull.py:407-420) and Pull's reader thread takes Pull's own lock - no nested acquire of a
  non-reentrant lock. No new stdout line on the server or menu paths (the tree renders through the existing
  choose/warn/say/fail).
- **Paths / secrets:** no path outside the repo in code (the only /opt/llm hits are the allowed .venv
  interpreter named in the reports); no secret - the "token" hits are the NLP term and docs text telling users
  to supply their own Hugging Face token for a gated repo.
- **D-069 (no card-product-name decision):** hardware_class (tools/quant_tree.py:423-447) classifies purely by
  card count and per-card VRAM (`n == 4 and per < 20` -> "4xt4"); "T4"/"4x T4" appear only as class labels and
  measured-layout notes. No new product-name decision.
- **Push:** not done - the manager's job (REVIEW-BRIEF); the branch's commits on the local branch satisfy the
  plan. Not a finding.

## Plan conformance

| Item | Status |
|---|---|
| 1. Redo the port onto today's HEAD (this base is the root; only the menu's own changes come onto it; bring over the branch's other files) | done - 0d53668f85; the tree's UNLISTED collision with HEAD's A4 hold (the previous review's finding 1) is fixed by 638050f2c4, so a HEAD feature is preserved on the tree path too (pin kept, passing) |
| 2. Prove it: saguaro.py's diff holds only menu work, every removed line listed with its reason, a test for each of the seven lost restorations that fails on the old branch | done - eb09709b53 + 19c33a8c21; the 21 removed lines verified comment/docstring or replaced rec computations (REPORT:32-42); tools/test_setup_restored.py 17 OK here, wiring calls absent from the old tip 17ff8b30b1 (verified) |
| 3. docs/research/MENU-TEXTS-142.md: correct the file:line places, texts stay word for word | MISSING in the final state - places were corrected at 1b734e792d but 19c33a8c21 + 638050f2c4 shifted every referenced region; 26 of 27 places are now wrong (finding 1). The texts stay word for word (correct - Ken's) |
| 4. All setup, menu, download and update tests | done - 37 modules run here, one at a time, CPU only, all green (table below), including the three the previous review flagged missing |
| Finish with REPORT-all-quants-fix-142.md | done - a294a6037c + addendum b545e956bf + FIX-REPORT.md 2acef0c982; the addendum discloses the tree's UNLISTED offering (previous finding 3 resolved) |

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent from this tree (verified by ls).
ref/RULES.md binds and was observed: no card run, no model start (CPU tests only); the build/HIP rules have
nothing to act on (no compiled file in the diff); commits are per piece, no push.

## Tests run here (one module per command, CPU only, /opt/llm/saguaro/.venv/bin/python, logs under scratch/review2/)

| module | result |
|---|---|
| tools.test_setup_all_gpus | 4 OK |
| tools.test_setup_amd | 39 OK |
| tools.test_setup_buildlog | 6 OK |
| tools.test_setup_clangcl | 48 OK |
| tools.test_setup_dash | 45 OK |
| tools.test_setup_data_folder | 14 OK |
| tools.test_setup_download | 5 OK |
| tools.test_setup_engine_env | 16 OK |
| tools.test_setup_find_models | 19 OK |
| tools.test_setup_hy4 | 39 OK |
| tools.test_setup_ik2 | 76 OK |
| tools.test_setup_intel | 14 OK |
| tools.test_setup_ling | 39 OK |
| tools.test_setup_memlock | 9 OK |
| tools.test_setup_menus | 21 OK |
| tools.test_setup_mm3 | 38 OK |
| tools.test_setup_model_folder | 35 OK |
| tools.test_setup_nemochonk | 32 OK |
| tools.test_setup_plan | 55 OK |
| tools.test_setup_quant_choices | 8 OK |
| tools.test_setup_restored | 17 OK |
| tools.test_setup_server_settings | 11 OK |
| tools.test_setup_tui | 25 OK |
| tools.test_setup_vswhere | 10 OK |
| tools.test_setup_qwen4 | 131 OK |
| tools.test_setup_glimmer | 34 OK |
| tools.test_setup_ds4 | 137 OK |
| tools.test_setup_qfn | 237 OK (skipped=1 - pre-existing, base's tools/test_setup_qfn.py:1822 "ref/ is not in the checkout") |
| tools.test_setup_preview | 26 OK (250 s) |
| tools.test_quant_tree | 17 OK |
| tools.test_quant_tree_wiring | 52 OK |
| tools.test_maya_models | 62 OK (the A4 pin at :55 intact and passing) |
| tools.test_maya_quants | 26 OK |
| tools.test_update_check | 12 OK |
| tools.test_update_cli | 85 OK |
| serve.test_model_api | 32 OK |
| serve.test_update | 31 OK |

Also run (not a test module): tools/gen_models_tree_table.py - the docs/MODELS.md tree-table regenerates
byte-identically (data only, no GPU, no network).

## GPU tests left to the manager

None. This branch is Python-side menu only: no GPU test binary, engine or card run is needed or was run. The
manager's card checks are unchanged by it. If a card check is ever wanted around the A4 hold, the one thing to
look at on hardware is that a GLM setup's screen shows no UD-IQ1_S / UD-IQ2_XXS / UD-IQ3_XXS / UD-IQ4_XS row
(tools/test_maya_models.py:55 pins it CPU-side, passing); the tree's per-backend state words on real cards are
the catalog's verdicts, untouched by this branch.