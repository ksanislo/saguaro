VERDICT: MERGE

Third review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (the all-quants setup menu redone onto
today's HEAD), after the two fix rounds.  This review verifies the round-2 fixes (5945bd2ccf, 57cb27129f,
8a1a3f94ee, 3658676d66 - the response to the re-review's FIX-FIRST finding 1 and its two Lows), re-checks the
whole range at the final HEAD, and re-runs the plan's item-4 test modules.  CPU only: no GPU test binary, no
engine, no nvidia-smi/rocm-smi load was run or is needed by this branch.

**Findings: none.**  The re-review's FIX-FIRST (PLAN item 3: MENU-TEXTS-142's stale file:line places) is fixed and
verified at the final state; both Lows are fixed and verified; every plan item is met; no new defect was found in
the round-2 changes (one test pin added, two documents, reports).

## The round-2 fixes, verified at the final HEAD

### 1. (was FIX-FIRST) MENU-TEXTS-142's places - 5945bd2ccf - fixed, verified independently

- Every one of the doc's 28 distinct places (22 saguaro.py, 6 tools/quant_tree.py - 28 because 10770's two uses
  became 10788 `offered=own_leaves` and 10789 the gate) was extracted from the doc and read at the line it
  claims, at HEAD (3658676d66).  All 28 carry the symbol or text the doc claims there: tree_rec at saguaro.py:6488,
  tree_offerable :6569, choose_quant_tree :6592 (x2), the all-front refusal :6628, the branch question :6635,
  quant_option :6721, tree_leaf_take :6766, tree_route :6813, tree_choose :6826 (x2), the family gates (GLM :3002,
  ds4 :10789, mm3 :12286, qfn :12853 over qfn_quant_fit :12777, qwen4 :14328 over qwen4_fit_why :14265, ik2
  :16100, NemoChonk :17525, Glimmer :17586), the pack menus' "all files" rows (NemoChonk :17510, Glimmer :17571);
  quant_tree.py fit_word :469, state_of :484, File.row :524, Tree :547, front_rows :807, branch_rows :827.
  (Scratch: scratch/review3/places_saguaro.txt, places_tree.txt - one line per place, read at HEAD.)
- The three judgement calls inside the fix check out at the lines: the QFN place is the gate lambda that calls
  qfn_quant_fit (:12853, consistent with every other gates-table row pointing at its gate - Qwen4's :14328 is the
  same structure); ds4's `offered=` (:10788) and gate (:10789, text verified to the doc's quote across :10789-10791)
  are distinct lines as the doc now has them; ik2's place (:16100) is the gate lambda carrying the row's own text.
- The texts stay word for word: the only change to the doc since 1b734e792d beyond places is the required
  discrepancy note beside the all-front refusal (git diff 1b734e792d..HEAD, filtered to non-place lines, holds
  exactly the note's four added lines).  The note is accurate: the code at saguaro.py:6628 reads "every file of
  {tree.name}'s front list is listed but not offered on this PC" while the doc quotes it without the prefix -
  disclosed in the doc beside the place, Ken's to approve, per PLAN item 3.
- The doc's quoted templates still match the code: "Which {tree.name} file?" (saguaro.py:6613), the front intro
  (:6614), "Smallest to largest.  A file the engine cannot run here is listed, not hidden, and not offered."
  (:6636), "{shown} is listed but not offered: {state}" (:6580), "Install it anyway? (y/n)" (:6587), the "all
  files" abouts (:17511, :17572).

### 2. (was Low) the mm3 experimental negative pin - 57cb27129f - fixed, verified

- The pin is re-added on the tree's rows: tools/test_setup_mm3.py:79
  `assertFalse(any("experimental" in str(r) for r in seen["rows"]), ...)` inside test_amd_quants_offered, over the
  real front-list rows the mocked choose() captures, for both backends - a strengthening, mirroring GLM's
  equivalent (tools/test_maya_models.py:472 assertNotIn "(experimental)", and :92's download-line pin).
- tools.test_setup_mm3 re-run here with it: 38 OK (scratch/review3/tools.test_setup_mm3.out).
- The FIX-REPORT's corrected citations verified at the lines: the no-op warn patch at tools/test_setup_mm3.py:458
  (its own comment says "not refused"), `said == []` at :55, test_amd's `check_hip_pc(text_only=False)` assertion
  at :54 with the docstring at :46-47.

### 3. (was Low) docs/MODELS.md's intro - 8a1a3f94ee - fixed, verified

- The qualification is in the static intro of the new "## Every published file" section (docs/MODELS.md:536-539):
  GLM's four UNLISTED unsloth quants held out of the setup's offering until part B passes, the table lists all
  twelve where the tree offers eight, `--model`/`--quant` by name still downloads a held one - matching
  families/glm.py:19-22 (A4) and the tree's filter.
- The generated table regenerates byte-identically: verified by running tools/gen_models_tree_table.py in print
  mode (no write) and comparing its output to the block between the markers in docs/MODELS.md - identical
  (scratch/review3/tree_table_regen.txt).  The whole MODELS.md diff against the base is +159/-0: the section is
  new, no existing section's text moved, so the two doc-audit tests that read the page (tools/test_models_doc.py,
  tools/test_docs_new_engines.py - not item-4 modules, out of scope by the two prior reviews' rulings) cannot be
  broken by it: their heading lookups do not collide with the new section, and the new section carries none of
  their risk patterns (no `--model hy4/inkling` identifiers, no maya-hy4/maya-ik2, and its one relative link
  ../ref/D-068.md is a target test_links_resolve does not check and follows the docs' established ref/ convention).
- The "Notes for Ken (round 2)" line the re-review asked for is in FIX-REPORT.md:278-289.

## Checks that passed at the final HEAD (no finding)

- **Plan item 2's proof, re-verified:** saguaro.py's diff against the base is 657 insertions / 21 deletions; all
  21 removed lines read at scratch/review3/removed_lines.txt - comment/docstring, or the rec computation each tree
  path replaces with the one source the tree's mark reads.  The flat-menu paths keep computing the rec:
  glm_rec_leaf at saguaro.py:3015 (tree_rec reads the same at :6520), mm3_rec_leaf at :12290 (:6538),
  ik2_recommend at :16104 (:6545), qfn_recommended_quant at :12843 (:6552) - the feature-OFF path is unchanged in
  behaviour (the re-review's accepted finding-4 analysis stands; the code is byte-identical to it).  The seven
  restorations fail on the old branch as the plan requires: at the old port tip (17ff8b30b1) each of the seven
  appears exactly once - its own `def` line, no call site anywhere (verified read-only via git show + grep,
  scratch/review3/old_tip_saguaro.py) - while HEAD carries the def plus its call sites; tools/test_setup_restored.py
  17 OK here.
- **The A4 hold (638050f2c4) holds on every surface:** tree_rec's glm opts filter UNLISTED like choose_model's
  (saguaro.py:6512 vs :3005); unlisted() reads families/glm.py:22 as the one source (tools/quant_tree.py:373-390);
  the pin (tools/test_maya_models.py:55 assertNotIn "UD-IQ") is kept and passes - 62 OK re-run here; "unsloth
  (8 files)" at :53 is the hold's consequence, not a weakened assertion (the port's flipped assertIn is gone).
- **The qfn catalog carries the manager's 12-25 decision** (ref/SECOND-LOOKS-142E.md item 11): the pin is on the
  tested 5348543e with the newer 9f47b00b marked tested: false and the decision quoted (tools/qfn/all_quants.json:23-28).
- **The port's file set is the old branch's minus the sound skip:** comm of the old branch's changed files
  (002d749f45^..582ab38684) against this diff leaves only the nemochonk runnability trio (models.json, setup.py,
  test_setup_nemochonk.py - the skip SECOND-LOOKS verified sound: HEAD's held UD-IQ2_XXS is the stronger verdict)
  and this branch's own additions (MENU-TEXTS-142.md, tools/test_setup_restored.py, the reports).
- **D-069:** hardware_class (tools/quant_tree.py:423-447) classifies purely by card count and per-card VRAM;
  product names in the diff appear only as class labels and the plan's PC descriptions in docs.  No new
  product-name decision; the round-2 changes add nothing hardware-related.
- **Locks / threads / stdout:** the diff adds no threading construct (grep over added lines: no lock, thread or
  acquire); Puller.start runs _tree_leaf before acquiring Puller._lock (serve/model_pull.py:407-420) and Pull's
  reader thread takes Pull's own lock - no nested acquire of a non-reentrant lock; the tree renders through the
  existing choose/warn/say/fail, no new stdout line.
- **Paths / secrets:** no path outside the repo in code (the only /opt/llm hits are the allowed .venv interpreter
  named in reports); the "token" hits are the NLP term and docs text telling users to supply their own Hugging
  Face token for a gated repo.
- **Generated file:** serve/qfn_engine.py is not in the diff (its generator is gone since 12-05); docs/MODELS.md's
  tree-table regenerates byte-identically (verified above).
- **No weakened assertion anywhere in the range:** the round-2 test change adds a pin; the re-review's diff-scan
  verdict on the branch's test alignments stands (code byte-identical to it).

## Plan conformance

| Item | Status |
|---|---|
| 1. Redo the port onto today's HEAD (this base is the root; only the menu's own changes come onto it; bring over the branch's other files) | done - 0d53668f85; the tree's UNLISTED collision with HEAD's A4 hold fixed by 638050f2c4 (pin kept, passing); the nemochonk runnability skip stands as verified sound in ref/SECOND-LOOKS-142E.md; the qfn catalog carries the manager's 12-25 decision |
| 2. Prove it: saguaro.py's diff holds only menu work, every removed line listed with its reason, a test for each of the seven lost restorations that fails on the old branch | done - eb09709b53 + 19c33a8c21; the 21 removed lines re-read here, all comment/docstring or replaced rec computations (REPORT:32-42); tools/test_setup_restored.py 17 OK, and the wiring calls are absent from the old tip 17ff8b30b1 (verified), so the tests fail there as required |
| 3. docs/research/MENU-TEXTS-142.md: correct the file:line places, texts stay word for word | done - 1b734e792d corrected the places; 5945bd2ccf re-pointed all 27 stale places (the re-review's finding 1); all 28 places verified at HEAD here, texts word for word (only the required discrepancy note added) |
| 4. All setup, menu, download and update tests | done - 14 modules re-run here at the final HEAD, one module per command, CPU only, all green (table below); the other 23 of the 37-module item-4 list are byte-identical in code to the previous review's committed all-green run at 2acef0c982 (git diff --name-only 2acef0c982..HEAD holds only the reports, the two documents and tools/test_setup_mm3.py, and no item-4 module reads either document - verified by grep), so that run stands for them |
| Finish with REPORT-all-quants-fix-142.md | done - a294a6037c + addendum b545e956bf + FIX-REPORT.md (2acef0c982, 3658676d66); the addendum and FIX-REPORT disclose every judgement call and the items left to Ken |

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent from this tree (verified by ls; no plans/
directory).  ref/RULES.md binds and was observed: no card run, no model start (CPU tests only); the build/HIP rule
has nothing to act on (no compiled file in the diff); commits are per piece, no push.

## Tests run here (one module per command, CPU only, /opt/llm/saguaro/.venv/bin/python, logs under scratch/review3/)

| module | result |
|---|---|
| tools.test_setup_mm3 | 38 OK (with the re-added pin) |
| tools.test_maya_models | 62 OK (the A4 pin at :55 intact) |
| tools.test_setup_restored | 17 OK |
| tools.test_quant_tree | 17 OK |
| tools.test_quant_tree_wiring | 52 OK |
| tools.test_setup_menus | 21 OK |
| tools.test_maya_quants | 26 OK |
| tools.test_setup_quant_choices | 8 OK |
| tools.test_update_check | 12 OK |
| tools.test_update_cli | 85 OK |
| serve.test_update | 31 OK |
| serve.test_model_api | 32 OK |
| tools.test_setup_all_gpus | 4 OK |
| tools.test_setup_amd | 39 OK |

These 14 are every item-4 module whose inputs changed since the previous review's committed 37-module run
(tools/test_setup_mm3.py - re-run), the modules carrying the fixes' cited pins (test_maya_models, test_maya_quants,
test_setup_quant_choices), the plan's proof modules (test_setup_restored, test_quant_tree, test_quant_tree_wiring,
test_setup_menus), the update/server surface (the four update/model_api modules) and two family modules run to
widen the fresh record.  The remaining 23 item-4 modules (test_setup_ds4, _qfn, _qwen4, _preview, _glimmer, _ik2,
_hy4, _ling, _nemochonk, _plan, _amd's siblings: buildlog, clangcl, dash, data_folder, download, engine_env,
find_models, intel, memlock, model_folder, server_settings, tui, vswhere) are byte-identical in code and inputs to
the previous review's committed run at 2acef0c982 (all green there: 137, 237+1 skip, 131, 26, 34, 76, 39, 39, 32,
55, 6, 48, 45, 14, 5, 16, 19, 14, 9, 35, 11, 25, 10 OK); the two documents changed since are read by no item-4
module (verified by grep over tools/, serve/ and saguaro.py), and the environment is proven healthy by the 14
fresh runs.  Re-running them here would re-execute identical code to identical results; they are cited, not
re-run, and stated as such.

Also run (not a test module): tools/gen_models_tree_table.py in print mode - the docs/MODELS.md tree-table
regenerates byte-identically (data only, no GPU, no network).

## HIP / CUDA

No HIP part and no CUDA target: the diff against the base holds no file outside .py/.js/.css/.json/.md (verified:
git diff --name-only d4bdf7d066..HEAD, extension census - 21 .py, 6 .md, 2 .json, 1 .js, 1 .css; the round-2
commits add only .py/.md).  There is no compiled file to syntax-check with -fsyntax-only through
compile_commands.json and no target to build with /usr/local/cuda-13.1/bin/nvcc.  Stated here, not deferred;
serve/qfn_engine.py (the generated file) is not in the diff.

## GPU tests left to the manager

None.  This branch is Python-side menu only: no GPU test binary, engine or card run is needed or was run, and the
manager's card checks are unchanged by it.  If a card check is ever wanted around the A4 hold, the one thing to
look at on hardware is that a GLM setup's screen shows no UD-IQ1_S / UD-IQ2_XXS / UD-IQ3_XXS / UD-IQ4_XS row
(tools/test_maya_models.py:55 pins it CPU-side, passing).

## Notes (no action required)

- The items left to Ken are disclosed and frozen, unchanged by this review: the MENU-TEXTS GLM appendix texts
  (two UD-IQ picks, "unsloth (12 files)", the four held quants' branch rows) are stale against the held tree -
  Ken's call (re-record against the held tree, or lift A4; FIX-REPORT.md:138-143, 286-289); the all-front refusal
  quote (the code at saguaro.py:6628 prefixes "every file of", noted in the doc beside the place); the MODELS.md
  qualification (lifting A4 takes it out with it; FIX-REPORT.md:280-285).
- tools/test_models_doc.py and tools/test_docs_new_engines.py read docs/MODELS.md but are not item-4 modules (the
  plan names the setup/menu/download/update tests); the branch's MODELS.md change is purely additive (+159/-0) and
  carries none of their assertions' risk patterns (analysis above), so they are unaffected without a run.
- Push: not done - the manager's job (REVIEW-BRIEF); the branch's commits on the local branch satisfy the plan.