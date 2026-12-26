VERDICT: FIX-FIRST

Read-only review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` (the all-quants setup menu
redone onto today's HEAD) against PLAN-all-quants-fix-142.md and REPORT-all-quants-fix-142.md. CPU only: one
test module at a time on /opt/llm/saguaro/.venv/bin/python, no GPU test binary, engine, or nvidia-smi/rocm-smi
load; logs under scratch/review/. No compiled file (.cu/.cpp/.hpp/.cmake/CMakeLists) is in the diff - only
.py/.js/.css/.json/.md - so this branch has no HIP part and no CUDA target to build; that is stated here, not
deferred. serve/qfn_engine.py (the generated file) is not in the diff, so the generated-file rule is met
trivially.

The branch reproduces the single worst regression the motivating second look (ref/SECOND-LOOKS-142E.md item 1,
also its verdict section :357-362) was written to eliminate: the new tree defeats GLM's UNLISTED hold, the test
that pins that hold fails, and the plan's "run all menu/download tests" step was skipped over exactly that test.

## Findings

### FIX-FIRST

1. **The tree offers GLM's UNLISTED UD quants - the A4 hold is defeated and its test pin fails.**
   - tools/quant_tree.py:107 (`("unsloth:UD-IQ2_XXS", ...)`) and :110 (`("unsloth:UD-IQ4_XS", ...)`) are GLM
     front picks. Both names are in families/glm.py:22 `UNLISTED = ("UD-IQ1_S", "UD-IQ2_XXS", "UD-IQ3_XXS",
     "UD-IQ4_XS")`, whose comment at :19 says they "stay off the setup's screen (UNLISTED) ... until part B
     passes" (PLAN-glm-unsloth-prep A4: never offered, never recommended; families/glm.py:207 repeats it).
   - The tree is the model question now, so the new setup offers them. Running
     `tools.test_maya_models.ModelChoice.test_new_setup_offers_the_maya_quants` FAILS (1 of 62): the menu text
     it builds contains "2) UD-IQ2_XXS" and "4) UD-IQ4_XS", tripping the pin at tools/test_maya_models.py:55
     `self.assertNotIn("UD-IQ", text)` - commented "unsloth's UD ladder stays off the setup's screen until part
     B passes: families/glm.py's UNLISTED, PLAN-glm-unsloth-prep A4 - the review's nit 4's direct pin."
   - saguaro.py's flat menu still honours the hold (the UNLISTED filter at saguaro.py:2587 `--check` and
     :3005 `choose`), but the tree path does not: tools/quant_tree.py has no reference to UNLISTED anywhere. The
     hold is kept only on a path the model question no longer takes.
   - This is ref/SECOND-LOOKS-142E.md item 1 nearly verbatim - "glm's UNLISTED hold (PLAN-glm-unsloth-prep A4)
     is gone ... the tree and the flat menu now offer the four UD quants HEAD never offers ... a semantic
     collision between the two roots resolved silently, in favour of the tree, and not named in the port REPORT."
     fix-142 is the redo whose whole purpose (PLAN item 1) was to keep today's HEAD as the root; it kept the
     flat-menu hold but reproduced the regression through the tree.
   - The coder edited this very test to the tree's shape (the diff rewrites tools/test_maya_models.py:49-54 for
     D-068) and KEPT the A4 pin at :55 - then did not run it (finding 2), so the failure was never seen.
   - Fix: make the tree honour UNLISTED - drop the two UD picks at tools/quant_tree.py:107,110 and filter
     UNLISTED out of the GLM branch leaves - so the A4 pin holds. If the intent is instead that D-068's "every
     file of every quant maker" supersedes A4 for the tree, that is a manager/scope decision and the pin at :55
     would have to be weakened or removed, which REVIEW-BRIEF.md routes to the manager, not the coder. The
     weight of evidence (the pin, families/glm.py:22, saguaro.py:2587/3005, and SECOND-LOOKS item 1) is that A4
     holds and the tree must respect it.

2. **PLAN item 4 is missing: the changed menu/download/server tests were neither run nor reported.**
   - PLAN item 4: "All setup, menu, download and update tests."
   - `git diff --name-only` shows three changed test modules the report's step-4 table
     (REPORT-all-quants-fix-142.md:77-86) does not list: tools/test_maya_models.py (the menu/model question),
     tools/test_maya_quants.py (download), serve/test_model_api.py (server).
   - tools/test_maya_models.py FAILS (finding 1). The other two pass when run here (test_maya_quants 26 OK,
     serve/test_model_api 32 OK), but the coder ran neither, so the step-4 claim "all ... tests" is not met and
     the one that fails was never surfaced. A required plan item missing is FIX-FIRST whatever the reason
     (REVIEW-BRIEF.md).

### Medium

3. **The report does not name the tree's UNLISTED offering.** REPORT-all-quants-fix-142.md:20-21 states
   "UNLISTED, ds4's 12-23 reshaping and fit default, the sha256 inode/ctime cache and the seven step-4
   restorations ... keep their HEAD call sites" - true of saguaro.py's flat menu, but silent that the tree
   (tools/quant_tree.py:107,110) offers the four UD quants anyway. That is the same "resolved silently ... and
   not named in the report" defect SECOND-LOOKS item 1 flags. The report should disclose how the tree and the
   A4 hold are reconciled - or that they are not.

### Low

4. **Feature-OFF qfn recommendation computation changed.** choose_qfn_quant's flat-menu rec moved from the
   base's inline over all chosen cards (the removed line `rec = next((k for k in QFN_RECOMMEND if
   qfn_quant_fit(k, gpus, ram) is None), QFN_DEFAULT_QUANT)`) to `qfn_recommended_quant(gpus, ram, backend)`
   (saguaro.py:12841, used as the flat-menu rec at :12854), which re-selects the cards through `QF.best_gpus`
   (saguaro.py:12810). best_gpus is not idempotent on a mismatched `--gpus` set (verified: 16+8 GB and 24+8 GB
   reduce to the single large card), so for such a set the recommended mark/default can differ from the base,
   while the refusal at :12865 still prices on all chosen cards - rec and refusal can diverge. REVIEW-BRIEF.md
   requires feature-OFF behaviour unchanged (byte-identical paths). It is disclosed as a "one source" refactor
   (REPORT:36-38, P124o) and prices on the cards the QFN layout actually takes (arguably more correct), so it
   is not blocking - but the coder should confirm the feature-OFF rec change is intended, or keep the base's
   rec on the flat-menu path.

5. **test_setup_mm3's rewritten tree test dropped two row-text pins.** The AMD/NVIDIA offering test no longer
   asserts `assertNotIn("experimental", labels["EXL3"][2])` nor `all("text only" not in r[2] ...)`. Both
   invariants are still pinned by sibling tests in the same module (the EXL3 experimental warning on AMD at
   tools/test_setup_mm3.py:46,457; the HIP "does not say text only" note at :47), so this is not a loss - only
   a note that the tree-display test itself no longer carries them.

## Checks that passed (no finding)

- Generated file: serve/qfn_engine.py is not in the diff (its generator has been gone since 12-05).
- glm/mm3/ik2 rec refactors (glm_rec_leaf, mm3_rec_leaf, ik2_recommend read through tree_rec) are
  behaviour-preserving on the feature-OFF path - the rec rule is unchanged, only re-expressed as one source.
- The seven step-4 restorations (setup_build_meta, aside_checkout_conflicts, plan_engine_env, put_files_back,
  engine_knows, ds4_default_quant, qfn_peer_of) are defined and called in HEAD; tools/test_setup_restored.py
  (17 tests) passes here and fails on the old port tip, satisfying PLAN item 2's "a test for each ... that
  fails on the old branch." DS4_DEFAULT_QUANT's latent AttributeError is fixed (now defined, saguaro.py:257).
- Locks/threads/stdout: no new lock, thread, or mutex in any changed .py (the tree is a data/menu module); no
  new stdout line that could interleave.
- Paths/secrets: no path outside the repo except the allowed /opt/llm/saguaro/.venv interpreter; no secret -
  the only "token" hits are the NLP term ("top token") and a docs note telling users to supply their own
  Hugging Face token for a gated repo.
- D-069 (no card-product-name decision): hardware_class (tools/quant_tree.py:406-429) classifies a PC purely
  by card count and per-card VRAM (`n == 4 and per < 20` -> "4xt4"), never by product name; "4x T4"/"Tesla
  P40" appear only as class labels, measured-layout doc headings and notes. No new product-name decision.
- PLAN item 3 (docs/research/MENU-TEXTS-142.md): the report (REPORT:65-71) corrects 19 file:line places, keeps
  the texts word for word, and notes the one text-vs-code discrepancy (the all-front --yes refusal) without
  changing it - consistent with "places only, texts are Ken's to approve."

## Plan conformance

| Item | Status |
|---|---|
| 1. Redo the port onto today's HEAD (this base is the root; only the menu's own changes come onto it; bring over the branch's other files) | done - 0d53668f85; saguaro.py is HEAD + menu work and the HEAD-only features keep their call sites. Defect: the tree brought over defeats GLM's UNLISTED hold (finding 1), so a HEAD feature is not preserved on the path the model question now takes |
| 2. Prove it: saguaro.py's diff holds only menu work, every removed line listed with its reason, a test for each of the seven lost restorations that fails on the old branch | done - eb09709b53 + 19c33a8c21; the 21 removed lines are listed with reasons (REPORT:32-42); tools/test_setup_restored.py (17) passes here and fails on the old tip (REPORT:44-47) |
| 3. docs/research/MENU-TEXTS-142.md: correct the file:line places, texts stay word for word | done - 1b734e792d; 19 places corrected, texts unchanged, discrepancy noted (REPORT:65-71) |
| 4. All setup, menu, download and update tests | missing - the changed menu/download/server tests (tools/test_maya_models.py, tools/test_maya_quants.py, serve/test_model_api.py) are not in the step-4 run (REPORT:77-86); tools/test_maya_models.py fails (finding 1) |
| Finish with REPORT-all-quants-fix-142.md | done - a294a6037c; present but incomplete (omits the test_maya_models failure and the tree's UNLISTED offering - finding 3) |

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent from this tree (verified by ls).
ref/RULES.md binds and was observed (no card run, CPU tests only, no push); it holds no rule this menu diff
breaks.

## Tests run here (one module per command, CPU only, logs under scratch/review/)

tools.test_setup_restored 17 OK; tools.test_quant_tree 17 OK; tools.test_quant_tree_wiring 52 OK;
tools.test_setup_ds4 137 OK; tools.test_setup_qfn 237 OK (skipped=1, pre-existing); tools.test_setup_menus
21 OK; tools.test_setup_mm3 38 OK; tools.test_setup_qwen4 131 OK; tools.test_setup_glimmer 34 OK;
tools.test_setup_preview 26 OK (255 s); tools.test_maya_quants 26 OK; serve.test_model_api 32 OK;
tools.test_update_check 12 OK; tools.test_update_cli 85 OK; serve.test_update 31 OK; tools.test_maya_models
62 - 1 FAIL (test_new_setup_offers_the_maya_quants, finding 1).

The manager's GPU card checks are unchanged by this branch (Python-side menu only); nothing here replaces them.