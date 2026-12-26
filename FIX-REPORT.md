# FIX-REPORT - all-quants-fix-142, after REVIEW-RESULT.md (VERDICT: FIX-FIRST)

What this run did: read REVIEW-RESULT.md against PLAN-all-quants-fix-142.md, fixed every FIX-FIRST finding and
the cheap nits, committed each fix, re-ran the plan's item-4 test list in full (one module per command, CPU
only, logs under scratch/), and wrote this report.  Constraints kept: no GPU anything (no CUDA/HIP test binary,
no engine, no nvidia-smi / rocm-smi load - nothing here needed one); worktree only, relative paths only; no
sub-agents; temp files and outputs under scratch/.

Commits, in order:

| commit | what |
|---|---|
| 638050f2c4 | finding 1: the tree honours GLM's UNLISTED hold (tools/quant_tree.py, saguaro.py, two test alignments) |
| b545e956bf | finding 3: REPORT-all-quants-fix-142.md addendum - the tree's UNLISTED offering disclosed and reconciled |
| (this file) | findings 2, 4, 5 and the run record - FIX-REPORT.md |

## Finding 1 (FIX-FIRST): the tree offered GLM's UNLISTED UD quants - the A4 hold was defeated, the pin failed

Fixed - 638050f2c4.  The review's prescribed fix, taken as written (the weight of evidence - the pin at
tools/test_maya_models.py:55, families/glm.py:22, saguaro.py:2587/3005, ref/SECOND-LOOKS-142E.md item 1 - is
that A4 holds and the tree must respect it; the scope question is NOT taken here):

- tools/quant_tree.py: the two UD-IQ front picks ("unsloth:UD-IQ2_XXS", "unsloth:UD-IQ4_XS") are dropped from
  TABLES["glm"]["picks"]; "unsloth:UD-Q2_K_XL" stays (it is not in UNLISTED).
- tools/quant_tree.py: new unlisted(model_id) reads families/glm.py's UNLISTED - the one source, never copied
  here.  Tree.__init__ filters the held quants out of the GLM branch leaves (the unsloth branch is 8 files
  where it was 12: UD-IQ1_S, UD-IQ2_XXS, UD-IQ3_XXS, UD-IQ4_XS out; UD-IQ1_M stays - it is not held), and
  _file_of refuses a held quant, so no pick, branch file or inserted recommendation can name one.  Every
  surface reads the same Tree - the text menu, the TUI and the Models page's download list
  (serve/model_pull.py's trees()) - so the hold holds on all of them at once.
- saguaro.py: tree_rec's glm opts now filter UNLISTED like choose_model's own candidates (saguaro.py:3005) -
  A4's "never recommended" now holds on the recommendation path too (before, a PC whose largest fitting GGUF
  was a held UD quant could be marked with one).  On the plan's four PCs and the no-cards case the pick is
  unchanged (tools/test_quant_tree_wiring.py's PLAN_PCS and no-cards tests pass; probed by hand too).
- tools/test_maya_models.py: the A4 pin (assertNotIn "UD-IQ", :55) is KEPT and passes; the branch-count
  assertion beside it moved "unsloth (12 files)" -> "unsloth (8 files)" with the hold, noted inline.
  tools/test_quant_tree_wiring.py: the two opts computations that claim to mirror choose_model's candidates
  now carry the same UNLISTED filter they were missing.
- Untouched on purpose: QT.resolve / QT.matches and the --model / --quant paths - A4 keeps the held quants
  "downloadable by --model name and verified by sha256 like every entry" (tools/test_maya_quants.py pins the
  --model aliases; 26 OK).  The hold is on offering and recommending, which is what the tree no longer does.
- serve/qfn_engine.py: not in the diff, not touched (its generator has been gone since 12-05).

## Finding 2 (FIX-FIRST): the changed menu/download/server tests were neither run nor reported

Fixed - run here, one module per command, CPU only, logs under scratch/ (fix_*.out).  The three modules the
branch's step-4 table omitted are all in the table below and pass: tools/test_maya_models.py 62 OK (it was
"62 - 1 FAIL" before the fix - the failure was finding 1's), tools/test_maya_quants.py 26 OK,
serve/test_model_api.py 32 OK.  The full item-4 list (all 16 modules the review ran) was re-run after the fix;
all green.  PLAN item 4 is now met by a run, not a claim.

## Finding 3 (Medium): the report did not name the tree's UNLISTED offering

Fixed - b545e956bf: REPORT-all-quants-fix-142.md carries an addendum (append-only; every line the review
cites - :20-21, :32-47, :65-71, :77-86 - is untouched) disclosing that the tree offered the four UD quants
while the report's "UNLISTED ... keep their HEAD call sites" was true only of the flat menu, and how
638050f2c4 reconciles the tree with the A4 hold.  This report's finding 1 says the same.

## Finding 4 (Low): feature-OFF qfn recommendation computation changed

Confirmed intended - kept, no code change.

- The review's facts re-verified here (scratch/fix4_best_gpus_probe.out): QF.best_gpus is not idempotent on a
  mismatched --gpus set - 16+8 GB and 24+8 GB reduce to the single large card - and choose_qfn_quant's rec is
  qfn_recommended_quant (saguaro.py:12843 after the fix, used at :12856; the review's :12841/:12854), which
  re-selects the cards through it, while the refusal (:12867, qfn_quant_fit over all chosen cards) is the
  flow's pre-existing one, unchanged.
- Why kept rather than reverted to the base's inline rec: (a) it is the one source the tree's mark reads -
  tree_rec's qfn branch - and the branch's own wiring tests pin tree_rec("qfn") == qfn_recommended_quant
  (tools/test_quant_tree_wiring.py:762-769); putting the base's rec back on the flat-menu path would drift the
  mark and the default apart on exactly the mismatched sets the review names - the defect F2/P124o removed,
  disclosed at REPORT-all-quants-fix-142.md:36-38.  (b) It prices the rec on the cards the QFN layout actually
  takes (best_gpus on NVIDIA, the one RDNA card on AMD - set_up_qfn refuses the others), which is what the
  engine builds.  (c) The difference is latent, not live: probed, on the review's own mismatched sets
  (16+8, 24+8) at RAM 16-96 GB, the all-cards and the subset fit verdicts agree for every quant of
  QFN_RECOMMEND - base rec == new rec (ud-q4_k_xl) everywhere - so the feature-OFF rec does not change on any
  input probed, and where the two pricings could part, the subset is the more conservative (a card the layout
  drops cannot make the rec larger than the layout runs).
- The review's alternative (keep the base's rec on the flat-menu path) was weighed and not taken: it would
  re-introduce mark/answer drift for a behavioural difference that does not materialise on any input probed.
  REVIEW-BRIEF's feature-OFF rule is met in behaviour; the code path is the disclosed one-source refactor.

## Finding 5 (Low): test_setup_mm3's rewritten tree test dropped two row-text pins

Noted, no change - the review records that the HIP "does not say text only" invariant is still pinned by a
sibling test (test_amd's check_hip_pc(text_only=False) at tools/test_setup_mm3.py:54, its docstring at
:47), so nothing is lost there.  Re-adding the pins to the tree-display test would duplicate pins the
review itself calls not a loss; the module passes as it stands (38 OK, re-run here).

Correction (round 2, the re-review's finding 2): the round-1 citation for the experimental warning
(":46,457") was inaccurate - :46 is a docstring, the warn patch at :458 is a no-op (it pins "not refused",
not the marker's absence) and test_amd asserts said == [] at :55 - so the negative pin "mm3's menu row
does not say experimental" had no direct pin in the module (GLM's equivalent is pinned at
tools/test_maya_models.py:92,472).  Round 2 re-adds the pin on the tree's rows in test_amd_quants_offered
(38 OK with it); the invariant is directly pinned again.

## Plan item 4 - the test list, re-run after the fix (one module per command, CPU only)

| module | result |
|---|---|
| tools.test_setup_restored | 17 OK |
| tools.test_quant_tree | 17 OK |
| tools.test_quant_tree_wiring | 52 OK |
| tools.test_setup_ds4 | 137 OK |
| tools.test_setup_qfn | 237 OK (skipped=1, pre-existing - the three serve.server tests skip without the .venv packages) |
| tools.test_setup_menus | 21 OK |
| tools.test_setup_mm3 | 38 OK |
| tools.test_setup_qwen4 | 131 OK |
| tools.test_setup_glimmer | 34 OK |
| tools.test_setup_preview | 26 OK (244 s) |
| tools.test_maya_quants | 26 OK |
| tools.test_maya_models | 62 OK (was 62 - 1 FAIL before the fix) |
| serve.test_model_api | 32 OK |
| tools.test_update_check | 12 OK |
| tools.test_update_cli | 85 OK |
| serve.test_update | 31 OK |

## HIP / CUDA

No HIP part and no CUDA target: the branch's diff against the base (d4bdf7d..HEAD, re-checked after the fix -
git diff --name-only holds no file outside .py/.js/.css/.json/.md) contains no compiled file, so there is
nothing to syntax-check with -fsyntax-only through compile_commands.json and no target to build with
/usr/local/cuda-13.1/bin/nvcc.  This is stated, not deferred (the review says the same, and the branch's own
report states it).  The fix commits add only .py changes - still no compiled file.

## GPU tests left to the manager

None were run here and none are needed by this branch or its fix (Python-side menu only - the review's own
words: "The manager's GPU card checks are unchanged by this branch; nothing here replaces them").  The list
of GPU checks that remain the manager's, unchanged: whatever card runs the branch's REPORT left open - there
are none new in it or in this fix.  If a card check is ever wanted around the A4 hold, the one thing to look
at on hardware is that a GLM setup's screen shows no UD-IQ1_S / UD-IQ2_XXS / UD-IQ3_XXS / UD-IQ4_XS row
(tools/test_maya_models.py:55 pins it CPU-side); the tree's per-backend state words on real cards are the
catalog's verdicts, untouched by this fix.

## Notes for Ken / the manager

- docs/research/MENU-TEXTS-142.md records the GLM tree text WITH the two UD-IQ picks, "unsloth (12 files)"
  and the four held quants' branch rows (:121-138, :166-183, :211-228, :256-273).  PLAN item 3 keeps its
  texts word for word (Ken's to approve) and the review accepted the report's handling, so it is NOT changed
  here; the live menu no longer shows those rows - a second text-vs-code discrepancy beside the one the report
  already notes (the all-front --yes refusal, saguaro.py:6628).  Ken's call: re-record the GLM texts against
  the held tree, or lift A4 himself.
- The A4-vs-D-068 scope question (whether "every file of every quant maker" supersedes the hold for the tree)
  stays the manager's if it is ever to be decided the other way; this fix keeps the pin, per the review's
  weight of evidence, and REVIEW-BRIEF routes a pin's weakening to the manager, not the coder.