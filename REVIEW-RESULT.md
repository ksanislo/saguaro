# REVIEW-RESULT.md - review of `git diff ec20e9978..HEAD` (branch saguaro/q1-dm1-qwen4-dmtp)

**Verdict: MERGE-WITH-NITS** - the diff is documentation-only (README.md:127-129 + the report), every factual claim
in it checks out against the tree, and the report is thorough and honest about what it ran, did not run, and left.
One cosmetic nit (N1) and four carried observations (O1-O4, all pre-existing or disclosed in REPORT-dm1-qwen4-dmtp.md);
nothing blocks the merge. No code defect found.

## Scope and method

`git diff ec20e9978..HEAD` is two commits, two files (verified `git show --stat` on each):

- cec5c58ba - README.md only, +3/-1: the models list gains a sentence naming Qwen4-35B-A3B's optional DMTP drafter
  (Piggy12/Qwen4-35B-A3B-dmtp, Apache-2.0, "downloaded only when you choose it (`--setup --draft dmtp`)").
- d447e73f9 - REPORT-dm1-qwen4-dmtp.md only, +194: the coder's report (state audit, tap-handling audit, Done-when
  table, manager's GPU list, open questions, disclosures).

No C++, no serve, no tests, no generated file changed. The DMTP feature code itself is in the base ec20e9978 (the dm1
branch fully merged - `git log HEAD..saguaro/dm1-dmtp` empty, tip 31afae02f an ancestor) and was reviewed in its own
cycles (bl36 review c9f2b62d2: MERGE); it is outside this diff. What I did, then: re-verified the report's
file:line anchors (~25 sites, all accurate - list below), its ancestry claims (all cited commits are ancestors of
HEAD; e58b18a35 exists but is NOT merged, as reported), its "no branch ever carried a README row" claim
(`git log --all -G dmtp -- README.md` shows only cec5c58ba; `git show saguaro/dm1-dmtp:README.md` and
`git show saguaro/q1-bl36-dmtp-split-taps:README.md` each contain 0 matches for "dmtp"), its CHANGELOG-precedent
claim (da5e51b2a and c1a314634 touched no CHANGELOG), and its "774 commits past the dm1 base" figure
(`git rev-list --count 31afae02f..ec20e9978` = 774 exactly - accurate at the run's start; 776 at current HEAD
including this run's own two doc commits; the rebuild item's substance stands either way). Re-ran the CPU-only
syntax check of the plan's tools (py_compile of engines/qfn/tools/qwen4_dmtp/dmtp_ref.py and dmtp_check.py - this
tree's names for the plan's dflash2_ref.py/dump_taps.cpp, as the report notes): OK, bytecode held under scratch/.
The two guard modules the coder ran (tools.test_readme_models, tools.test_docs_new_engines) are not plan-named, so
per the run rules I verified them by inspection instead of re-running: test_readme_models.py reads only the
"Tested on" table (tools/test_readme_models.py:17-27, one test method - the reported "1 OK" is consistent);
test_docs_new_engines.py has exactly 7 tests, its link test skips external "://" targets
(tools/test_docs_new_engines.py:107-114), and none of the seven pins the new sentence - the reported "7 OK" is
consistent, and the report's claim that "no test pins read this sentence" holds.

## The brief's checklist, item by item

1. **Correctness bugs**: none - the diff has no code. The new README sentence's every fact cross-checked against the
   tree: catalog entry tools/qwen4/models.json:437-454 (repo Piggy12/Qwen4-35B-A3B-dmtp, revision
   dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe, license apache-2.0, folder DMTP, config.json + model.safetensors each
   with size and sha256); the opt-in pinned sha256-checked download saguaro.py:11487-11492; the config writer
   saguaro.py:11289-11294 (`--spec 8`, `--draft dmtp --draft-model DIR`, the split's peer-access note);
   docs/SETTINGS.md:2581-2591; docs/MODELS.md:380-388; the `--draft dmtp` choice itself saguaro.py:599. The GLM
   DFlash2 row's pattern ("is CC BY-NC-ND 4.0 ... and is downloaded only when you choose it", README.md:124-126) is
   matched. The sentence is accurate.
2. **Feature OFF unchanged (byte-identical paths)**: trivially - the diff touches no code (cec5c58ba README.md only,
   d447e73f9 the report only). The feature's own off-switches are base-side and were verified present where the
   report says: Qwen4 refuses `--draft dflash2` (engines/qfn/src/program/generate.cpp:3573-3577), DMTP refuses
   `--batch`/`--pipeline-windows` falling back to MTP `--spec 3` (generate.cpp:4010-4015), the split's P2P refusal
   (generate.cpp:11050-11055), the load-failure fallback (generate.cpp:11246-11251).
3. **Locks / threads / stdout interleaving**: N/A - no code in the diff. (The base-side drafter's concurrency -
   e.g. the `std::atomic_thread_fence` in DmtpDrafter::context, engines/qfn/src/core/dmtp.cpp:740 - predates this
   diff and was covered by the dm1/bl36 reviews.)
4. **Generated file serve/qfn_engine.py only via source + generator**: unchanged in the diff
   (`git diff ec20e9978..HEAD --name-only` = README.md + the report). The report's disclosure is accurate:
   engines/qfn/serve does not exist in this tree - 3b064de7d ("QFN: serve/qfn_engine.py is the source; delete
   Strata's dead server", verified via `git show --stat`) removed the generator and engines/qfn/serve, so
   serve/qfn_engine.py is hand-written source and tools/saguaro/extract_qfn_engine.py no longer exists (verified by
   listing tools/saguaro). The extract rule is not engaged; nothing to regenerate.
5. **Tests that really exercise the change**: the change is a documentation sentence; the report honestly discloses
   that no test pins it and that the two modules it ran are not plan-named. Inspection confirms (see Scope above):
   neither guard module reads the sentence, so the reported results stand and the disclosure is fair. The plan names
   no pytest module; the plan's named tools (dmtp_ref.py, dmtp_check.py equivalents) were syntax-checked here, and
   their acceptance/check modes need the 0.7 GB weights, the npy dump and a GPU trace or patched llama.cpp - all
   card-side or off-worktree, as the report states (not run, correctly).
6. **No paths outside the repo, no secrets**: the diff adds one huggingface.co URL (README.md:128) and nothing
   else path-shaped; no secrets, keys or tokens anywhere in the two files. The report references outside paths only
   in prose (the plan's card-data folders, dmtp_ref.py's default) and explicitly records that it did not open them;
   this review likewise stayed inside the worktree (the shared info/exclude queried only through `git check-ignore`,
   never read - REVIEW-RESULT.md is named at its line 42, hence the force-add below, the house way; the PLAN is
   named at line 892 and left uncommitted per the house rule).

## Findings by severity

**HIGH / MEDIUM / LOW: none.**

**N1 (nit, cosmetic - non-blocking).** README.md:127-129: the DMTP sentence is chained by a semicolon inside the
Qwen3.8-Flash-Next bullet, between that model's Community-License clause and the MiniMax M3.1 sentence. The models
bullet list has no Qwen4-35B-A3B entry of its own (pre-existing: Qwen4 appears only at README.md:17 and the
Tested-on table README.md:49, with no license sentence in the bullet list), so this is the only place to carry the
note without inventing a new entry, and the sentence names Qwen4-35B-A3B explicitly, so there is no ambiguity -
but a fast reader could momentarily attribute it to Qwen3.8-Flash-Next. The report discloses the placement ("the
models list's Qwen3.8-Flash-Next sentence now carries the drafter's own"). Optionally, a later pass could give
Qwen4-35B-A3B its own sentence (with its license - the pre-existing gap) and move the DMTP note there. No action
owed for this merge.

**O1 (observation, pre-existing, disclosed - carried to the manager).** engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:33's
DMTP_NPY_DIR default is one dev box's path outside the repo (/data/llm/saguaro-dm1-dmtp-data/npy). Fixed on the
unmerged win2-drafter-audit sibling (e58b18a35 - verified a commit object, NOT an ancestor of HEAD; its
tools/test_qwen4_dmtp.py likewise absent here). The manager takes one or reconciles, as the report's open question 5
says. Not this diff's doing; no action owed now.

**O2 (observation, pre-existing, consistent - no bug).** The layer-index convention differs between files but is
consistent within each: engines/qfn/include/strata/core/dmtp.hpp:9 and dmtp_ref.py:18-19 say the attention mix
inputs of "layers 1, 11, 21, 31" (1-based physical layers), while target_layer_ids [0,10,20,30,39] and
dump_dmtp_taps.cpp:6-7 use 0-based target indices (tap L in {0,10,20,30} = layer L+1's attn_mix.cur after PLE;
L=39 the final mixer). The report uses the target_layer_ids convention. Noted so a future reader does not mistake
the two for an off-by-one; nothing to change.

**O3 (observation, the report's figure - accurate as of the run's start).** "This tree is 774 commits past the dm1
base" (REPORT, manager's list item 6) = `git rev-list --count 31afae02f..ec20e9978` exactly; at current HEAD it is
776 (this run's two doc commits). The rebuild-needed substance is unaffected.

**O4 (observation, invocation forms - consistent, no action).** README.md:129's `--setup --draft dmtp` matches the
saguaro.sh form used at docs/SETTINGS.md:2581; docs/MODELS.md:381 uses `./setup.sh --model qwen4-35b-a3b --draft
dmtp`. Both entry points exist (saguaro.sh, setup.sh) and `dmtp` is a setup drafting choice (saguaro.py:599). The
README's form is valid and matches SETTINGS.

## Report accuracy audit (anchors re-verified this review)

All of the following were opened and match the report's citations: engines/qfn/src/program/generate.cpp:3573-3577,
:4010-4015, :6582 (the single `dm` instance), :11050-11055, :11074-11099 (the split's per-stage slices + gather),
:11228 (verifier `set_taps_mix`), :11246-11251 (bind + prepare, MTP fallback on failure), :24262-24285 (session
re-read resume, split-aware, PLAN-bl36 comment), :25879-25891 (spec loop: `mtp.draft` for T1 then `dm.draft` with
`mtp.head_input()`), :26910-26916 (prompt prefill wiring: `dm.reset()`, `set_taps_mix`, `on_taps`), :27684-27690
(window loop, same pattern on `ver.tap_dev()`); engines/qfn/src/prefill/prefill.cpp:3637-3639 (the tap gate reads
`tap_cap_base_` - bl36's HIGH fix ca7880010 present, comment naming PLAN-bl36), :4290-4293 (tapped layers' attention
mix capture), :6050-6052 (`df2_tap_rows` - Flash-Next's DFlash2 on the same `tap_rows` gate), :6053-6075 (final
mixer through output_hc_norm/down/up), :6323-6327 (per-chunk `on_taps`); engines/qfn/src/core/verify.cpp:1551-1557
and :2585-2589 (the per-window and final-mixer taps, `batch_rec_`-suppressed); engines/qfn/src/core/dmtp.cpp:605-623
(`record_context`: fc -> hidden_norm -> per-layer k_norm+rope K, V), :646-651 (the rank-256 residual, no SiLU),
:732-751 (`context`); engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:17-19, :33, :160-170 (`set_context`), :217-220
(`residual`), :321-347 (accept mode); dump_dmtp_taps.cpp:5-9 (taps definition, target_layer_ids [0,10,20,30,39]);
docs/SETTINGS.md:2579-2591 (the DMTP section, "DFlash2 is refused for Qwen4", the SAGUARO_DMTP_* rows, the
4.26/4.28/4.29 full-window measurement); docs/MODELS.md:380-388 ("Drafting with DMTP (opt-in)"); docs/USING.md:48
(the near-identical-not-bit-identical ruling); tools/qwen4/models.json:437-454; saguaro.py:599, :11237-11294,
:11487-11493. Ancestry: 31afae02f, ca7880010, c1a314634, 3b064de7d, da5e51b2a, 1996361d8, d14e6b495, 7f28c35a2,
716f4e582, 00a45be7f, 6fedcfa6b, d99661412 all ancestors of HEAD. engines/qfn/src/qwen35 does not exist (the
parked RadixArk port is not in the tree - the report's trap claims hold). Working tree clean before this review;
this review added only REVIEW-RESULT.md (and scratch/, git-ignored).

## GPU tests for the manager

This review ran no GPU command of any kind - no CUDA/HIP test binary, no engine run, no nvidia-smi/rocm-smi; the
only execution was the CPU-only py_compile above (bytecode under scratch/). The report's seven-item manager list
(REPORT-dm1-qwen4-dmtp.md:131-151) stands as the hand-off and this review neither adds to nor removes from it:
(1) dmtp_check.py on a card - GPU proposals == reference per step on code/prose/agent-turn prompts at 8K/64K/128K,
plus bl36's split-taps-equal-per-row check, clock-locked; (2) acceptance + solo decode vs native MTP on T4 one card
+ the 4-card split, P40, 9070 XT; (3) the interleaved A/B (ab.sh, quiet card turn) and one end A/B vs native MTP
under real agent load (Ken's rule: no middle A/Bs); (4) the DMTP round cost profile (SAGUARO_DMTP_TIMING=1,
SAGUARO_DMTP_NOGRAPH); (5) the rig's P2P check for the split (peer-off would need the unimplemented host-staged
fallback); (6) a full sm_75 + HIP rebuild of saguaro-qfn; (7) batch (2-chat) DMTP - feature work, gated on the
per-slot design the report's open question 3 outlines.

## Run-rules compliance (this review)

Worktree-internal only - no path outside it was read, listed or written (the shared info/exclude queried solely via
`git check-ignore`; the plan's card-data folders and the old worktree not opened); relative paths only; no cd, no
git stash, no pkill/pgrep -f; no sub-agents; no GPU, no engine, no nvidia-smi; nothing built (no C++ changed);
serve/qfn_engine.py untouched (and engines/qfn/serve does not exist - the generator was removed in 3b064de7d, so
the extract rule was not engaged); the two guard test modules verified by inspection rather than run, since the plan
names no test module (the coder's run of them is disclosed and its results are consistent with inspection);
scratch/ used only for the py_compile bytecode (git-ignored); this report is the only file written, force-added
past the shared info/exclude that names REVIEW-RESULT.md (line 42) - the house way; named-path commit only, no
Co-Authored-By / Claude-Session / Assisted-by lines; the PLAN left uncommitted per the house rule (excluded at
line 892).