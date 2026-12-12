# REPORT-int-137a - the 1.3.7 integration branch

Branch `saguaro/q1-int-137a`, base `saguaro/q1-rel-136` = v1.3.6 `5e3df4a14f`. This report covers the whole run:
the seventeen merges (the plan's 1-13 plus 12b-12e and the 12d follow-up), every conflict and how it was resolved,
the nit commits, the latent bugs the merges would otherwise have carried, the new switches, the off-card checks
and their results, and the manager's card-test list. Each merge commit's own message is the authoritative per-merge
record; this report is the map.

## 1. The merges

In order, with the branch tip merged and the merge commit it produced (shas abbreviated; every merge is
`--no-commit --no-ff`, verified two-parent, tree clean after each):

| # | branch | tip | merge | after it |
|---|--------|-----|-------|----------|
| 1 | port-upstream-bugs-1211 | `7058916859` | `99aaf92621` | - |
| 2 | save-delay-maya | `a57cc3818e` | `354b0d5ccf` | nit `dc654c57c1` |
| 3 | port-df2-qwen4 | `f4bca04c9a` | `2c1662174c` | - |
| 4 | port-df2-suffix | `0160592961` | `b25ca3d81e` | - |
| 5 | port-gfx12-defaults | `c170f264be` | `2705c6fcdd` | - |
| 6 | port-qsa-gather | `48d8aeb0de` | `45f96bdb19` | - |
| 7 | burst-edit | `19754e22c8` | `9b94c742ae` | - |
| 8 | port-conv-reuse | `0ca0856942` | `f2dd5886ae` | - |
| 9 | port-basalt-speed-1211 | `64bcfc97dd` | `212a8fa664` | nit `4019495215` |
| 10 | port-maya-1211 | `2dd6ac3ff1` | `06b1c14da1` | - |
| 11 | port-t75-fused-prompt | `b4d71f83a9` | `e22a9fc85b` | nit `051f093b84` |
| 12 | port-batch-mtp-metal | `8685f7bc05` | `6d8ccfa9df` | - |
| 12b | context-panel-held | `30806b1512` | `92c0ac3b9c` | - |
| 12c | port-basalt-bugs-1212 | `8941e39543` | `a20630fb9e` | - |
| 12e | resume-first-1212 | `ea6b12fe39` | `ab2654e154` | - |
| 13 | solo-loop-removal | `2948eaca00` | `e2586f74aa` | none by design (see 4) |
| 12d | port-expert-cache-cap | `93a13157f6` | `512274e0de` | nit `3cee80b346` |
| - | integration fixes | - | `b5ee4b42cf`, `b0c2aea743`, `0ea044da02`, `8a35e3ad9f` | (off-card check fallout, see 5) |

After `8a35e3ad9f` the tree is clean; only this report and `PLAN-int-137a.md` stay outside it (section 10).

**Why 12d is last and out of the 1-13 order.** The plan (line 6) lists 12b-12e as "each only once its review has
passed" and gives a not-ready branch "its own follow-up merge". At the snapshot this run worked from,
port-expert-cache-cap had no sha and no passed time in the plan, so it was skipped. The branch then moved: its tip
`93a13157f6` is the review verdict itself (MERGE-WITH-NITS, "None blocks merge", passed 02:14), and the plan file
(updated 02:48, after the verdict) names it with that sha and passed time. The condition "only once its review has
passed" is met, so it was merged as its own follow-up - after 13, so 13 keeps its "revertable in one commit"
property (verified: 13's generate.cpp diff touches nothing in the cap's expert-cache auto-sizing region, so
`git revert -m 1 e2586f74aa` applies with 12d on top).

## 2. Conflicts and how they were resolved

Full text in each merge commit's message; the substance:

- **1 (port-upstream-bugs-1211):** NOTICE.md both-sides credits kept both; the branch's bullet moved up into the
  new `### Saguaro 1.3.7 (unreleased)` section (the plan's one section on top).
- **2 (save-delay-maya):** docs/SETTINGS.md's delay row - the branch's extended row taken, its stale `0 (Qwen)`
  default corrected to 120 (1.3.6 set Qwen's default to 120; the merged tree defaults every engine to 120);
  src/ling/ling_main.cu's push_snap - HEAD's evict-skip-saved check kept and the branch's drop-on-go-on claim loop
  added inside the submit's queued branch. Nit commit `dc654c57c1` then fixed the review's M1/N1/L1 (M1: GLM/MM3's
  urge is FIFO - the bullet's bounded-wait wording).
- **3 (port-df2-qwen4):** the plan's known one-vs-three spot - generate.cpp's #9240 region (df2.load / the
  window-cap properties read / dmtp dm_dev) resolved to port-upstream-bugs-1211's shape per its REPORT open
  question 5. (The port's core was already in v1.3.6 via the sibling branch; the merge took the branch's
  remaining steps.)
- **4 (port-df2-suffix):** CHANGELOG - the branch's side carried the DFlash2 bullet already removed in merge 3 as
  a duplicate of the released 1.3.6 bullet (dropped) plus the new DF2_FASTDRAFT bullet, which moved up into 1.3.7.
- **5 (port-gfx12-defaults):** the top-of-file restructure (HEAD folds rc5 into the released 1.3.6 and carries the
  1.3.7 section; the branch is rc5-based with a `1.3.6 (unreleased)` section) resolved by keeping HEAD's structure
  and moving the branch's gfx12 bullet up into 1.3.7; NOTICE kept both credit blocks (HEAD's Strata 9342/9295
  credits and the branch's gfx12 9169/9165 credit); the 9169 HIP block was byte-identical to merge 3's (the
  plan's prediction) - clean. No REVIEW-RESULT on the branch, no nits owed.
- **6 (port-qsa-gather):** clean merge (ALREADY-HAVE verdict with one test completion; no engine binary change).
- **7 (burst-edit):** clean merge (docs/design + card A/B tooling, no engine code).
- **8 (port-conv-reuse):** clean merge (serve/qfn_engine.py, serve/server.py auto-merged, py_compile clean);
  CHANGELOG bullet moved up into 1.3.7. (This merge's CHANGELOG resolution cost one blank line inside the released
  1.3.6 section - restored in 12d's merge, see 6.)
- **9 (port-basalt-speed-1211):** the hard conflict - qsa_prompt_attn.cu's function-def region: HEAD's v1.3.6
  carries Strata #9295's p2 layout (`pv_frags_hl2`, the i8 kernel's Smem2T) and the branch adds basalt's transposed
  slab (`pv_frags_hl_t`, the v1 kernel's Smem.st) - different kernels' different bank-conflict fixes; resolved by
  keeping BOTH complete functions. Nit commit `4019495215` fixed the review's N-2 (the fetch lambda's q4_0 window
  guard); N-1 was reverted (a GCC false positive on `sort_desc`'s raw `uint64_t*`).
- **10 (port-maya-1211):** three conflicts: CHANGELOG (branch's Maya bullet appended to rc5's 1.3.6 section but
  unreleased - moved up into 1.3.7); NOTICE.md (both credit blocks kept, blank-line separated);
  serve/loop_guard.py (a both-added-a-function conflict - HEAD's `_answerless` and the branch's `_conv_over` landed
  at the same spot - resolved by keeping both, each used by the merged file).
- **11 (port-t75-fused-prompt):** NOTICE.md both credit blocks kept; moe_fused_iq.cu (six conflicts) took the
  port's Strata Turing implementation as the sole d.t75 dispatch - its t75_pair_ok/t75_setup are a strict superset
  of HEAD's narrower PolyStrata t75_iq (097a4628a, PR #340) shipped in 1.3.6, so HEAD's t75_iq field, setup and
  predicates were removed as superseded, and HEAD's separate gfx12 IQD path (iq_down_format, iqd_on,
  SAGUARO_PF_FUSED_IQD) preserved untouched; the branch was rc4-based, so its VERSION / slot_idle base-matching
  reversals were dropped and HEAD's kept. CHANGELOG bullet moved up. Nit commit `051f093b84` fixed the review's
  N-2 (the _sm75_w8 ctest comment's pair count); N-1 (the F-1 startup barrier not W8-gated) reviewed and left
  as-is (behaviour-identical).
- **12 (port-batch-mtp-metal):** one code conflict - verify.cpp's Metal batch_launch_rows: the branch's
  defer-aware run/commit kept plus HEAD's #9342 `b_ar_.store(ar_on())` after it (the verdict is stored at launch
  either way and commit_deferred reads no b_ar_, so they do not interact); NOTICE kept both; CHANGELOG bullet moved
  up into 1.3.7 (9 bullets then). No nit commit - every finding was fixed on the branch itself (14829f6791 the
  HIGH per-slot draft K/V binding, 4808932e95, 7407fad333 the commit_rows bounds).
- **12b (context-panel-held):** CHANGELOG - the branch added its own 1.3.7 section on top of HEAD's (both based on
  v1.3.6); kept HEAD's nine bullets and appended the branch's as the tenth; 1.3.6 untouched. VERSION auto-merged
  (the branch's one-sided bump to `1.3.7-dev` - which also fixed the latent test_update.py pin failure, see 3).
- **12c (port-basalt-bugs-1212):** CHANGELOG keep-both (14 bullets then); VERSION rerere-resolved to `1.3.7-dev`
  with the newline. No nit commit - the branch's REPORT is a port record, and its section 6 discloses the
  #2373-adjacent slot-budget give paths deliberately NOT ported (a 1.3.8 candidate, see 7).
- **12e (resume-first-1212):** VERSION rerere-resolved to `1.3.7-dev\n` (equal to HEAD); CHANGELOG keep-both (15
  bullets). No REVIEW-RESULT on the branch, so no nits owed. The new rule is a pure header
  (engines/qfn/include/strata/program/admit_first.hpp) with a CPU-only ctest target; it reads the existing
  SAGUARO_FAST_LANE_MAX - no new switch.
- **13 (solo-loop-removal):** four conflicts, the run's richest:
  - **generate.cpp's batch-mtp gate:** merge 12 enabled `--batch-mtp` on Metal (per-slot drafting) and deleted
    rc5's `on_mac` refusal there; branch 13 inherited that refusal from rc5 with the now-superseded claim that
    Metal's slots do not draft. Resolved to merge 12's enabled path plus the branch's `batch < 1` condition,
    dropping the stale Mac refusal (the batch gate's own Mac clamp stands). **This is a semantic decision the
    manager should know: a Mac with `--batch-mtp` drafts again after this merge, which is merge 12's behaviour,
    not the branch's rc5-era one.**
  - **generate.cpp's fit carve:** HEAD's `slot_buf` drop loop is a HEAD-only feature (11 sites; rc5 and the branch
    have none), so it was kept, with the branch's comment and `if (fit < 1)` / "not one slot session fits"
    wording; the cycle-3 serve re-check (`cb1c7ae395`, exit 2 with the byte-identical message) was already common.
  - **CHANGELOG:** the branch's bullet sat at the tail of the released 1.3.6 section (added to rc5's unreleased
    section, which v1.3.6 then froze); moved verbatim into 1.3.7 as the 16th bullet. **Its clause "on the Mac,
    whose slots do not draft yet" is superseded by merge 12's per-slot drafting** - kept verbatim per the plan's
    "every branch's bullets kept, user words"; a wording cleanup is a follow-up (see 7).
  - **serve/qfn_engine.py, 7 hunks,** resolved on one principle: drop the solo-leg machinery, keep the room-wait
    bound and the context panel and conv-reuse that landed on v1.3.6 since rc5. Gone: the 79-line main-context
    fallback block, the to_main/to_solo hand-back, `_claim_main`, `_left_alone`, `_end_solo_leg`, `lone_in_main`,
    `TO_MAIN_MIN_LEFT` (all verified caller-free). Kept: `ROOM_ELDER_TRIES`/`ROOM_ELDER_WAIT_S`,
    `_room_elder_set`/`_room_elder_leave` and `_leave_slot`'s room arguments (the merged body uses
    tries/since/plen for the elder bound and the ContextTooLong refusal). `_leave_slot` keeps HEAD's signature
    (the defaults keep the branch's 4-argument call sites, e.g. test_batch_admit_fallback.py:226, working) with
    its docstring reconciled to the branch's "always returns False: a slot is tried again" - the body never
    returns True. batch_gate.hpp auto-merged coherently (merge 12's per-slot-drafting header with the branch's
    `batch < 1` off_reason; the branch's own "refused on Metal" header claim is the stale rc5-era text).
- **12d (port-expert-cache-cap, follow-up):** CHANGELOG only - keep-both, the branch's bullet appended as the
  17th; VERSION needed no merge (the branch's `1.3.7-dev` equals HEAD's); NOTICE.md, CMakeLists.txt,
  expert_cache.hpp and generate.cpp auto-merged clean (call site, test registration and credit read back).

## 3. Latent bugs the merges would otherwise have carried

- **12b's VERSION pin (fixed in the merge):** `serve/test_update.py::Pieces::test_version_file_is_the_changelog_s_release`
  asserts VERSION against the CHANGELOG's topmost heading. The branch bumped VERSION 1.3.6 -> `1.3.7-dev`
  one-sided, so the merge auto-merged it in; the test - red before the merge (HEAD's `1.3.6` against the new
  `1.3.7` heading), verified - is green after. The pin now holds: VERSION `1.3.7-dev` <->
  `### Saguaro 1.3.7 (unreleased)`.
- **13's `to_main`/`to_solo` NameError (fixed in the merge):** branch 13 removed the assignments to `to_main`
  (and `to_solo`'s init) while their uses survived in code the auto-merge kept - a NameError at the first hand-back
  path. The resolution removed the uses with the block; verified no dangling reference remains (the only `carry`
  machinery left is the branch's own dead `carry_leg`/`add_carry` pair, nit 2 below, which was already dead on the
  branch).
- **The repeatable-switch classification (fixed in `b5ee4b42cf`):** the merged tree's
  tools/test_repeatable_switches.py failed 2 of 5 - see 5.
- **The control generator's stale test contract (fixed in `b0c2aea743`):** test_qfn_control_cancel's
  no-stop test hung the serve suite twice - it scripted a read that ends at DONE, a contract merge 13 removed -
  see 5.
- **The stale engine-switch table (fixed in `0ea044da02`):** serve/env_switches.py was not what the engine
  sources read after the merges added eight switches - see 5.
- **The loop guard's stale sampling assertions (fixed in `8a35e3ad9f`):** merge 9's conv-reuse commit added
  `_turn_hist` to every continuation call's sampling dict without updating the two pre-existing test_loop_guard
  assertions - see 5.
- **The one the merges could not fix - `serve/test_room_wait_bound.py`:** the room-wait-bound feature (v1.3.6)
  and solo-loop-removal (branch 13) had never coexisted in any tested tree; the module's scenarios encode the
  removed main-context leg and hang without it. Diagnosed in full in 5; the migration is the branch owner's /
  the manager's (7.1).

## 4. Nit commits (plan line 9) and what was deliberately not fixed

Fixed, one commit per branch after its merge:

- `dc654c57c1` (merge 2): the review's M1/N1/L1 - M1 (medium) scopes the FIFO-urge claim (the SETTINGS.md row,
  USING.md's closing paragraph and the 1.3.7 bullet now say GLM's and MM3's writers are FIFO, so a returning chat
  can wait an unrelated delayed write out - bounded by the delay itself; the code fix, BgWriter's due-ordered take
  for GLM/MM3, stays with the branch owner / the manager's card test); N1 drops the untrue "=0 is exactly rc5"
  claim (Hy4's rc5 BgWriter ran the Options default 2.0 s, so there `=0` writes at once); L1 caps a huge
  SAGUARO_TURN_SAVE_DELAY_S at a week (604800 s - its nanosecond cast otherwise lands the due in the past past
  ~292 years; bg_writer_test scenario 13 pins the cap). The review's N2 (Ling's supersede loop has no CPU unit
  seam) is its acknowledged residual risk - engine-internal, no off-card fix; card test 3 covers it.
- `4019495215` (merge 9): N-2, the fetch lambda's q4_0 window guard. N-1 was a GCC false positive (`sort_desc`'s
  raw `uint64_t*`) - reverted, not fixed.
- `051f093b84` (merge 11): N-2, the _sm75_w8 ctest comment's pair count (14 of the test's 21 pairs run without
  `--only`). N-1 (the F-1 startup barrier not W8-gated) reviewed and left: behaviour-identical, and gating it
  would touch the kernel's startup path for no measured gain.
- `3cee80b346` (merge 12d): expert_cache_cap_test.cpp's missing trailing newline (the review's only actionable
  nit); the test rebuilt and run green after it.
- `b5ee4b42cf` (integration): the repeatable-switch classification - see 5.

Deliberately not fixed:

- **Merge 8 (port-conv-reuse):** its cycle-2 nits were handed to the branch owner / manager at the merge (the
  merge commit's message records the hand-off; the merge itself was clean and the feature-OFF path byte-identical):
  O1 (low - the MCP loop can carry a prior round's `_gen_tail`; inert, the value is constant across rounds and the
  splice's hn<=hist / prompt[:hist] guards refuse a stale record safely; the review's "not worth blocking", and its
  proposed fix needs the None-vs-0 downstream check); O2 (cosmetic - the splice line's first figure over-counts by
  the history; the card test's key figure is the second, correct one); O3 (the lone_in_main hand-back ->
  back-to-a-slot remember path is correct by construction but untested - "a follow-up test, not a fix"); plus
  cycle 1's informational carries L4 (image/video conversations never splice), L5 (deepseek never fires) and N6
  (`figures()` not on `/metrics`; `reply_words()` dead outside tests).
- **Merge 13 has no nit commit by design.** The plan keeps 13 revertable in one commit because it "may have to
  come back out after its card test". Its REVIEW-RESULT (cycle 4, MERGE-WITH-NITS) carries:
  - **Nit 1 (cosmetic, deferred by the reviewer):** a one-shot `--repeatable` run prints a spurious
    `--batch 1 is off: it needs --serve` WARNING at start-up; the reviewer's words: "worth a one-line guard in the
    follow-up ... not worth a cycle". Follow-up item (see 7).
  - **Nit 2 (carried, verified legitimate in cycle 4):** qfn_engine.py's dead `carry_leg`/`add_carry` machinery
    (init `carry = {}`, the `add_carry` use in the finally, the two defs) and stale comments (the "hand-back to
    the solo path" comment at the init, "main-context leg" and "engine runs one at a time" wordings), plus - added
    by this merge - the HEAD-only inline comment "even in the main context alone" in `_leave_slot`'s ContextTooLong
    path, stale after the solo leg went. Not fixed here: the brief forbids hand-editing qfn_engine.py beyond
    conflict resolution, and the file's generator (tools/saguaro/extract_qfn_engine.py) was deleted by ancestor
    `3b064de7d9`, so there is no regeneration path. Follow-up item.
- **Merge 12c's deferred adjacency:** the #2373-adjacent slot-budget give paths are deliberately NOT ported (the
  branch's REPORT section 6) - a 1.3.8 candidate, not a 1.3.7 nit.
- **Merge 12d's finding (1):** the #496 reserve-adaptation path (generate.cpp's starved-start arm) recomputes its
  slot cap from the profile only, not n_layers*n_experts - pre-existing, latent (no fleet model qualifies), and
  outside the branch's explicit scope; the reviewer: "not a regression", optional follow-up if a small-expert-count
  model ever lands. REPORT-only.
- **Merge 12d's finding (3):** expert_cache_cap_test is registered inside the CUDA/HIP block (beside
  residency_report_test), the house pattern for host-only-header tests - a CPU-only configure does not register or
  run it. Conventional; noted so the manager's card-test list includes it (it does, see 8).
- **The dead `pl_diag_print` (merge 13 left it):** the fresh CUDA build's one new warning - merge 13 deleted the
  pipelined decode loop that held `pl_diag_print`'s only caller (generate.cpp's `diag_pipeline_fn().store(...)`),
  leaving the definition unused. NOT deleted here: if the manager reverts 13 after its card test, the revert
  restores the caller, and a definition deleted on top would break the build - deleting it now would compromise
  exactly the revertability the plan wants. The branch itself scopes such leftovers as follow-up cleanup. If 13
  stays, the one-line deletion is a follow-up (see 7).

## 5. Off-card checks (plan line 11) and their results

No GPU was touched: no engine run, no card test, no `nvidia-smi`. Builds and CPU-only tests only.

- **Fresh CUDA build:** `tools/qfn/build.sh scratch/build-cuda-137a --cuda /usr/local/cuda-13.1/bin/nvcc` - a
  fresh build dir, llama.cpp fetched at the pin (third_party/, gitignored), nvcc 13.1 + default g++, sm_75,
  SAGUARO_BUILD_TESTS=ON. **Green:** 8 of 8 engine files in 7:02, `saguaro-qfn` + libsaguaro_kq.so +
  libsaguaro_kq_tab.so produced; the compilers' full output is build-engine.log (repo root, gitignored).
  Warnings: 277 lines, dominated by nvcc's #128-D "loop is not reachable" (213) and #177-D "declared but never
  referenced" (22), concentrated in kernels the merges never touched (native_mmvq.cu 147, iq_kernels.cu 38). Of
  the warning-bearing files, only two were merge-touched, and both verified pre-existing: dflash2.cu's warnings
  (:321, :630) sit before the merge's first hunk (:660 on) - code identical to v1.3.6; moe_fused_iq.cu's
  `iqd_on`/`f16_gu`/`f16_d` are referenced only inside the gfx12-gated path in both trees (merge 11 preserved it
  untouched). verify.cpp's `raise_flag` unused-`f` warning is identically in v1.3.6 (unused on non-Windows). The
  one warning the merges introduced is generate.cpp's `pl_diag_print` (see 4). No errors.
- **All seven branch-added/changed engine test targets build in the CUDA configure** (admit_first_test,
  batch_gate_test, repeatable_test, dflash2_vocab_band_test, expert_cache_cap_test, expert_cache_segmented_test,
  prefill_fused_iq_test).
- **HIP + Metal syntax:** `tools/check_non_linux.py` - **31 of 31 sources, rc 0** (every Mac-build host source
  compiles in both worlds and defines the same strata:: symbols; core/mtp.cpp included this time - the llama.cpp
  fetch unblocked it, where the branch reviews had it skipped). `tools/check_hip_compat.py` - **rc 0** (every CUDA
  name/header the HIP build compiles has a mapping, no inline PTX, no void* arithmetic). The compiler-level HIP
  syntax check (tools/hip_syntax_check.py) needs a ROCm install this box does not have - not run here, as in every
  branch review; the manager's HIP card test covers the HIP build.
- **The unit tests the branches added, one at a time** (standalone, `g++ -std=c++20 -Wall -Wextra -I
  engines/qfn/include`, the reviewers' pattern; all also built in the CUDA configure above):
  - admit_first_test (12e): **ok**
  - batch_gate_test (13): **17 checks OK**
  - repeatable_test (13): **ok**
  - dflash2_vocab_band_test (4): **ok**
  - expert_cache_cap_test (12d): **ok** (re-run green after the nit's newline fix)
  - expert_cache_segmented_test (12c) and prefill_fused_iq_test (11) need a card - built only, run is the
    manager's (see 8).
- **tools/test_settings_doc.py:** 5 tests, **OK**.
- **tools/test_repeatable_switches.py:** first run **2 of 5 failed** on the merged tree - drift the merges left,
  not a code bug: two new reads unclassified (SAGUARO_PA_Q4_PREFETCH, merge 9; SAGUARO_SPLIT_POSTCACHE_MIB,
  merge 1 - note: the fix commit `b5ee4b42cf`'s message misattributes this one to merge 12c; it is merge 1's
  Basalt StagePostCache port, `398fc2e75b`, as generate.cpp's own comment and the CHANGELOG's first bullet say -
  the classification itself is unaffected) and seven NEUTRAL entries stale (merge 13 deleted their readers with
  the pipelined decode loop:
  SAGUARO_PIPELINE_AGREE/_DOOM_SKIP/_LOG/_LOOKUP_PON/_PRESTAGE/_SPEC_DEPTH/_TRACE; the other seven PIPELINE
  entries still have readers and stay). Fixed in `b5ee4b42cf` per the file's own instruction: both new switches to
  NEUTRAL (--repeatable level 1 forces or pins neither; house precedent - every other *_PREFETCH sibling is
  NEUTRAL, including SAGUARO_PA_V1_PREFETCH, as are the whole SPLIT_* block, DF2_FASTDRAFT, GFX12_DEFAULTS and
  the PF_FUSED_SM75 family), the stale seven deleted. **5 tests OK after.**
- **serve test suite** - run five times; the record matters because the suite found the run's real integration
  drift. The runner is CI's own shape (`.github/workflows/tests.yml`'s "Server tests": faulthandler's 600 s
  repeating stack dump, `-v`, unbuffered; scratch/run_server_tests_137a.py / _r4.py):
  - **Runs 1-2 hung**, no result line; run 2's stack dump pinned it to
    `serve/test_qfn_control_cancel.py::ControlCancelTest::test_no_stop_without_cancel`: the test exhausts
    `StrataEngine._control` over a mock script `["PP 256 4096 1 100.0", "DONE 0"]`, and merge 13 removed the
    v1.3.6 tail of `_control` that returned the generator at DONE in solo control mode (the mode is gone with the
    solo loop) - so a read now ends the way every engine path and every branch-era mock scripts it: DONE, then the
    BADM that returns the generator (generate.cpp's slot-read path prints `DONE 1 ...\nBADM <slot> 1`
    (:18511, :28281); test_qfn_turn_reuse's and test_batch_admit_fallback's mocks print the BADM after the DONE).
    **Fixed in `b0c2aea743`:** the script carries the terminator (`BADM 0 1`); the test's point (no STOP without a
    cancel) is unchanged, and the fix is revert-safe both ways - with 13 reverted the generator returns at DONE and
    the extra line is simply left unread. Both tests now run in 0.000 s (the hang was a heartbeat yield every 10 s,
    forever). The branch's own review ran py_compile and the syntax gates but not the suite, so its tree carried the
    same hang; its test migration (`f3175a9d53`) missed this file.
  - **Run 3** reached ~930 tests and surfaced two more drifts before dying mid-faulthandler-dump inside
    `serve/test_room_wait_bound.py` (the death's cause is not identifiable - the log ends mid-dump; memory was
    normal when checked, 114 G available):
    - `serve/test_legacy_env_warn.py::TableCurrent::test_file_is_what_the_scan_gives` FAIL - the engine-reads
      switch table was stale: the merges had added eight engine-side switches no branch's table update covered.
      **Fixed in `0ea044da02`:** `serve/env_switches.py` regenerated with the tool's own generator (the file says
      "GENERATED - do not edit by hand"); it adds exactly SAGUARO_SPLIT_POSTCACHE_MIB (merge 1),
      SAGUARO_DF2_FASTDRAFT (4), SAGUARO_PA_Q4_PREFETCH (9), SAGUARO_DS4_LANE_LPT (10) and
      SAGUARO_PF_FUSED_SM75_DN/_IQ/_KQ/_W8 (11) - 1879 switches, nothing removed; `--check` passes; the module runs
      13/13 green. (SAGUARO_LOOP_GUARD_MEMO is correctly absent: serve-side `os.environ.get`, outside the
      engine-source scan.)
    - `serve/test_load_crash.py::RealCrash::test_a_direct_start_stands_with_the_crash_page` - ERROR in every
      full-suite run (2-5): the test's last step - SIGINT, then `p.wait(15)` expecting the server subprocess to end
      inside 15 s - times out (`TimeoutExpired`); every earlier step passes (health, crash page, port stands).
      **Passes in isolation** (1.5 s), **passes as its whole module** (18/18, 4.1 s), **passes in a two-module
      process** with test_starting (42/42, 29.7 s), and is not reproduced by exporting the one environment
      variable the suite leaks (SAGUARO_MOCK_RELOAD_S - test_dashboard.py sets it in setUp without restoring;
      pre-existing, the file untouched by the merges). The merges touch no shutdown/signal code (server.py's
      diff carries no signal/SIGINT/shutdown/atexit line) and neither test file was touched by any merge.
      Attributed to the hard 15 s subprocess-exit deadline's sensitivity to full-suite load on this machine
      (by that point the suite process holds ~100 leaked diagnostic threads - queue-watch/telemetry loops from
      tests that do not tear them down; pre-existing test hygiene, visible in run 2's stack dump), **not a merge
      regression**; flagged for the manager's CI re-run, where this suite is the gate.
  - **Run 4** (the final shape: the whole suite minus `test_room_wait_bound`): **1919 tests in 751.6 s -
    2 failures + 2 errors + 24 skipped**:
    - the two SIGINT ERRORs above (`test_load_crash.RealCrash` and
      `test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config` - the same
      `p.wait(15)` TimeoutExpired, the same analysis);
    - `serve/test_loop_guard.py::Server`'s two FAILs - **fixed in `8a35e3ad9f`:** merge 9's conv-reuse commit
      (`900aa4dedc`, "a multi-segment answer remembers the boundary the next turn can use") added `_turn_hist`
      (the ORIGINAL prompt's length - server.py's `_resumed_sampling`, the boundary record for a call that goes on
      after one started; PLAN-port-conv-reuse) to the sampling dict of every continuation call, and the branch's
      own tests never covered these two pre-existing assertions (the module was last touched by merge 10's memo
      tests, on an rc5 base that never saw the field). The field is the same class as `_conv_id` - the file's W3
      comment names the pattern: the server's own underscore field the engine ignores for the loop guard's
      purpose - and its value (2) is the "go" prompt's encoded length, deterministic in both scenarios; the first
      call's dict carries no such field and its assertion (:479) passed untouched. The tests' points are
      unchanged; the module runs 79/79 green after the fix.
  - **`serve/test_room_wait_bound.py` - the one module the merged tree cannot run yet; NOT fixed here, flagged:**
    scorecard against the merged tree (each class run separately after run 3): CancelWhileWaiting **2/2 pass**;
    TooLarge's ContextTooLong test **passes**; NeverIdleServer's
    `test_the_waiting_request_gets_the_main_context_despite_endless_arrivals` **FAIL** (it asserts the removed
    main-context leg - the log lines "GEN 777777"/"DONE solo 777777", `elder.out` from the fallback's GEN leg, and
    the `eng.solo_leg` attribute merge 13 removed); SeveralWaiting's
    `test_several_refused_requests_are_answered_one_after_the_other` **HANG** (the dump: a request thread waiting in
    `_take_control` for its turn - the late arrival waits behind an elder that never leaves, because the fake engine
    refuses the elder's conversation forever and the main-context escape that answered it in v1.3.6 is gone);
    TooLarge's `test_a_prompt_within_the_context_still_waits_and_is_answered` **FAIL** - the request ends with
    `EngineOutOfVram` ("the GPU had no free memory for this request (the engine goes on); try it again"), which is
    exactly the new contract's honest failure.
    - **Lineage:** the module and the room-wait-bound feature landed between rc5 and v1.3.6 (`fe7aaebbbb`);
      branch 13 is rc5-based and never saw either (the file is absent at its tip `2948eaca00`). The merged tree is
      the first tree in which room-wait-bound and solo-loop-removal coexist, and no reviewed tree ever tested the
      combination. Branch 13 migrated its sibling modules to the new contract (`f3175a9d53`, `108ded6fda`:
      test_batch_admit_fallback now pins "the context's solo leg is gone - wait for room, try a slot again, or fail
      honestly", ram -> EngineOutOfRam, solo -> EngineOutOfVram), and the merged code's behaviour matches that
      contract - the EngineOutOfVram above is it. What is missing is this module's migration.
    - **Why not migrated here:** the scenarios need a redesign against the new contract - the fake engines must
      simulate the engine's own admission giving room on retry (branch 13's step 1, `ca966c1178`: an admission short
      of RAM rests the parked conversations and shrinks the cache before it refuses - the production premise the
      hanging scenario violates), and the assertions must target slot answers and honest failures instead of the GEN
      leg. That is a product-semantics decision for the branch owner / the manager, not a mechanical fix - and the
      plan keeps merge 13 revertable in one commit, so a test rewrite on top of it would make the revert a
      two-commit operation, while a revert of 13 alone restores this module's passing state untouched. The hang is
      consistent with the scenario's premise (a fake that refuses forever plus no main-context leg = an elder that
      never resolves), not with a demonstrated production defect - the production retry path rests on the engine's
      admission giving room, which is the manager's card-test territory (see 8).
  - **Final run (r5):** the suite minus `test_room_wait_bound` (the exclusion is documented in the runner; the
    module's scorecard above is recorded separately), after the loop_guard fix: **1919 tests in 752.1 s -
    errors=2, skipped=24, everything else green.** The two errors are the documented SIGINT-deadline tests
    (`test_load_crash.RealCrash` and `test_starting.RealStart`, the same `p.wait(15)` TimeoutExpired at
    test_load_crash.py:348 / test_starting.py:451, the analysis above - both pass in every reduced run); the
    run-4 loop_guard failures are gone. The 24 skips are the environment's own (pack tokenizers absent, the
    optional OpenAI SDK not installed, Windows-only job objects - the same gates CI has). So the serve suite's
    verdict on the merged tree: **green except for the two environmental errors and the one unmigrated module.**

## 6. The CHANGELOG at the end of the run

One `### Saguaro 1.3.7 (unreleased)` section on top (`CHANGELOG.md:22`), **17 bullets** - every branch's bullet
kept, in user words, in integration order (merge 1's first, 12d's the 17th). The released
`### Saguaro 1.3.6 (2026-12-11)` section and everything below it are **byte-identical to the v1.3.6 release**
(verified by diff against `5e3df4a14f:CHANGELOG.md`): merge 8's conflict resolution had cost one blank line inside
it (between the section's last bullet and `#### Since 1.3.5`), restored in 12d's merge. Zero conflict markers
anywhere in the tree.

## 7. Follow-ups for 1.3.8 (or whenever)

1. **Migrate `serve/test_room_wait_bound.py` to the post-solo-loop contract** (the serve suite's one blocker -
   full record and scorecard in 5): the fake engines must simulate the engine's own admission giving room on retry
   (branch 13's step 1), the assertions must target slot answers and honest failures (the pattern
   test_batch_admit_fallback's migration pinned) instead of the GEN leg, and the `eng.solo_leg` assertions must go.
   Until then the suite runs with the module excluded (the final run's shape).
2. Merge 13's nit 1: the one-line guard against the spurious `--batch 1 is off: it needs --serve` WARNING on a
   one-shot `--repeatable` run.
3. Merge 13's nit 2 + the stale "even in the main context alone" comment + `_control`'s stale docstring
   ("returns (\"done\", None) at DONE" - nothing returns that pair anymore; serve/qfn_engine.py:2021) +
   `_take_control`'s stale "an elder waits for the main context" comment (:2306): qfn_engine.py's dead carry
   machinery and stale comments - needs a regeneration path or a sanctioned hand-edit pass (the generator is gone).
4. Merge 13's CHANGELOG bullet's Mac clause ("on the Mac, whose slots do not draft yet") is superseded by merge
   12's per-slot drafting - a wording cleanup in the next CHANGELOG pass (kept verbatim here per the plan).
5. The dead `pl_diag_print` definition (merge 13), once 13 has passed its card test and stays.
6. Merge 12c's deferred #2373-adjacent slot-budget give paths (its REPORT section 6).
7. Merge 12d's finding (1): the #496 reserve-adaptation path's profile-only cap, if a small-expert-count model
   ever lands.
8. Merge 8's handed-over nits (O1/O2/O3, L4/L5/N6 - see 4): the branch owner's / the manager's, per the merge's
   own record.

## 8. The manager's card-test list

Gathered from the branches' reports and reviews, plus this run's off-card results:

- **Merge 13 (solo-loop-removal) - the gate for keeping it:** the card A/B "nowhere slower than the release
  before" (its REVIEW-RESULT's merge condition); `--repeatable` on the one slot; the Mac left-alone decode in
  place (the CHANGELOG bullet's Mac clause is stale post-merge-12 - see 7.4); **and the room-wait-bound interaction
  the off-card phase could not test** (serve/test_room_wait_bound.py is unmigrated - see 5): a request no slot has
  memory for on a busy server must wait its bound, gate the arrivals behind it, and be answered (or fail honestly)
  when a running request's memory comes back - the engine's admission giving room on the retry is the production
  premise the unmigrated fake violates, and it is unverified off-card. Its serve-side contract tests
  (test_batch_admit_fallback, test_lone_in_main, test_slot_solo, ...) run off-card and ran in the serve suite
  here. **If the A/B fails, `git revert -m 1 e2586f74aa` is the one-commit out** (12d sits on top but touches a
  disjoint region - verified).
- **Merge 12 (batch-mtp-metal):** the two-chat Mac A/B (tokens equal to drafting off); the batch acceptance test
  (>=2 slots, failing if all slots still shared slot 0's K/V - the runtime evidence the HIGH fix 14829f6791 needs).
- **Merge 12c (basalt bugs):** expert_cache_segmented_test's new shrink/grow checks on a card (built here).
- **Merge 12d (expert-cache cap):** expert_cache_cap_test via ctest in a GPU-enabled configure (the registration
  is in the CUDA/HIP block, so a CPU-only configure does not run it); the qfn CPU suite and serve suite for
  regression (no card behaviour expected to move - the cap does not bind on today's fleet, so no A/B is owed for
  correctness).
- **Merge 12e (resume-first):** the small read going ahead of the line the run cannot take, on a card; the long
  read's pieces and time unchanged; the engine's log line per such turn.
- **Merge 11 (t75 fused prompt):** the T4 card A/B - top-1 agreement vs the FP16 path on our packs, the KL gate,
  prompt tok/s; the _sm75_w8 ctest variant (and its WW 2 proving run). Replacing the PolyStrata t75_iq code with
  the Strata superset may round the opt-in path's int8 products differently - the A/B is where that shows.
- **Merge 9 (basalt speed):** qsa_prompt_attn_parity's card A/B of SAGUARO_PA_Q4_PREFETCH (the kernel-vs-spec
  question the header names); the three speed-ups' bit-identity holds on a card (CPU parity proofs passed).
- **Merge 5 (gfx12 defaults):** the RX 9070 XT's +15..65 % decode (upstream's figures) with the defaults on,
  token-for-token bit-exact; `SAGUARO_GFX12_DEFAULTS=0` back to the old defaults.
- **Merge 4 (df2 suffix):** the DF2_FASTDRAFT acceptance, A/B and VRAM figures on a card (Strata measured +11.7 %
  spec decode on an RTX 3090, 100 % bit-exact greedy; the skip is a greedy-run speedup).
- **Merge 2 (save delay):** the Maya engines' 120 s write-behind on a card's worth of traffic (the FIFO bounded
  wait the nit's wording describes).
- **Merge 10 (maya wave):** the DS4 CPU-lane flow and the loop-guard memo on their engines' cards (the CPU
  equivalence proofs - 280,000 cases, 0 mismatches - passed off-card).
- **Merge 8 (conv-reuse):** the splice / turn-reuse card A/B - the key figure is the splice line's second one
  (O2); the hand-back -> back-to-a-slot remember path has no off-card coverage (O3).
- **Merge 3 (df2 qwen4):** the DFlash2 drafter on Qwen4-35B-A3B (SAGUARO_DF2_QWEN4=1) on a card.
- **Whole-branch:** the serve suite and the qfn CPU suite in a GPU-enabled environment (run off-card here - see
  5); a full-fleet smoke after 13's card test decides.

## 9. The new switches (plan line 11)

Every SAGUARO_* environment switch the merges introduced, with its off value (tree-wide scan of the merged tree
against v1.3.6; macros and comment artifacts excluded):

| switch | from | read at | default / off |
|--------|------|---------|---------------|
| SAGUARO_DF2_FASTDRAFT | 4 | engines/qfn (DFlash2 suffix path) | **off**; `=1` on (Strata #9326's two speedups) |
| SAGUARO_PA_Q4_PREFETCH | 9 | engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu:2704 | unset: Turing on since K1; `=0`/`=1` forces off/on |
| SAGUARO_DS4_LANE_LPT | 10 | src/ds4/ds4_model.cu (saguaro_env) | **on**, bit for bit; `=0` the entry order as it was |
| SAGUARO_LOOP_GUARD_MEMO | 10 | serve/loop_guard.py:338 | **off** unless set; `=1` on |
| SAGUARO_PF_FUSED_SM75_DN | 11 | engines/qfn/src/prefill/moe_fused_iq.cu | **on** unless `=0` (rolls the PR 9285 downs back) |
| SAGUARO_PF_FUSED_SM75_IQ | 11 | engines/qfn/src/prefill/moe_fused_iq.cu | **on** unless `=0` (the i-quant pairs off - diagnostic) |
| SAGUARO_PF_FUSED_SM75_KQ | 11 | engines/qfn/src/prefill/moe_fused_iq.cu | **on** unless `=0` (the K-quants off) |
| SAGUARO_PF_FUSED_W8 | 11 | engines/qfn/src/prefill/moe_fused_iq.cu | **off**; `=1` the warp-specialized form (PR #9283) |
| SAGUARO_SPLIT_POSTCACHE_MIB | 1 | engines/qfn/src/program/generate.cpp:5858 | unset: 96 MiB priced; `0` keeps the old shape |

All nine are under the plan's "every new switch" requirement; the four PF_FUSED_SM75_* are sub-switches of the
existing SAGUARO_PF_FUSED_SM75 (itself off, shipped in 1.3.6). Merges 3, 6, 7, 8, 12, 12b, 12c, 12e and 13 added
**no** new switch (12e's rule reads the existing SAGUARO_FAST_LANE_MAX; 12's `--batch-mtp` is a CLI flag, and
SAGUARO_BATCH_MTP existed before). Pre-existing switches whose behaviour the merges changed (not new, listed so
the manager's card tests cover them): SAGUARO_TURN_SAVE_DELAY_S (merge 2 extends the 120 s write-behind to the
Maya engines; `0` writes every save at once), SAGUARO_GFX12_DEFAULTS (merge 5 adds PRs 9169/9165's rows to the
defaults table; `=0` turns the defaults off), SAGUARO_DS4_CPU_FLOW (merge 10's CPU-lane flow; `=0` goes back),
SAGUARO_PF_FUSED_SM75 (merge 11's superset dispatch under it).

## 10. This report's own commit

The plan's line 11 names REPORT-int-137a.md "(uncommitted)". The integration task's recorded decision for this
run is to **commit** the report (named-path force-add past the shared info/exclude that names REPORT-*.md - the
house way the branches' own reports used, cf. 3ed8498dad) and leave PLAN-int-137a.md uncommitted per the plan.
This commit says so; the plan file stays out of the tree. No GPU was touched at any point in this run.