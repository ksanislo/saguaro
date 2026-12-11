# FIX-REPORT.md - int-136c: the REVIEW-RESULT.md findings, each fixed in its own commit (2026-12-10)

The review (REVIEW-RESULT.md, verdict FIX-FIRST, re-run at HEAD e08dea56b8) found one blocking
finding, one merge-time action and three nits. This report maps every finding to what changed or
why it did not; each fix is its own commit on top of e08dea56b8. No GPU work of any kind: no
CUDA/HIP test binary, no engine run, no nvidia-smi - everything below ran CPU-only on
/opt/llm/saguaro/.venv/bin/python (the plan's named interpreter), one module at a time.

## 1. FIX-FIRST - ENGINE_RUNTIMES named the pre-rename K-quant libraries (fixed: 2b87099767)

Changed, as the review's fix prescribes, covering both generations:

- `saguaro.py` - `ENGINE_RUNTIMES` (the `--update` rollback's library set, saguaro.py:4143) now
  lists both naming generations: the pre-rename four (`libstrata_kq.so`, `libstrata_kq_tab.so`,
  `strata_kq.dll`, `strata_kq_tab.dll` - kept: a 1.3.5 install's engine dlopens them) and the
  post-rename four (`libsaguaro_kq.so`, `libsaguaro_kq_tab.so`, `saguaro_kq.dll`,
  `saguaro_kq_tab.dll` - the build outputs and the dlopen names since the kq-lib-rename,
  mmq_kq_abi.hpp:9-18). The two oneMKL entries are unchanged (CMakeLists.txt still builds
  `maya-onemkl` / `libmaya-onemkl.so`). A comment records why both sets are there, so the tuple
  is not "cleaned" back to one generation - the exact cross-lineage mistake the merge made.
- `tools/test_update_cli.py` - the rollback fixture now stages the post-rename library set (the
  `KQ_NAMES` class attribute; the assertions are unchanged and now guard the post-rename names:
  the libraries come back byte-identical) - the regression guard the suite lacked. Verified it
  guards: with the old tuple monkey-patched back in, the post-rename fixture FAILS while the
  pre-rename one passes - the review's exact description of why the suite was green on the bug
  (scratch/oldtuple-check.log). The new `UpdateKeepsTheEngineFromBeforePreRename` subclass keeps
  the pre-rename generation covered too, so neither half of the tuple can be dropped silently
  (the review's warning: renaming the four entries alone "would fix 1.3.6-onward updates and
  break the 1.3.5-to-1.3.6 one").
- `CHANGELOG.md:134` - the 1.3.6 rollback bullet now says the kept set covers both naming
  generations.

Not changed, with reason:

- `CHANGELOG.md:1093` - left as it stands. It is the 1.2.5 register line ("Target and output
  names (`saguaro-qfn`, the `libstrata_kq*` ABI) ... unchanged"): the historical record of what
  1.2.5 did, when the ABI names were indeed `libstrata_kq*` (the rename came later). The
  kq-lib-rename branch kept it on purpose ("the ABI's old name stays only in the 1.2.5 register
  line"); rewording it would falsify the register. The review groups it with :134 as describ[ing]
  the rollback set - it does not: it is the option-rename register; the rollback set is :134,
  which is fixed.
- `REPORT-int-136c.md:138/:192` ("No strata_kq refs remain") - the report is the historical
  record of the integration and is now off the index (finding 2); its content is not edited. This
  report is the correction record: after these fixes every `strata_kq` reference left in the
  tracked tree is intentional or historical - `saguaro.py`'s rollback-tuple old-name entries and
  the split `KQ_LIB_STALE` constant (the pre-rename generation, now commented), `CHANGELOG.md:134`
  (names both generations), `CHANGELOG.md:1093` (the 1.2.5 register), `docs/design/arch14/*`
  (the legacy-names design docs, about the old names by subject) and `INT-136-LIST.md:102` (a
  historical inventory line).
- The rename gates needed no new exception entry: the review was right that the complete old
  names in `saguaro.py` do not trip `--check` (rc 0 before and after). One process note: the
  first gate run after the fix caught my own test-file comment quoting `STRATA_KQ_LIB_NAME` - the
  rule table rewrites STRATA_* names in files without an exception entry - so the comment was
  reworded to name the header without the macro. `saguaro.py` keeps its quote under its blanket
  EXC_TEXT entry.

Gates: `tools/test_update_cli.py` 53/53 OK (4/4 in the two rollback classes, both generations);
`rename_upstream.py --check` rc 0 "CHECK OK"; `rename_internal_maya.py --check` rc 0 (scratch/
rename-upstream-check*.txt, scratch/rename-internal-check*.txt).

## 2. REPORT-int-136c.md tracked - tools suite and CI red on test_repo_tidy (fixed: 911076b595)

The review classified this as a merge-time action with no code change; the house-rule resolution
(it, and 7fb5506935 for the three scratch/ card scripts) is "drop it from the index, keep the
working copy", so the drop is done here on the branch and the merge cannot carry the file by
accident:

- `git rm --cached REPORT-int-136c.md` - the deletion is committed; the working copy stays under
  the worktree root and the report's content stays in this history at 41ad7f6cda. The shared
  exclude lists the file, so it is now simply untracked (git status clean).
- `tools/test_repo_tidy.py` OK after the drop (before this report's own commit - house state
  below).

## 3. Nit - audit_sm61_half.py's docstring named the pre-rename targets (fixed: 195714d001)

The docstring (tools/audit_sm61_half.py:8-9) now names the set the tool actually scans -
`strata / saguaro_kq / saguaro_kq_tab`, matching `tools/check_pre75.py`'s `QFN_TARGETS`.
Text-only; `py_compile` OK; both rename gates rc 0 after.

## 4. Nit - ik2_wgmma_test registered inside the ik2 section's CUDA gate (not changed)

Not changed, and the review's own framing is the reason: the whole ik2 section sits behind
CMakeLists.txt:1545's CUDA/HIP gate (its kernels need a GPU toolchain), the section's peers
(`ik2_plan_test`, `ik2_block_test`, `ik2_conf_window_test` - also no-GPU decision tests) are in
the same position and two of them are not even `add_test`ed, and the review calls the placement
"the branch's own placement choice, not a merge artifact". Moving the test (or the section) out
of the gate would change what the CI cpu-ctest recipe builds and runs, needs include/link
decisions for a CPU build and a peer-policy choice - a design change, not a cheap edit, on a test
that does run in any CUDA-build ctest. Left as the branch placed it.

## 5. Nit - check_hip_compat.py's SyntaxWarning noise (not changed)

Not changed. The review established it is pre-existing (`git log -S` over 28c1305200..HEAD empty
for it), does not affect the gate's rc 0, and is cosmetic; `check_hip_compat.py` is the plan's
"must stay rc 0" gate, and modifying a working gate's eval path to silence stderr noise is risk
without functional benefit. A 4-line `warnings.catch_warnings()` suppression around the eval was
considered and rejected; the file is untouched (verified: no diff). For whoever picks it up, the
mechanism: `_eval_if` maps an unknown name to `0`, so `__has_builtin(...)` (e.g.
src/kernels/cuda/glm_fast.cu:2195) reads as `0(...)`; Python 3.13's compiler emits the
SyntaxWarning before the TypeError the reading already catches (the expression counts as compiled,
as designed). The gate re-run here is rc 0 with the identical verdict line and the noise still
present (scratch/fix-hip-compat.txt).

## Verification (all CPU-only, /opt/llm/saguaro/.venv/bin/python, one module at a time)

- `tools/test_update_cli.py`: 53/53 OK, and 4/4 in the two rollback classes (both generations).
- Regression-guard demonstration with the old tuple: post-rename fixture fails, pre-rename passes
  (scratch/oldtuple-check.log).
- `tools/saguaro/rename_upstream.py --check`: rc 0, "CHECK OK" (twice - before and after the
  comment reword). `tools/saguaro/rename_internal_maya.py --check`: rc 0, silent (its clean
  state: it prints only files that would change).
- `tools/audit_sm61_half.py`: `py_compile` OK.
- `tools/test_repo_tidy.py`: OK after finding 2's drop (at 911076b595, before this report).
- `tools/check_hip_compat.py`: rc 0, verdict line identical to the review's run.
- The full tools suite (`tools/run_tests.py`, at 195714d001, before this report's commit):
  **2748 tests, 2726 ok, 22 skipped, 0 failed** (scratch/fix-tools-suite.log / .err) - against
  the review's 2746 / 2723 / 22 / 1 at HEAD: the two new subclass tests account for +2 tests, and
  the review's single failure (finding 2) is gone. None of this box's flaky signal/pty tests
  (test_p40_sweep_disk, test_setup_tui x2) failed in this run.
- CPU ctest and the sm_75 build were not re-run: the diff touches no compiled code - `saguaro.py`,
  `tools/test_update_cli.py`, `CHANGELOG.md`, `tools/audit_sm61_half.py` only - so the review's
  83/83 CPU ctest and the green sm_75 build at HEAD stand, and CI re-runs both.

## GPU work left for the manager (unchanged from the review's section 6)

These fixes add no GPU work - the rollback path is verified by the CPU-only suite (the build is
faked). Still needing a card, as the review and REPORT-int-136c.md section 6 list them:

- the pcie_fast_link_ab card test
- kv_q8_parity
- glm_lat8_test
- an engine run of the candidate build (the fixes are Python-only; the engine binary the review
  built at e08dea56b8 is unaffected by them)
- the three scratch/ card scripts: evict-skip-other, kvp-hy4, kvp-mm3

## House state of this report and the task files

- This report is committed because the brief says so, and `FIX-REPORT.md` is named in the shared
  `.git/info/exclude`, so it went in with `git add -f` - the way kq-lib-rename's report went in
  (6837d0d984's disclosure). Consequence, disclosed the same way: `tools/test_repo_tidy` is red
  on this file alone until the merge drops it (the plan's rule: "Drop REPORT-*/REVIEW-RESULT/
  FIX-REPORT/PLAN files from each merge"). `REVIEW-RESULT.md` and `PLAN-int-136c.md` stay
  untracked per the exclude; `REPORT-int-136c.md` is off the index (911076b595), working copy
  kept.
- `serve/qfn_engine.py`: untouched - no engine or server change was needed, so the
  engines/qfn/serve/server.py + tools/saguaro/extract_qfn_engine.py rule never engaged.

## Commits (on top of e08dea56b8, the review's HEAD)

- 2b87099767 - finding 1 (FIX-FIRST): ENGINE_RUNTIMES both generations + the test fixture/guard +
  CHANGELOG :134
- 911076b595 - finding 2: REPORT-int-136c.md off the index
- 195714d001 - nit 1: audit_sm61_half.py's docstring
- (this commit) - the report