# REVIEW-RESULT - R1 release-readiness (role: review; diff 3d430a95b..HEAD = 06de9580a + 91e8bd1bb)

**Verdict: MERGE**

Reviewed against PLAN-r1-release-125-ready.md / REPORT-r1-release-125-ready.md on this tree at
HEAD 91e8bd1bb (Python /opt/llm/saguaro/.venv 3.13.5, no GPU used or loaded; the GPU half stays the
manager's, listed under "Not run" below). The report's central claims reproduce exactly; the two
code-visible changes are doc lines and both are correct.

## Scope vs the plan (PASS)

- `git diff --numstat 3d430a95b..HEAD`: CHANGELOG.md 1/1, docs/LING.md 1/1, REPORT-r1-release-125-ready.md
  141/0 - nothing else. Matches the plan's "fix only plain doc slips ... anything else is a TODO line"
  and the report's "Files this run touched" (REPORT:123-129). No code, build, engine or config edit.
- Generated file: serve/qfn_engine.py is not in the diff, and no engines/qfn source changed, so the
  "only via source + generator" rule holds trivially (nothing to re-extract).
- Feature OFF byte-identical, locks / nested acquire, threads and stdout interleaving: N/A - the diff
  contains no executable change. No secrets in the diff; no new path outside the repo (the report's
  mentions of /opt/llm/saguaro/.venv are prose about the interpreter, as elsewhere in the house reports).
- Commits carry no Co-Authored-By / Claude-Session / Assisted-by lines; the report was force-added past
  .git/info/exclude (line 42 area), the house way, same as CI1's REPORT/REVIEW.

## The two doc fixes (correct)

- CHANGELOG.md:4 `START-MAYA.bat` -> `START-SAGUARO.bat`: right for a live instruction - START-SAGUARO.bat
  exists at the root and the maya.sh / maya.py / START-MAYA.bat wrappers were dropped by 07fe7cf4d
  ("every mention names the saguaro ones"); CHANGELOG.md:14 says "the old names are gone". The surviving
  START-MAYA.bat mentions (CHANGELOG.md:1144, 1538, 1549, 1953, ...) sit in old releases' notes and stay
  as history - correct.
- docs/LING.md:31 `AMD_MAYA.md` -> `AMD_SAGUARO.md`: the target exists; the rename itself is the 1.2.5
  entry's own claim (CHANGELOG.md:15) and the stale-links line CHANGELOG.md:293; this is the third
  instance of exactly that fix (d1 took the other two). See finding L2 for the pointer's content.

## Tests re-run here, one at a time (plan step 4 - the tests.yml python job, all PASS)

- `tools/check_hip_compat.py` rc 0 - same single SyntaxWarning the report describes.
- The four CPU C++ steps, compiled exactly as the workflow writes them (binaries in scratch/):
  glm_memory_test (with -Iinclude) PASS; ds4_cpu_prepare_rows_test PASS and the -DDS4_CPU_PREPARE_STUB_TEST
  variant PASS ("native-experts OFF stub OK" - the OFF path is covered); ling_unit_test PASS (its O_DIRECT
  probe refused on tmpfs, handled, as CI); hy4_tp_summer_test PASS.
- Server tests: **Ran 1330, OK (skipped=15)** - identical to the report and to GitHub's green count.
- Installer and tools tests: **Ran 1526, OK (skipped=83)** - identical to the report.
- The three rename gates `--check`: all rc 0, including with both doc fixes in the tree. (Real paths are
  tools/saguaro/rename_env.py, tools/saguaro/rename_internal_maya.py, tools/saguaro/rename_upstream.py -
  the report names them without that prefix; commands verified from the real ones, nit N1.)
- `tools/maya_changed.py v1.2.4`: rc 0, every model FULL; its file count is 446 here vs the report's 445
  because this run's REPORT-*.md is now a tracked diff against v1.2.4 (it was untracked when the report
  counted). Expected, no drift.

Not run here (per the brief - GPU / network, the manager's half, matching the report's TODO lines): the
`--bench --compare` + golden-capture + `maya_golden --check` + nightly rows maya_changed asks for, the
qfn-hip-compile job's ROCm build, page_check/mem_vs_ctx/loop-vision-long-context, and
tools/refresh_prices.py (calls OpenRouter; belongs to the cut).

## Report claims spot-checked against the tree (all hold)

VERSION = `1.2.5-dev` (VERSION file) and saguaro_version.py reads VERSION, hard-codes none (its only
"1.2." is a comment, saguaro_version.py:14); heading `### Saguaro 1.2.5 (unreleased - draft)` at
CHANGELOG.md:22; v1.1.84 is an ancestor of HEAD and v1.1.85/v1.1.86 tags exist untaken; 66 first-parent
merges v1.2.4..HEAD (count re-run = 66); README **147** lines here vs **448** at v1.2.4 (both re-counted -
so CHANGELOG.md:291 "448 -> 242 lines" is stale exactly as the report says); the known-issue
CHANGELOG.md:307 ("pinned whole at load, 2.8 GB at 262K") does contradict the landed CHANGELOG.md:135
("the pinned latent cache starts empty"); the flagged merges 097e5758b / 5c2c6948e / a3ac6bf39 /
d3b0d484e exist with the quoted content, and #1241 / #1382 / #1381 / #1395 / #1386 appear in no
CHANGELOG line at all (only #1371, in the "Three upstream fixes" line, CHANGELOG.md:53); the RX 9070 XT
14.6/729 + 5.0/113 rows are in docs/SPEEDS.md:11 and docs/BENCHMARKS.md:31 with 7fbad4843's own
--bench-on-33d8e74f5 caption; the AMD contradiction rows are verbatim at docs/MODELS.md:31-32 and
docs/SETUP.md:12; fresh_qfn_build is saguaro.py:2392 with its re-config printed line and callers at
2481/2763/2829/8142; the Textual install says "Preparing the setup's screen (Textual, from
third_party/wheels: nothing is downloaded)" at saguaro.py:6050 and pip runs `--no-index`, with
textual-8.2.8-py3-none-any.whl committed in third_party/wheels/; raise_memlock is saguaro.sh:13-26 with
the 8 GiB hint; new AMD configs write `SAGUARO_GLM_ELASTIC: "0"` at saguaro.py:4186; v1.2.4's saguaro.py
has zero SM60_PERF occurrences (the alias-free rename can only bite a hand-set env, as reported), and
engines/qfn/src/core/nv_defaults.cpp:53 is the lone `off("SAGUARO_SM60_PERF")` read.

## Findings

No High. No Medium.

- **L1 (LOW) - neither doc fix is exercised by any test.** Nothing pins CHANGELOG.md:4's launcher name or
  docs/LING.md's link: tools/test_docs_new_engines.py checks AMD_SAGUARO.md's content but its link loop
  (tools/test_docs_new_engines.py:116) only follows HY4/INKLING/MODELS.md/README.md targets, and the
  rename gates check setting names, not doc-file links - all stay green with the old (broken) strings.
  The fix is right but a regression could re-break it silently. A link-resolution pass over docs/*.md
  would be the real test; out of this card's scope, noted for whoever next touches the gates.
- **L2 (LOW, pre-existing, not introduced by this diff) - LING.md:31's pointer is content-dangling.**
  The sentence names `ttm.pages_limit` "see AMD_SAGUARO.md", but docs/AMD_SAGUARO.md contains no
  "ttm"/"pages_limit" anywhere at HEAD: upstream 718971792 added that paragraph to AMD_MAYA.md, and it
  was already gone from the AMD doc at the rename commit 4bfe3cd99 (`git show 4bfe3cd99:docs/AMD_SAGUARO.md`
  -> 0 matches; LING.md arrived later, with the v1.1.84 intake 82193cf5a). Pointing at the successor page
  is the correct plain fix here - the old target is deleted - but the kernel-parameter guidance the link
  promises now lives nowhere in the docs. TODO (manager): restore the ttm.pages_limit paragraph to
  AMD_SAGUARO.md or drop the parenthetical's pointer.
- **L3 (LOW, pre-existing) - stale AMD_MAYA.md references the sweep left behind:** CHANGELOG.md:1785 is a
  live markdown link to the deleted docs/AMD_MAYA.md (inside upstream history, but it renders and 404s);
  CHANGELOG.md:1709/2648/2717 are plain-text mentions there (history, fine); and src/core/glm_fast_path.cu:5523's
  comment cites docs/AMD_MAYA.md. None trips the rename gates. One-line follow-ups on the same stale-link
  pass; wording is manager's per the plan.
- **N1 (nit)** REPORT:119-120 names the gates without their tools/saguaro/ prefix, and the run's own
  maya_changed count moved 445 -> 446 because the force-added report itself is now a diff-vs-v1.2.4 file
  (verified; not drift).
- **N2 (nit)** REPORT:67 typo "MDODELS"; REPORT:133 "reflog ... reset: moving to HEAD" open question:
  current reflog is clean at the two R1 commits, nothing lost remains to look for - close it at the cut.
- **N3 (nit)** REPORT §1 says pr-take-2's "#1355/#1371 hy4 part" is covered by the existing upstream line;
  only #1371 is actually named anywhere (CHANGELOG.md:53) and #1355 nowhere - the conclusion (pr-take-2
  needs its own CHANGELOG line) stands unchanged.

## Summary for the merge call

The diff does exactly what the plan allowed (two plain doc slips + the report), both fixes are correct,
the whole no-GPU CI job reproduces green here with the report's exact counts, and every claim spot-checked
holds. The findings are pre-existing doc-content gaps and missing-test notes, none of which this diff
introduces - the report already routes the wording-sensitive ones to the manager. **MERGE.** GPU-side
readiness (benches, golden captures, refresh_prices, the ROCm compile job) remains the manager's / Ken's
release-night half, as the report's TODO lines say.
