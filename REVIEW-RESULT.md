# REVIEW-RESULT - D1 tester's checklist (docs/TESTING.md + issue template + links + test)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff 5b832cbf285df5f6b3c337d65fa974b659949ac7..HEAD` (5 commits, 7 files, +328/-5) against
PLAN-d1-tester-checklist.md and REPORT-d1-tester-checklist.md. Read-only review; the only file written is this one.

## What was checked, and how

- **Plan coverage**: all six steps of the plan are in docs/TESTING.md (report, bench per model, long conversation
  near the context with the Qwen4 K/V note, one picture, the usual client with tool calls + thinking, the failure
  lines), the Windows section (`--check`, build-engine.log's FIRST errors, page file/pinning), the mixed-card
  section (per-card log lines), the issue template at .github/ISSUE_TEMPLATE/test-report.md, and the README
  ("Tested on" note, README.md:51) and docs/SETUP.md:4 links. CHANGELOG.md gets its 1.2.9 bullet.
- **Facts on the page verified against the code**, not taken on trust:
  - `--report` holds speed lines + last 25 lines: saguaro.py:5809 (REPORT_LINES), saguaro.py:5987; it folds
    `saguaro-bench.txt` in: saguaro.py:5990-5992 - TESTING.md:15 and :26-27 say exactly this.
  - `--bench` "checks the machine is quiet and refuses while the GPU is busy": saguaro.py:6179-6181
    ("this machine is not quiet enough for a speed number") - TESTING.md:24.
  - `maya-setup.log`: tools/setup_tui.py:10; `saguaro-<model>.log` beside the config, else the config's `"log"`:
    docs/SETUP.md:273; `systemd-oomd` kill note: docs/SETUP.md:197-201 - all as TESTING.md section 6 says.
  - `build-engine.log`: docs/SETUP.md:303, saguaro.py:2832 - TESTING.md:66-68.
  - `START-SAGUARO.bat --check` exists and reports toolkit/compiler/RAM/page file: START-SAGUARO.bat:30-33;
    `START-SAGUARO.bat --report` works because the bat forwards `%*` to saguaro.py: START-SAGUARO.bat:35.
  - Anchors resolve: docs/SETUP.md:36 ("What the first run does"), docs/SETUP.md:343 ("If the build fails"),
    docs/AMD_SAGUARO.md:384 ("Windows"); the test's own anchor check (tools/test_docs_testing.py:60-67) passes.
  - The issue URL `github.com/ksanislo/saguaro/issues/new?template=test-report.md` matches the repo's `saguaro`
    remote (git remote -v) - correct repo, not a guessed one.
- **Brief checklist**:
  - Generated file: serve/qfn_engine.py untouched (diff stat: 7 files, none generated) - pass.
  - Behaviour with the feature off: docs-only change; the only edits to existing files are three sentences
    (README.md:51, docs/SETUP.md:4, CHANGELOG.md:46-51) - no code path changed - pass.
  - Locks/threads/stdout interleaving: no code in the diff - N/A.
  - Tests exercise the change: tools/test_docs_testing.py (4 tests) checks the page exists, README + SETUP link
    it, the six steps + both special sections carry their named artifacts, the template asks the same fields
    (>= 6 boxes, no `api_key`), and every link and anchor on the page resolves. Ran it:
    `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_docs_testing -v` -> **4 OK** (output under
    scratch/review-test-docs-testing.txt). The sibling tests the report re-ran (test_readme_models,
    test_docs_new_engines) were not re-run here - the plan names only this module - but their assertions were
    read (tools/test_readme_models.py:19-31, tools/test_docs_new_engines.py:72-85): the README/SETUP edits add
    sentences after the table / in the intro and touch none of the strings they check, so the report's "1 OK /
    7 OK" claim stands.
  - No paths outside the repo, no secrets: the diff references only in-repo files and the project's own GitHub
    remote; the page and template both warn never to attach an API key - pass.
  - Commit hygiene: 5 commits, one per step, each touching only that step's files (git show --stat per commit);
    no Co-Authored-By / session lines - pass.
- **GPU tests left to the manager**: none. Docs-only; no CUDA/HIP binary built or run, no engine, no nvidia-smi.
  The plan itself says "No GPUs."

## Findings by severity

### Nits (merge-blocking: no)

1. **CHANGELOG.md:43-44 - two pre-existing lines re-indented outside the plan.** The diff changes the
   "SKIP and exits 0" bullet's continuation lines from 2-space to 3-space indent (visible in the CHANGELOG hunk:
   `-  and exits 0.` / `+   and exits 0.` and the same for `recorded console`). The plan asked for "one bullet
   in the 1.2.9 draft"; this edits an existing bullet. Rendering-neutral (both indents stay under 4 spaces, so
   the lines remain part of the same list-item paragraph - it appears to align with the first bullet's 3-space
   continuation at CHANGELOG.md:27), but it is an unrequested change to existing content. Harmless; noted for
   the record.

### Observations (no action needed for this merge)

2. **docs/TESTING.md:33 - the Qwen4 K/V sentence describes a model not on dev.** "Qwen4 reserves its context's
   K/V on the card up front (1.2.9)" is what the plan mandates verbatim, and the report flags its provenance
   honestly (open question 1: qwen4exp lives on the qwen4 branches, commit 85bb7c247, and a later branch moves
   to int8 K/V with `--kv-resident`). If the 1.2.9 release ships without that Qwen4 shape, testers following
   step 3 will look for a behaviour the page promises. The report hands this to the manager at release time -
   the right place; no change requested here.
3. **Report's "force-added past the shared REPORT-*.md exclude" (REPORT-d1-tester-checklist.md:55) - confirmed
   accurate.** The shared exclude lives in the repo's common git dir (git check-ignore reports
   `<common>/info/exclude:42`), not in this worktree's .gitignore or .git/info/exclude; REVIEW-RESULT.md is
   excluded the same way, so this review's own commit needs `git add -f`. The report's prose matches the
   mechanism.
4. **Test-count drift is real and already flagged.** This module adds 4 tests to the `discover -s tools` suite
   that docs/RELEASE-CHECKS.md and CHANGELOG.md:29 still call 1849. The report's open question 2 leaves the
   re-count to the release check rather than editing RELEASE-CHECKS.md here - consistent with the plan's
   "no GPUs, one module" constraint and with house practice since C2.

## Verdict rationale

The change does exactly what the plan asks, every factual claim on the page was checked against the code that
implements it and holds, the new test genuinely exercises the deliverable (existence, links, content, anchors)
and passes, and nothing outside the worktree or into generated files was touched. The only diff blemish is the
two-line CHANGELOG re-indent (nit 1); the Qwen4 sentence is plan-mandated and its risk is documented for the
manager. **MERGE-WITH-NITS.**