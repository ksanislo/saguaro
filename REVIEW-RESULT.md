# REVIEW-RESULT-plan-check-143

MERGE-WITH-NITS

Reviewed `git diff f0959635efeb1d864c56d20c3069cdae64cb9e9d..HEAD` (one commit, 0fdef73ee7, Python only:
saguaro.py, tools/test_setup_plan.py, tools/test_update_check.py) against PLAN-plan-check-143.md and
REPORT-plan-check-143.md. Read-only review; nothing else edited.

## What I verified myself (CPU only, no GPU run)

- Step 1's proof test re-run (standalone g++, CPU): `engines/qfn/tests/core/qwen4_geometry_select_test.cpp`
  — 4/4 checks pass, including "before selection the guard refuses the Qwen4 file on block_count" and
  "after select_geometry_for_file the guard accepts the Qwen4 file". The fix is in the base as the report
  says: `engines/qfn/src/program/generate.cpp:2626` calls `strata::core::select_geometry_for_file(...)`
  in the `--plan` block before `geometry_from_gguf` reads `block_count` (the guard's refusal follows at
  :2630-2633). Commit 4b90a0b1108d is indeed not an ancestor of this branch; the test file predates the
  base (539d91149d, "Saguaro 1.4.0"), so no code or test change was needed — the plan's "prove it with a
  test" branch.
- Test modules named by the report, re-run one at a time with the venv python:
  - `python -m unittest tools.test_setup_plan` — 61 tests OK (report: 61).
  - `python -m unittest tools.test_update_check` — 14 tests OK (report: 14).
  - `python -m unittest tools.test_gate_plan_precheck` — 13 tests OK (report: 13).
- The report's engine-contract table checked against the code (its file:line cites are accurate):
  - model host (nemochonk/glimmer): `app/model_host/host_main.cpp:789-791` (`hp.why` → one stderr line,
    return 1, no JSON), `:818` (verdict JSON on stdout, return 0), `:133` (usage → return 2), `:775-778`
    (no family → return 1).
  - ik2: `src/ik2/ik2_main.cu:148-151` (`fatal_exit()` → `std::_Exit(1)`), `die()` at `:169-171` — exit 1,
    no JSON, as the report says.
  - maya: `src/program/generate.cpp:6199-6204` — unknown argument → `usage()`, return 2.
  - planner flags: `families.planner` True for qfn/qwen4/nemochonk/glimmer, False for
    glm/deepseek/minimax/hy4/ling/ik2/ernie (verified by running the module) — matches the report.
- The diff touches no C++/CUDA/HIP file and not `serve/qfn_engine.py` (the generated file), so there is no
  CUDA target to build and the changed files have no HIP part — no HIP syntax check applies (said, per the
  brief). No new locks, threads, or stdout writes off the main thread; do_update's new crash/refusal/
  missing-engine restore branch (saguaro.py:5679-5694) mirrors the existing CTX-8 cancel restore
  (saguaro.py:5715-5730) call for call and runs on the update's main thread.
- D-069: no decision by a card's product name added — the diff contains no card names at all.
- No paths outside the repo and no secrets in the diff. The two bench outputs the plan named
  (`bench/cb2-p3d/mangonel-update2.out`, `bench/gate-140b5/update-fix.out`) are genuinely absent from this
  tree, as the report's open-questions note says; nothing in the change depends on them.

## Findings

### Nits (non-blocking)

1. saguaro.py:4912 — `_plan_crashed()`'s 128+signal list covers SIGILL/ABRT/FPE/KILL/BUS/SEGV
   (132/134/136/137/138/139) but not 128+SIGTERM (143) or 128+SIGPIPE (141). A direct exec on POSIX
   returns a negative rc (covered at saguaro.py:4906-4907), so this only bites an engine run through a
   wrapper shell that is killed by SIGTERM/SIGPIPE: it would read as the ordinary no-planner and the
   update would go on. Extend the tuple or say the boundary in the comment.
2. tools/test_update_check.py — no update-level test for the `missing engine:` branch (restore + failed +
   rc 1); its coverage is plan_verdict-level only (tools/test_setup_plan.py:249-253). The branch shares
   the restore sequence with the tested crash/refusal paths, so the risk is low.
3. tools/test_update_check.py:273 — the refusal update test patches `plan_verdict` instead of driving a
   real refusing fake; justified in its docstring (the fake install's family glm is a non-planner, so a
   real exit-1 fake would classify as no-planner) and the classification itself is pinned by
   `PlanVerdictKinds` (tools/test_setup_plan.py:233-238). Acceptable as it stands.

### Checked and found correct

- A crash is never read as "fits": `_plan_crashed` is checked before stdout is parsed
  (saguaro.py:4976-4977), so a valid-looking JSON object from a killed process is never a verdict —
  tested with a fake that prints `{"valid": true}` and then SEGVs itself
  (tools/test_setup_plan.py:225-231, tools/test_update_check.py:257-271).
- A verdict is read only from exit 0/1 (saguaro.py:4978-4979), matching the QFN and host contracts in
  the report's table; an exit-2/usage answer stays the ordinary no-planner and the update goes on as
  before — the feature-OFF path is byte-identical (the pre-existing no-planner tests pass unchanged).
- The missing-engine pre-check (saguaro.py:4956-4957) and the `FileNotFoundError` between the check and
  the run (:4972-4973) both surface as `missing engine:`; do_update restores and fails the config
  (saguaro.py:5679-5694) and setup_plan_check fails (saguaro.py:5271-5276). This changes the old
  "could not be run → goes on" behaviour for a missing engine — exactly what the plan required ("a
  missing engine ... as what they are").
- The `is_planner` fallback (saguaro.py:4960-4963) degrades to False when the family cannot be read, so
  an unreadable config can never fabricate a refusal; the env path keeps the old "the config's cards
  could not be read" answer (saguaro.py:4964-4967).
- The crash/refusal restore in do_update writes no block note and does not roll the checkout back —
  consistent with the report's design (the note is for configs that do not fit; the checkout rollback
  belongs to the cancel path, which returns immediately, while this branch continues with the other
  configs on the new checkout, as a failed build does).

## Plan conformance

| # | PLAN item | Status |
|---|---|---|
| 1 | Find where `--plan` reads block_count and fix the check (or the table); a test with a 40-layer fake; first check whether the tree already does this — if so, prove it with a test and go on | done — the fix is already in the base (engines/qfn/src/program/generate.cpp:2626, before the guard reads block_count); the 40-layer fake test engines/qfn/tests/core/qwen4_geometry_select_test.cpp is in the tree (predates the base, 539d91149d) and passes 4/4 — re-run by this reviewer. No code change needed, per the plan's "prove it" branch |
| 2 | Go through every engine and family the setup offers: the update plan check must understand its answer, a refusal, a crash and an engine that is not there each as what they are; a crash is never read as "fits" | done (commit 0fdef73ee7) — plan_verdict classifies the four kinds (saguaro.py:4931-4985), do_update restores the engine/reader and fails the config (saguaro.py:5679-5694), setup_plan_check fails (saguaro.py:5271-5276); 8 new tests, all pass; the audit table verified against the engine sources above |
| 3 | Host-config-143 fixes the model host's card numbers: leave that part alone | done — the diff touches no host-config or card-number code |
| 4 | Finish with REPORT-plan-check-143.md | done — the report is present; every claim spot-checked (engine contracts, test counts, the absent bench outputs) is accurate |

No required item is missing or deferred; no test was weakened; nothing went from "answered" to
"refused/fails" except the intended new behaviour (a crash/refusal/missing engine now stops the check
instead of silently going on — the plan's own requirement).

Rules checked: CTX-8, D-033, D-041, D-069 (the rule ids the changed code's own docstrings name; plans/arch-next/SPEC-saguaro.md is not present in this tree, so there were no further SPEC rule ids to check against).

## CUDA / HIP

The change is Python only (saguaro.py and two test modules). No C++, CUDA or HIP file was touched: no
CUDA target to build, and the changed files have no HIP part, so no HIP syntax check applies. No GPU
test binary was built or run; everything above is CPU-only.

## GPU tests left to the manager

None specific to this change (Python only). The manager's GPU list is the one already in
REPORT-plan-check-143.md ("Left for the manager (GPU)"): real `saguaro-qfn --plan` on a real 40-layer
Qwen4 pack; real `saguaro-model --plan` on nemochonk and glimmer configs (valid, invalid, and the
exit-1 refusal); an end-to-end `--update` with a crashing plan engine on a real install.