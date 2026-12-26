# REPORT-gate-only-142

Step 1 (--only / --skip-steps): steps_for / steps_for_win validate names, keep gate order;
--only soak/load brings a conditional step in even on a non-rc ref. run_host records "partial";
latest_by_host merges step passes of the same (ref, host), newest winning per step. A merged row
is partial unless a full PASS exists or the union covers a full gate, so a partial run alone
never makes a version release-ready (release_plan, release_ready_line, table refuse it);
accumulated passes become complete.
Step 2 (holds): _hold_block sets GATE_HOLD_OWNED only when it creates /tmp/<host>.hold and the
trap removes it only then; Paul's hold (created / preexisting via _hold_take_script) is removed
only when created - in tools/release_gate.py, tools/p3_exit.py, tools/nemochonk/nc_cards.py.
No step's tested behaviour changed. Python-only files, no HIP/CUDA part: no HIP/CUDA check.

Tests (CPU only, one module at a time, /opt/llm/saguaro/.venv/bin/python -m unittest):
tools.test_release_gate: 235 tests OK (baseline 221; +12 OnlySkipSteps, +2 hold tests).
tools.test_p3_exit: 96 tests OK (baseline 95; +1 pre-existing-hold test).
New tests failed before the change (OnlySkipSteps: 11 failures, 1 error; holds: 2 failures, 1 error).
tools/nemochonk/nc_cards.py: py_compile only - its test module is not named by the plan.
GPU tests left to the manager: --only soak on a commit on a card host; a pre-existing
/tmp/<host>.hold surviving a live step; the full gate after the change.

Open questions:
- --only and --skip-steps together: skip applied after only; an empty selection is refused.
- A --skip-steps run is also recorded partial (the plan named --only explicitly).
