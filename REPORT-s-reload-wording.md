# REPORT-s-reload-wording

Done as planned; minimal two-line change plus one assertion.

## What changed
- `serve/server.py` (`Service.ensure_engine`, the `else` branch at ~3695-3698):
  added `words = f"exit code {code}" if code is not None else "exit code not reported yet: it is still ending"`
  and the reload print now uses `({words})` instead of `(exit code {code})`. This mirrors the
  existing wording in `engines/qfn/serve/server.py:5230-5234` ("exit code not reported yet: it is
  still ending"). No other line touched (the `[saguaro] the engine had stopped;` line at ~6367 has
  no exit code at all and was left alone, per "keep it minimal").
- `serve/test_server.py` (`EngineDeath.test_error_then_restart`): the second request's restart
  already drives that line with a `DyingEngine` (a MockEngine subclass with `alive()` but no
  `exit_code()`), i.e. the None case — so the assertion was easy to add: the second `post()` is
  wrapped in `contextlib.redirect_stdout` and asserts the captured log contains
  `the engine had stopped (exit code not reported yet: it is still ending)` and never
  `exit code None`.

## Files
- serve/server.py (2 lines: one added, one changed)
- serve/test_server.py (6 added, 1 changed in test_error_then_restart)

## Tests run
- `python -m unittest serve.test_server` (the only module the plan names): **186 tests, OK** (52 s).
- Negative check of the new assertion: temporarily reverted the wording in serve/server.py and ran
  `serve.test_server.EngineDeath.test_error_then_restart` alone — it FAILED as intended — then the
  fix was re-applied (the revert briefly also rolled back the fix via `git checkout --`; re-applied
  and the full module was re-run: 186 OK).

## Commit
- 845e283bb — serve: the reload line words the no-code-yet case ... (+ the report commit).

## Notes / open questions
- `serve/qfn_engine.py` is generated from engines/qfn (which already had the wording) — untouched,
  as required; no extract run was needed since only the shared server changed.
- Open question (left alone per "small/minimal"): `tools/setup_tui.py:318` greps
  `"the engine had stopped"` — still matches, so the TUI progress view is unaffected either way.
- None of the ref/ files were needed.
