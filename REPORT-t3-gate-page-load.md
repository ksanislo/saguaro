# t3 report - the release gate's smoke loads the web page headless

Plan: `PLAN-t3-gate-page-load.md` (base `saguaro/dev`, branch `saguaro/q1-t3-gate-page-load`).
Carried out in three steps, one commit each; no GPU was touched anywhere (all work and tests are CPU-only,
no ssh, no engine, no model load).

## What changed

### Step 1 - the gate's `page` step (`tools/release_gate.py`, `tools/test_release_gate.py`)

- New per-host step **`page`**, run after `monitor` and before `restart-saves` (`steps_for`): it loads the
  install's web app with `tools/page_check.py http://127.0.0.1:$PORT` - every page the server serves (the chat
  `/`, the Models `#models`, Monitor `#monitor` and Settings `#settings` views) in headless chromium.
  `page_check.py` FAILs (exit 1) on any console error or failed request (a failed subresource is logged by
  chromium as a console error) and names the first error line ("N console error(s), first: ..."); the gate's
  `run_host` prints the output's tail on a FAIL, so the first lines reach the record's reason.
- The server is the install's own, on the config's port: the step starts it with the stock start when it is not
  already answering `/health`, and stops it again only when the gate started it - exactly the monitor step's
  lifecycle. The CFG/PORT/start/stop blocks are now shared generators (`_config_pick`, `_server_up`,
  `_server_down`); the monitor script's generated text is unchanged.
- **Skip where no browser exists (the Mac):** the step first asks `page_check.find_browser()` (through the
  install's own `.venv` python, so the tool's own pick is the single source) and prints
  `SKIP page: no chromium/chromium-browser/google-chrome on this host - the pages were not loaded; open the
  install's page by hand` and exits 0 - a SKIP is a pass, not a failed release. The browser check runs
  **before** any start, so a host that cannot check never pays for a server/model start.
- No new CLI flags; production is still never named (the `ProductionIsNeverTouched` and
  `SyntaxOfTheGeneratedScripts` tests cover the new script for every host and knob combination, including
  quoting edge cases and `bash -n`).
- Tests: `tools/test_release_gate.py` - `STEP_NAMES` gains `page`; a new `PageStep` class (5 tests) pins:
  the page-check command against the install's own port, the browser gate's SKIP-before-start order and its
  `exit 0`, the shared start/stop (nohup stock start, `/health` wait, SIGTERM then -9, port from the config),
  the config resolution (explicit `--config` vs the most recent `saguaro-*.json`), and the step's verdict being
  the page check's exit code.

### Step 2 - the docs (`docs/RELEASE-CHECKS.md`)

The gate's per-host numbered list gains item 5 (the page step, with the SKIP note and the "open it by hand"
fallback for the Mac); the old items 5-6 renumber to 6-7.

### Step 3 - this report.

## Files

- `tools/release_gate.py` - module docstring's step list, `_config_pick` / `_server_up` / `_server_down`
  (extracted from `_step_monitor`, generated text unchanged), `_step_page`, `steps_for`.
- `tools/test_release_gate.py` - `STEP_NAMES`, `PageStep` (5 new tests).
- `docs/RELEASE-CHECKS.md` - the gate section's per-host list.

## Tests run and results

- `python -m unittest tools.test_release_gate` (the plan's named suite; CPU-only, no ssh): baseline before the
  change 44/44 OK; after, **49/49 OK** (the 5 new `PageStep` tests; `StepOrder`, `ProductionIsNeverTouched`
  and `SyntaxOfTheGeneratedScripts` pick the new step up automatically).
- Manual: `tools/release_gate.py mangonel v1.3.0-rc8 --dry-run --gguf ...` prints the `page` step's script
  (reviewed; it is the one `bash -n`-checked by the suite for every host).

## GPU tests left to the manager

None from this change: the step is pure command generation, tested with `bash -n` and string pins only, and
`page_check.py` never loads a model. The step's real run happens as part of a full gate run on a test host
(mangonel / mortar / paul - each with its browser, or a recorded SKIP); the manager runs those as usual with
`python tools/release_gate.py <host> <ref>`.

## Open questions / deviations from the plan

- **Browser stack.** The plan says "playwright if available in the setup's .venv, else chromium --headless
  --dump-dom + a console capture via CDP". The repo already carries two loaders: `tools/page_check.py`
  (every page, chromium CLI with `--enable-logging=stderr` console capture - no playwright; its docstring
  argues the venv ships no playwright and the box's own browser is the one dependency) and
  `tools/card_tests/page_load.py` (playwright-first, chromium-CLI fallback, SKIP without either - but only
  the chat page). The step reuses `page_check.py` because it is the only tool that covers the plan's page
  list (`/`, Models, Monitor) with tested SKIP behaviour, rather than adding a third ~300-line loader or
  rewriting either. Console capture is chromium's stderr log, not a CDP session; failed requests surface
  through it (and `page_load.py`'s HTTP asset probe is the stronger form of that check, chat page only).
  If the manager wants playwright-first for the gate, the follow-up is to teach `page_check.py` the
  `pick_browser()` pattern `page_load.py` already pins with stub tests.
- **Double start.** When the install's server is not already up, `monitor` starts and stops it and `page`
  starts it again (steps are separate ssh sessions; the page step cannot know the monitor step's `$started`).
  Hosts whose install runs as a service pay nothing. Accepted for now - splitting or merging the two steps
  would trade a clear per-step verdict for one model load.
- **API key.** The step does not pass `--key-file` (the gate does not know the install's key path); the page
  renders without the key (the app asks inside), as `page_check.py` documents.
- No `CHANGELOG.md` entry was added (the plan does not ask for one; recent history carries changelog commits
  separately).