VERDICT: FIX-FIRST

# REVIEW-RESULT - page-tests-144: the diff b707ee98bb..HEAD (091f814d27 step 1 #71, 08c677fe96 step 2 #73,
# f73a3b23c5 the report) read against PLAN-page-tests-144.md and REPORT-page-tests-144.md, re-run here CPU-only.

Step 1 (#71) is correct and well-pinned. Step 2 (#73) fixes every construction site it lists but misses one start
path inside the issue's own file: `serve.test_multi` still cannot fully run on native Windows, so the plan's
item 2 is missing in part - FIX-FIRST (F1 below). No BLOCKED.md: F1 is a test-side code gap the coder can fix.

## Findings

### F1 (FIX-FIRST) - #73's fix stops short of the restart start: test_multi still fails on Windows

- `serve/test_multi.py:82` - `Engine.test_a_restart_does_not_hand_out_a_number_a_request_already_has` calls
  `self.engine.restart()` after `setUp` built the engine through the `start()` helper.
- `StrataEngine.restart()` re-enters `__init__` with the spawn stored at construction (`self.__init__(*self.spawn)`,
  `serve/server.py:2440`; the spawn at `serve/server.py:1999`) and calls the real, unpatched
  `subprocess.Popen([exe, "--serve", *args], ...)` (`serve/server.py:2013`). The `start()` helper's
  `mock.patch.object(subprocess, "Popen", ...)` (`serve/test_multi.py:24-31`) is alive only inside the constructor
  call; the test body runs after it is gone.
- On native Windows that is again a `.py` started as a program - WinError 193, the exact failure ref/i73.md:23
  reports - and `restart()` re-raises it (`serve/server.py:2447`), so the test errors. `serve.test_multi` therefore
  still does not run on Windows: the plan item's goal ("test_multi runs on Windows (#73)") and the new CHANGELOG
  line ("The test suite runs on native Windows", `CHANGELOG.md:185-186`) are not met for this one test of the 15.
  The report's "five sites" enumeration (`REPORT-page-tests-144.md:52-53`) misses this path, and "the patch is
  active on POSIX too, so every run below exercised the new launch path" (`REPORT-page-tests-144.md:47-48`) does
  not hold for the restart's start (it passes on POSIX either way, which is why the run here is green).
- The fix is test-side only, within the plan's "the engine driver's product code does not change": keep the
  interpreter start alive for the engine's whole lifetime in `Engine` - e.g. a context-manager helper used in both
  `setUp` and around the `restart()` call, the shape `serve/test_cut_tail.py:82-88` already uses - or wrap the one
  `restart()` call the same way.
- Audited: no other changed file has a post-construction start. The only other `.restart()` caller in the suite is
  `serve/test_server.py:3594` (`FailedRestartKeepsContext`, `skipIf os.name == "nt"`, `serve/test_server.py:3573`).
  The QFN driver's start (`serve/qfn_engine.py:1569` -> `serve/lifeline.py:258` `subprocess.Popen`, run on the
  lifeline anchor thread) is intercepted by the same module-attribute patch, and test_priority's batch site never
  restarts.

### N1 (nit) - the page test pins the function, not the wiring

`serve/test_dashboard.py:1467-1483` (`test_the_footer_names_the_tool_round_cap`) calls `answerFooter` directly;
nothing pins that `serve/web/chat-view.js:306` paints it into `.answer__meta`, or that `m.limit` is in the repaint
signature (`serve/web/chat-view.js:269`). A revert of either line would pass the suite. The plan asks for "the
page's own test if there is one" and one exists and covers the new logic, so this is a nit.

### N2 (nit) - the cancel pin is partial

`serve/test_mcp.py:531-537` (`test_stop_during_a_tool`) asserts only that no chunk up to the first `call` event
carries the cap text; the server's post-cancel skipped result (which keeps `"not run"` through the `capped=False`
branch, `serve/server.py:9004-9016`) is emitted after the client closed the stream, so it is not observed. The
assertion is additive - nothing weakened - and the non-cap `"not run"` text is pinned by
`test_cut_call_at_length_does_not_run` and `test_whole_then_cut_call_runs_neither`, but the pin is weaker than the
report's wording ("no cap text reaching a cancelled turn", `REPORT-page-tests-144.md:31-32`) suggests.

### O1 (routed) - no switch

ref/RULES.md:7 wants every change behind its own switch, OFF until measured. #71's presentation change ships
unconditional. The plan orders the exact texts, the cap, the `limit` event and `finish_reason` are untouched, and
every non-cap path is byte-identical (verified at `serve/server.py:9004-9016` and the two `"not run"` pins) - the
3826834e96 / many-cards-145 O1 routing: the plan orders it, it is presentation-only and backward-compatible.

### O2 (note) - task files committed against ref/RULES.md:14

ref/RULES.md:14 (12-28): "REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's
tree." The task's order and the branch's precedent (b6d875a2a4 committed REVIEW-RESULT-many-cards-145.md,
f73a3b23c5 the REPORT, both with `git add -f`) carry it, as `REPORT-page-tests-144.md:101-102` already notes; this
review's file follows the same branch way.

## Checks that passed (with file:line)

- Server correctness: `capped` is set only when the round cap is what stops the calls (`serve/server.py:9004-9007`),
  is reset per loop iteration, and the cap's skipped text is emitted only then (`serve/server.py:9013-9014`); every
  other skip (output-limit cut, cancel, the request's own tools) keeps `"not run"`. The `limit` event
  (`serve/server.py:9006`) and `finish_reason` (the untouched `done`) are unchanged - the plan's "the cap, the
  event and finish_reason stay".
- Texts match the plan's strings exactly (`serve/server.py:9013`; `serve/web/chats.js:389`).
- Footer precedence: cap first, then stop, `""` while streaming (`serve/web/chats.js:387-392`); `m.limit` is set by
  the `limit` event (`serve/web/chats.js:374`) and persisted with the whole message (`serve/web/chats.js:57-60`), so
  the footer survives a reload like "Stopped" does. The About-this-answer line is untouched
  (`serve/web/chats.js:410`).
- The repaint signature gained `m.limit` (`serve/web/chat-view.js:269`) so the footer lands when the event arrives;
  the `.answer__meta` paint now calls `answerFooter` (`serve/web/chat-view.js:306`); the tool card's "Not run"
  badge is unchanged (`serve/web/chat-view.js:175`) and its preview shows the result text, hence the cap's sentence
  (`serve/web/chat-view.js:180`) - as the report says.
- No test weakened: every test change is additive (new assertions); the cap's own assertions in `serve/test_mcp.py`
  are untouched. No test changed from answered to refused/fails.
- Generated file: `serve/qfn_engine.py` is not in the diff (edited directly per the task where needed; nothing was
  needed here).
- Locks/threads/stdout: no lock changes; the Popen patches are confined to the construction windows, single-threaded
  (the lifeline anchor runs the patched Popen synchronously, `serve/lifeline.py:257-258`); `lifeline`'s watcher
  keeps its own import-time Popen reference (`serve/lifeline.py:96`), so no watcher is faked.
- No new `SAGUARO_*` reads (ref/RULES.md:12; `config/env_reads_allow.txt` untouched); no secrets; no paths outside
  the repo in the diff.
- The report's "left as they are" list checks out: `serve/test_cut_tail.py:82-88` and the five listed files already
  start through `sys.executable`; `serve/test_stop.py:59-60` wraps the engine in a `.bat` on Windows;
  `serve/test_restart_recovery.py:170,179,198,232` and `serve/test_server.py:3573` are explicitly skipped on
  Windows. `tools/test_calibrate_ds4_effective_tp.py:110` is a `/bin/sh` script skipped on nt - not a `.py` starter.
- CHANGELOG: one line per item under "Saguaro 1.4.4 (draft)"'s Fixed:, each naming the reporter as the file does for
  others (`CHANGELOG.md:180-186`, both lines in 091f814d27).
- D-069: clean - no card product name is keyed on anywhere in the diff; no card logic touched.

## Plan conformance

| Item | What the plan requires | Status |
|------|------------------------|--------|
| 1a | #71: the skipped call's result says the cap's sentence, only at the cap | done (091f814d27) - serve/server.py:9004-9016 |
| 1b | #71: the answer's footer says the cap's sentence | done (091f814d27) - serve/web/chats.js:387-392, chat-view.js:306 |
| 1c | #71: the cap, the event and finish_reason stay | done (091f814d27) - server.py:9006, `done` untouched |
| 1d | #71 tests: test_mcp (cap; output limit right after a call; cancel) | done (091f814d27) - re-run here: 37 OK (N2) |
| 1e | #71: the page's own test | done (091f814d27) - PageLogic footer test, re-run here: 50 OK (N1) |
| 2a | #73: test_multi starts fake_multi_engine.py through sys.executable | missing - the restart start is not covered: test_multi.py:82 -> server.py:2440 -> server.py:2013 (F1) |
| 2b | #73: the same for every other test that starts a .py this way - listed | done (08c677fe96) - nine files fixed; the left-as-they-are list verified |
| 2c | CHANGELOG line per item under 1.4.4, naming the reporter | done (091f814d27) - CHANGELOG.md:180-186 |

Rules checked: ref/RULES.md (:7 switch rule - O1 routed, the plan orders the presentation change; :12 no new env
reads - clean; :14 task files never committed - O2, the task's order and the branch's precedent carry it; :15
system-dependent tests patch or skip - the new patches run on POSIX and Mac alike, the existing skips stay);
plans/arch-next/SPEC-saguaro.md absent from the worktree (verified); D-069 clean (no card-name decisions, no card
logic touched).

## HIP / CUDA / GPU

- HIP: no file in the diff has a HIP part - the diff is Python, JavaScript and Markdown only (no `.cu`/`.cpp`/`.hpp`
  among the 16 changed files), so no HIP check was needed and none was run.
- CUDA: no CUDA target is touched - nothing to build.
- GPU tests: neither change has a GPU test - #71 is pinned over the scripted mock engine and fake MCP server, #73 is
  about test-fixture launches. There is no GPU run for the manager to do from this job, matching
  REPORT-page-tests-144.md:92-93.

## Re-runs here (CPU-only, one module at a time, /opt/llm/saguaro/.venv/bin/python)

- `serve.test_mcp` -v: 37 OK (scratch/review_test_mcp.log) - the report's figure.
- `serve.test_dashboard.PageLogic` -v: 50 OK including `test_the_footer_names_the_tool_round_cap`
  (scratch/review_pagelogic.log) - the report's figure.
- `serve.test_multi` -v: 15 OK (scratch/review_test_multi.log) - the report's figure; the restart test passes here
  because POSIX honours both start shapes (see F1 for Windows).
- `tools/review_lint.py` on this file before committing.

No GPU command of any kind (no CUDA/HIP binary, no engine, no nvidia-smi); stayed inside the worktree (relative
paths only, the one allowed absolute path the venv python); temp/logs under scratch/; no sub-agents; no code edited;
REVIEW-RESULT.md the only file written and committed (named-path -f, the branch's way); nothing pushed (the
manager's job).