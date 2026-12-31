VERDICT: MERGE-WITH-NITS

# switch-direct-145 re-review - cf5062ba9993..HEAD (5 commits: 52a1998d55 item 1, 5fcb7ba620 item 2, d6535abadf the previous review's F1 fix, 38f4da4a87 the previous review's F2 fix)

The whole diff (5 files +420/-3: config/env_reads_allow.txt, saguaro.py, serve/auth.py, serve/server.py, the new
serve/test_switch_direct.py) re-read against PLAN-switch-direct-145.md, REPORT-switch-direct-145.md and
FIX-REPORT.md, and every gate re-run here CPU-only with no GPU of any kind. Both previous-review findings are
fixed and verified (F1 below). No correctness bug in the code. Three findings this pass, none blocking: one nit
in the new code (N1), two observations (L1 the annotation's shape, pre-existing; L2 pre-existing and out of
scope, for the manager's awareness). No BLOCKED.md: every step doable here was done.

## The previous review's findings - both fixed, verified

### F1 (was FIX-FIRST): the env-ban gate failed on the committed tree - fixed (d6535abadf)
- serve/test_switch_direct.py:114 is now `os.environ.pop("SAGUARO_API_KEY", None)`, the setUp shape at :82; the
  allowlist pair stays `serve/auth.py	SAGUARO_API_KEY` (config/env_reads_allow.txt:965), the production read.
- Re-ran, both green: `tools/check_env_ban.py` rc 0 ("3164 reads, all in the allowlist (2323 pairs)");
  `tools.test_check_env_ban` 13 OK (TreeToday's pin passes again). REPORT-switch-direct-145.md:13-14's gate line
  now matches the tree. The one-line change touches no assertion - the test still pins resolve_api_key's order.

### F2 (was nit, low): _switch_wait_answer re-read model_restart; a cancel in between answered an empty name - fixed (38f4da4a87)
- The restart dict the caller's gate checked is now passed in: serve/server.py:10131 (signature), :10170-10172
  (_model_gate hoists the getattr into the condition and passes `restart`), :9884-9886 (_llamacpp_model's
  loaded-name /models/load path, same). A cancel since sets svc.model_restart None (serve/driver/__init__.py:186)
  but leaves the dict, so the 503 still names the switch's target; the empty-name answer cannot occur. The
  docstring (:10140-10142) says so. No other path changed; serve.test_switch_direct 17 OK after the commit.

## Findings (this pass)

### N1 - nit: _switch_wait_answer's `path` parameter is unused
- serve/server.py:10131 takes `path` and never reads it - the answer carries no path ("No line here",
  :10138-10140) and the message names only the switch's target. Both call sites pass one (:9886 "/models/load",
  :10172 the gate's path). Dead parameter, cosmetic: drop it, or log one line with it if the manager ever wants
  the refusals counted (today the gate's second-request 503 is unlogged too, as the docstring says - consistent).

### L1 - low observation: resolve_api_key's `-> str` can hand back a list
- serve/auth.py:38-48 returns the config's "api_key" as it stands, and a config may carry a list of keys
  (serve/server.py:9566's own doc). The old code was the same shape (`a.api_key or cfg.get("api_key")` in both
  callers), so no regression: saguaro.py:9429's `(key or "").split(",")[0]` would have raised the same AttributeError
  on a list before this branch, and the server's own consumer (key_entries, serve/server.py:13979) takes the list.
  The annotation over-promises; the behaviour is the base's. Not this branch's to fix; noted for a future pass.

### L2 - observation (pre-existing, out of scope): a third name during a switch is told its own name, not the switch's
- While a switch to B is under way, a request naming a third installed model C still answers "loading model C"
  (serve/server.py:10232-10247: the 503 carries `hit`'s file, not the running switch's target - the
  `if not getattr(svc, "model_restart", None)` block at :10218 only guards starting a second switch). Base
  behaviour, byte-unchanged by this diff: the new gate covers the loaded model's names, unknown names and no name
  (:10170-10172), and the plan's concurrent case (two names - the loaded one and the other) is pinned correct
  (serve/test_switch_direct.py:280-302, both told to wait for B). For the manager's awareness only.

The report's bounded remainder (REPORT:25-26 - a request past the gate before the switch started and mid-load when
it starts still finishes; cutting a load in flight is proposal 2's, unwritten by the base) is disclosed honestly
and matches the code: the gate fires only at the door (:10170-10172) and driver._restart_for_models still waits
for the FIFO before ending the process (serve/driver/__init__.py:175-176).

## Checked, no finding
- Item 1 correct: resolve_api_key (serve/auth.py:38) is the server's own order - --api-key's value, then
  $SAGUARO_API_KEY, then the config's. The server's --api-key default already reads the environment
  (serve/server.py:13556) while saguaro.py's flag has no env default (saguaro.py:19329), so the function's env
  step is what makes the two agree; both read it through the one function (saguaro.py:9408, serve/server.py:13659,
  `auth` imported at serve/server.py:88). With no flag and no env the result is byte-identical to the old
  `a.api_key or cfg.get("api_key", "")` in both. The start text uses the key only as a boolean
  (saguaro.py:9443, :9447 - the warning's own line) and never prints it or a part of it; the flag stays the only
  key on the start command line (saguaro.py:9413-9414), the env key rides the inherited environment (saguaro.py:9433).
- Item 2 correct: with a switch under way (svc.model_restart set) and the engine not running
  (svc._engine_ready false, serve/driver/__init__.py:57-59), the requests that would load the model the switch
  leaves - the loaded model's own names, unknown names, no name - get the switch's own 503 at the door
  (serve/server.py:10170-10172, _switch_wait_answer :10131-10147: ERR-7 model_loading, Retry-After: 30, `loading`
  naming the model coming), and /models/load's loaded-name path the same (:9884-9886). No load, so the restart's
  FIFO wait (serve/driver/__init__.py:176) is not held behind ~45 s. Every way to ask is covered: the five chat
  routes (serve/server.py:11056), the Ollama /api (:10255, including the empty-body preload, which is a load),
  /models/load (:9884, :9891); /tokenize, /detokenize, /api/tokens, /api/show start no engine (the previous
  review's trace, re-checked), so no other path can load. An unknown name's 404 stays (the condition excludes
  `kind == "unknown" and load`, :10171 - pinned serve/test_switch_direct.py:264-265 via the ALL walk and the
  gate's own 404 branch :10190-10193). With the engine running the loaded model keeps answering (part 3's
  window, SwitchWindow's pin, serve/test_switch.py:200-207 - green).
- Feature OFF unchanged: no switch pending, or the engine running, makes the gate condition false and the paths
  the old ones - pinned by the three "what stays" tests (serve/test_switch_direct.py:318-340: the loaded model
  answers while the engine runs, an idle unload reloads, an unknown name still costs the load that answers it,
  F11) and by serve.test_switch / serve.test_wrong_model / serve.test_route_auth, all green here. The key rule
  with no env key set is byte-identical to the base in both callers (above).
- Locks / threads / stdout: the new code takes no lock (_engine_ready and _err take none; the status_lock block
  at serve/server.py:10178-10184 is reached only when the new condition is false, so no nested acquire of the
  plain lock) and prints nothing (_switch_wait_answer logs no line - the switch was logged when it started,
  _switch_log :9761, and the gate's second-request 503 is unlogged too, consistent); no new threads.
  tools/lint/stdout_lint.py ok, tools/lint/err_lint.py clean.
- Generated files: serve/qfn_engine.py absent from the diff (the 5 files above are all); serve/env_switches.py
  untouched and `tools/gen_env_switch_table.py --check` rc 0.
- Tests exercise the change: serve/test_switch_direct's 17 pass here (fake engine - LifecycleEngine counts the
  loads, serve/test_server.py:3236; tempdirs removed on pass and fail, :67-68, :166, :185-188; CPU only). The
  report's "against the old code the env-key test fails and 12 of 17 fail" checks out by reasoning (the previous
  review did the same; re-running it would mean editing code, which this review does not do): reverting the
  production changes fails all 6 StartKeyText (no resolve_api_key to import/call) and the 6 new-behaviour
  SwitchGoesDirect tests (the old gate returns True and loads), leaving the 5 "what stays" pins. No existing test
  file is touched by the diff - nothing turned from answered to refused, no assertion weakened; the F1 commit's
  one line is a cleanup-shape rewrite inside the new file.
- No secrets, no paths outside the repo: the diff's added lines carry no key value (the tests assert no key or
  part of it appears, serve/test_switch_direct.py:124, 133, 139) and no absolute path outside the repo.
- D-069 clean: the diff makes no decision about cards - no card product name in any added line (grepped), and
  nothing reads a card.
- Commits: no Co-Authored-By / Claude-Session / Assisted-by / "Generated with" lines in any of the five messages
  (checked); one commit per piece as ref/RULES.md asks.
- CUDA / HIP: neither owed, stated not deferred - the diff is Python plus one allowlist text file: no
  .cu/.cuh/.hip/.cpp/.hpp, no CMake target touched, no compile_commands.json entry affected, so there is no
  target to build and no file with a HIP part to check. No GPU run owed either: every gate is a CPU module (the
  report says the same and I agree); the new 503 path starts no engine and touches no card.

## What I ran (CPU only, one module at a time; no GPU, no engine, no card; logs under scratch/rv2/)
Test modules (the report's gates, all re-run, all OK, counts matching the report exactly):
serve.test_switch_direct 17 (the plan's module) | serve.test_switch 17 | serve.test_wrong_model 15 |
serve.test_switch_who 15 | serve.test_load_by_name 9 | serve.test_card_hold 12 | serve.test_settings_refusal 11 |
serve.test_models 73 | serve.test_route_auth 16 | serve.test_server 255 (re-run because serve/server.py changed
in the F2 fix commit) | serve.test_starting 24 | serve.test_legacy_env_warn 18 | tools.test_settings_doc 5 |
tools.test_host_start 4 | tools.test_settings_refusal_start 9 | tools.test_api_doc 4 |
tools.test_check_env_ban 13 (the F1 gate's pin).
Tool checks: tools/check_env_ban.py rc 0 | tools/gen_env_switch_table.py --check rc 0 |
tools/lint/err_lint.py rc 0 | tools/lint/stdout_lint.py rc 0 | tools/review_lint.py OK on this file.

## Plan conformance

| Item (PLAN-switch-direct-145.md, binding together with ref/RULES.md) | Status |
|---|---|
| 1. The start text's key rule is the server's own: one function, used by both; never print a key or a part of it | done (52a1998d55) - serve/auth.py:38-48, saguaro.py:9408, serve/server.py:13659; pinned by serve/test_switch_direct.py:108-150 |
| 2. The switch goes straight to the model asked for; every way to ask (chat, messages, Ollama, Models page); two requests with different names at once; an unknown name costs no load that is not needed | done (5fcb7ba620, F2 38f4da4a87) - serve/server.py:10170-10172, 10131-10147, 9884-9886; pinned by serve/test_switch_direct.py:224-355 |
| Tests for both without a card (fake engine): the order and number of loads; the text with a key from the config, from the environment, none | done - serve/test_switch_direct.py, 17 tests, all pass here (re-run); the loads' order and number pinned via LifecycleEngine.restarts on every way to ask and the two-at-once case; the text pinned for the config, the environment, the flag and none, and no line carries a key or part of one |
| Report REPORT-switch-direct-145.md, max 40 lines | done - 39 lines, present, not committed into the tree (ref/RULES.md 12-28) |
| ref/RULES.md 12-28 procedure for the SAGUARO_* env read: allowlist pair sorted, gen_env_switch_table, docs row, check_env_ban | done - config/env_reads_allow.txt:965 sorted; the setting is not new (saguaro.py:949 and serve/server.py:999 pairs and the docs/SETTINGS.md:2532 row predate the branch); gen_env_switch_table --check rc 0; check_env_ban rc 0 |
| The previous review's F1 (the env-ban gate red on the committed tree) | done (d6535abadf) - both gates re-run green here |
| The previous review's F2 (the re-read of model_restart) | done (38f4da4a87) - verified at source, module green |
| No card runs, no push (the plan's header) | kept - every gate above is CPU-only; the branch's commits are the local record, the push is the manager's job |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree, verified; ref/SPEC-saguaro.md
absent); ref/RULES.md 1.4.1 + the 12-28 addition and the brief's D-069 checked instead - the env-read procedure
followed (above), D-069 clean (no card decision in the diff). review_lint OK on this file.

GPU tests left to the manager: none owed by this change - the new 503 path starts no engine and the fix is pure
Python request handling, so nothing here needs a card to confirm; the standing integration (the 668-file HIP
sweep, the full builds, the full ctest and serve suites) covers the tree. Optional live-server confirmations for
the manager's awareness, not gates: on the 1.4.4 service with the key in the environment, (a) the start text
after a switch no longer warns "no API key", (b) after an idle unload a request for another model starts the
switch with no load of the old model first.

REVIEW-RESULT.md the only file written and committed (named-path -f past the shared git-dir exclude, the standing
pattern, the manager's merge drops it); no code edited; scratch/rv2/ for this review's logs; relative paths only;
no cd out, no git stash, no pkill -f or pgrep -f; no sub-agents; test modules one at a time; no GPU test binary,
no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By/Claude-Session/Assisted-by lines; no git add -A;
nothing pushed (the manager's job).