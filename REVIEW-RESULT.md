# REVIEW-RESULT-minp-134 — review of `git diff 0c4602e87..HEAD` (d2a2919b4 + 99f173ff4)

Verdict: **MERGE-WITH-NITS**

The diff adds exactly two files — `tools/card_tests/minp_sweep.sh` (new, 547 lines, commit d2a2919b4) and
`REPORT-minp-134.md` (commit 99f173ff4), one file per commit, nothing else touched. The tool matches the plan
(arms off/0.5/0.7, interleaved twice with even rounds reversed, sq4 harness one user / effort low / 900-token
answers x10 with its own sessions dir per run, plus a 2-at-once phase, decode median/range + acceptance report,
no GPU run here). The report's code-first reading is accurate: I re-verified ~30 of its file:line citations and
found none wrong. No correctness bug found on any path the tool exercises; the nits below are edge cases in a
new test tool, all safe-fail or cosmetic. No GPU was built or run for this review; every check below is CPU-only
and inside the worktree (temp files under scratch/review/).

## Verified (independently, CPU-only, this review)

- `bash -n` clean.
- `--dry-run` against a fake saguaro-qfn config: plan prints arms, 12 runs, port 8091, ~87 min wall — matches
  REPORT §3. Both refusals fire: a config with no `--mtp` is refused ("the floor is inert there"), a
  saguaro-ds4 exe is refused (minp_sweep.sh:143-148).
- `write_cfg` block (extracted, run against a fake config): the off arm removes `--spec-min-p` AND its value;
  0.5/0.7 replace the existing value; `--session-dir` is replaced with the run's own folder; `api_key` is
  dropped (minp_sweep.sh:342); `port` and `idle_unload_s 0` set. All as claimed.
- `arm_gate` block: passes on matching `engine started:` lines for 0.7 / 0.5 / off (off = flag absent); fails
  with the named mismatch on 0.7-vs-off; fails on a log with no start line. The gate reads the server's own
  start narrator (serve/qfn_engine.py:959-962), so an arm that never took effect fails the run.
- `harness` block end to end against a fake OpenAI-compatible server on 127.0.0.1:18098: solo (1 user, turns
  accumulate) and 2-at-once (2 users, threaded) both read `timings.predicted_per_second` / `draft_n` /
  `draft_n_accepted` / `usage.completion_tokens` and append correct runs.jsonl lines; the fake server asserted
  `reasoning_effort: low`, `max_tokens: 900`, `temperature: 0` on every request. The `float(timeout)` fix the
  report describes is present (minp_sweep.sh:407). A run with no decode figure exits non-zero and writes no
  runs.jsonl line, so resume redoes it (minp_sweep.sh:478-480).
- `report` block from a fabricated runs.jsonl: per-arm median/range/acceptance/vs-off in both tables, per-round
  medians beside each arm, per-run list in arm order. `already_ran` finds a completed (arm, round, phase) and
  misses an unrun one — resume works.
- Install guard: `--out` inside a tree with saguaro.py + saguaro-*.json is refused (minp_sweep.sh:107-131);
  a plain out is accepted. Default OUT is outside the tree under ~/.cache, as documented.
- `serve.server` takes `--config`/`--port` (serve/server.py:11774, 11785); the sourced health.sh
  (minp_sweep.sh:68) is curl-only, no GPU tool.
- Citations spot-checked and correct: the three setup writers (saguaro.py:10512, :11184, :13843, all the
  `--spec 3 --spec-min-p 0.7` pair) and the two Mac paths that write no floor (saguaro.py:11615-11617,
  :11864-11871); the QFN engine's default 0.0 (engines/qfn/src/program/generate.cpp:849), parse (:3280),
  S_mtp cap (:14200, :26844), solo window rule (:24853-24861), batch t_rule (:24301-24308), per-request GEN
  override (:21346, :21382), drafter cut (:25194, :26830), SAGUARO_SPEC_COST (:26817-26821), startup INFO
  (:13834-13851), DONE/BDONE figures (:25531, :802-803), bench histogram (:27171-27174); server-side
  (serve/qfn_engine.py:1008, :1881-1893; serve/server.py:2371, :7986, :7999-8019, :8435); calibrate's stale
  0.5 (tools/calibrate.py:275 and its docstring); the other engines (src/program/generate.cpp:267-268, :330,
  :2769-2772, :5526; ds4_main.cpp:787; hy4_main.cpp:511; mm3_main.cpp:354; src/metal/serve.cpp:103, :174);
  draft_layer.py:26, tune_knobs.py:128/:139, test_models.py:98, metal/CMakeLists.txt:131,
  tools/qwen4/chat_template.jinja:99.
- The report's claim that `plans/q1/sq4-strata-qwen4-compare/RESULT.md` is unreadable holds: no `plans/`
  directory in the worktree and `git log --all` over that path is empty. Open question 2 is honest.
- Diff hygiene: no changes under saguaro.py, serve/ or engines/ — behaviour with the feature OFF is unchanged
  by construction (a new test tool touches no existing path). `serve/qfn_engine.py` untouched and no generator
  run is owed (the sweep arms a config argument and reads response timings — REPORT §4.4 is right). No
  attribution lines in either commit message or in either file. No secrets: the tool strips `api_key` from
  every test-config copy and prints none. The tool reads only the live config/log it is pointed at and writes
  only under its `--out`; no path outside the repo is required.

## Findings by severity

### Nits (no action owed before merge)

1. **`--session-dir` edge cases** — tools/card_tests/minp_sweep.sh:316-317: `args[args.index("--session-dir")
   + 1] = sess` raises IndexError if the flag were the last arg with no value, and replaces only the first
   occurrence if a config carried it twice. Real configs carry one occurrence with a value; a malformed one
   fails loudly at write_cfg (the `|| fail` on :311), never silently.
2. **Duplicated flag on a malformed config** — tools/card_tests/minp_sweep.sh:336-339 (same pattern in
   cfg_facts, :149): the `"--spec-min-p" in args[:-1]` guard misses a valueless flag at the very end of args,
   so the 0.5/0.7 arms would append a second `--spec-min-p <arm>`. The engine resolves to the armed value, but
   the arm gate then fails the run with a confusing mismatch message. Safe-fail; a malformed config is not a
   real shape.
3. **Per-run list sorts rounds as strings** — tools/card_tests/minp_sweep.sh:241: `str(r.get("round"))` orders
   r1, r10, r2... at ROUNDS>=10. Cosmetic only (the default is 2; the per-arm tables and medians are
   unaffected).
4. **`cleanup` kills whatever holds the port** — tools/card_tests/minp_sweep.sh:285-291: after this run's
   server is stopped, `port_pids` pids are killed too; if an unrelated process had taken the spare port in
   between, it would be killed. The sweep requires the port free before every run (:380-384) and runs in a card
   window, so the window is negligible — noted for completeness.

### Observations (not findings)

- The 2-at-once phase's threaded turn lines interleave by completion in the run log; each `print` is one call,
  so lines never split mid-line. The parallel<2 serialization note (minp_sweep.sh:521-522) covers the case
  where the phase measures the queue instead of concurrency — REPORT open question 4 leaves the PARALLEL=2
  decision to the manager, which is the right call.
- The harness's essay prompts ask ~700 words against a 900-token cap, so answers may end short (finish stop);
  REPORT open question 5 records this and the per-answer `predicted_per_second` keeps the figure meaningful.
- The report's three-defaults reading (engine 0.0 / calibrate 0.5 / setup 0.7 — tools/calibrate.py:275) is
  correct and its open question 1 (calibrate's stale 0.5 docstring) is a real inconsistency, correctly left
  out of this plan's scope.

## GPU tests left to the manager (none run here, per the plan and this review's constraints)

From REPORT §4, unchanged:

1. The sweep per box in a card window: mangonel / Paul / mortar (RX 9070 XT sq4 — the solo vs-off delta is the
   headline) and the Mac (its config carries no floor, so the 0.5/0.7 arms ADD it to its `--spec 2` shape).
2. A confirmation run (FRESH=1) wherever a delta beats the per-round noise floor.
3. PARALLEL=2 on a box whose config has `parallel` under 2, if the serialization note fires.
4. No engine rebuild is owed (no code under engines/ or serve/ changed).

## Conclusion

MERGE-WITH-NITS. The tool does what the plan asked, the report's citations and validation claims all check
out under independent re-verification, the diff touches nothing existing (feature-OFF behaviour unchanged by
construction, generated file untouched), and the four nits are edge cases in a new test tool that fail safe or
are cosmetic. The plan names no test module, so none was run; the CPU-only block-level checks above cover the
new tool. The card runs are the manager's, listed above.