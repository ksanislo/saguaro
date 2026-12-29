# REPORT-gate-families-145: the release gate's families step

The plan's four items, done in the worktree, CPU + Python only, no card touched.  The gate's new step runs
against the toy engine here; the card runs are the manager's (listed below, unrun).

## The table (item 1)

`tools/gate/README.md` (commit 8a4144aa56) carries it: every release-gate step (update through soak) and
every card gate (`tools/gate/run.py`, g0-g4, the helpers) with the config it loads, the family that results
and what it would miss.  The conclusion the step was planned against:

- the first-long-read and the RAM-cap shapes exist (small-ram a/b) but only on the models the beta install
  carries - no step knows a family's host-default constant;
- the chat-beside-a-read shape is one chat, on installed models only;
- the restart-with-cached-tokens shape lives only inside restart-saves (one Qwen4/vision-shaped config) and
  long-ctx (qfn/ds4/glm at 200K) - never per host-default family at chat scale.

## What changed

**The step** - `tools/gate/families.py` (new): one model at a time, four scenarios (the plan's order), each
on a fresh start the step stops again:

- (shorts) the three short questions (small_ram's own `_SHORT_PROMPTS`): answered, non-empty, finished.
- (first-long) a 24K-token FIRST question on a fresh start (no request before it - the first-request
  failures' shape; the text is built with a margin over the bound, 30K tokens, and the server's own
  `prompt_tokens` is checked against the 24K when it reports one).
- (chat-beside) a chat beside that read: the read is the start's first request (its own thread), the chat's
  turn 1 goes 2 s into it and turn 2 3 s after turn 1 came back (small_ram's `C_TURN1_S` / `C_PAUSE_S`
  constants) - the first words, the pause and the speeds of each turn.  The derived config carries
  `--parallel` at least 2 (`SR.derived_cfg`'s `parallel2`).
- (restart) a chat turn, the server stopped, a fresh start from the SAME derived config (same port, same
  session folder), the chat goes on: the follow-up on turn 1's history.  The cached rule: the conversation
  was saved before the stop (the engine's own save line - QFN's `sess_event=turn_saved`, DS4's "wrote a
  conversation to", GLM's "glm slots: save ... positions"; the RAM moves stay out) and taken back after it
  (release_gate's own `longctx_restore_lines`).  Saves without a restore line = FAIL (the turn re-read the
  prompt from 0 - the 12-28/29 fault's shape); an engine that writes no saved conversation at all (the toy
  engine, a config without a session folder) gets a NOTE - the rule cannot be proved there, the answered rule
  still judges.

**The family selection** - `select_models`: every model the install serves (small_ram's `model_list`: its own
configs plus the tree's Inkling references) whose family is host-default or named with `--families`.  The
host-default constant is read from the module file's AST (`DEFAULT_HOST`, or ik2's `HOST_DEFAULT` - never
imported: the family modules pull in the server's own dependencies); Ling is the only True today
(`serve/families/ling.py:25`, 1.4.4), qfn's module (`serve/qfn_host.py`) carries no constant - Qwen4 is
never host-default, only nameable.  `--list-models` prints "name<TAB>config<TAB>model-path<TAB>family" lines;
the gate's step script skips a model whose file is not on the host by name (the plan's skip rule); a family
named with `--families` that no installed model of it was found is skipped by name with a line.  Nothing
selected is a line and exit 0, not a fail.

**Pass / fail** (item 2): behaviour only - answered, cached, no error line (the engine log's stop lines,
`release_gate.soak_stop_lines` through `SR._log_stop`), no hang - never identical text; speeds are written,
not judged (every verdict passes `min_tok_s=0.0` and no first-words bound; the figures print beside the
verdict and into the `--out` JSON, `families-<stem>.json`).  The whole within `--deadline-s` (360 = the
plan's 6 minutes a model): a scenario past the deadline does not start and the step FAILs with the figures;
`SR.ask` checks the deadline too, so a hung stream is cut, and every short request carries its own timeout
(120 s).  Only the servers the step started are stopped: a port already answering `/health` is a FAIL naming
it, never a stop and never a use, and a `finally` stops the run's own servers however the run ends.

**Reuse** (item 3): `StartedServer`, `ask`, `Answer`, `answer_verdict`, `_log_stop`, `long_prompt`,
`derived_cfg`, `server_cmd`, `mock_server_cmd`, `model_list`, `_scenario`, the clock constants and the stop
lines are small_ram's (imported, never copied); the restore lines are release_gate's own
(`longctx_restore_lines`); the save lines are long_ctx_check's own three (attributed in the tool); the card
hold is the gate's (`MODEL_STEPS` wrapping, `_card_hold_block` - the tool never claims a card).

**The gate wiring** - `tools/release_gate.py`: the `families` step between `small-ram` and `load`/`soak`
(`_step_families`, Linux/bash; `_step_families_win`, PowerShell, SKIPs without a card), in `MODEL_STEPS`
(the prod-clear wrap, the holds, the in-flight wait), `FAMILIES_DEADLINE_S = 360`, the module docstring's
step list, `--families A,B`.  `tools/test_release_gate.py`: the `FamiliesStep` class (the generated step's
text, the model step's place, the win SKIP, the tool's own `--list-models` run here) and the step-count
consequences (12 paul holds, the beta's last step now `families`).  `docs/RELEASE-CHECKS.md`: the step as
item 11, load/soak renumbered 12/13, the model-steps list carries it.

## Files

- `tools/gate/README.md` (item 1's table)
- `tools/gate/families.py` (new, the step tool)
- `tools/gate/test_families.py` (new, the plan's item 4's tests)
- `tools/release_gate.py` (the step, the wiring, the docstring, `--families`)
- `tools/test_release_gate.py` (the step-generation tests)
- `docs/RELEASE-CHECKS.md` (the step's docs)

## Tests run and their results

Run one at a time, CPU only, no GPU, no engine binary (the toy engine is `serve/server.py --engine mock`,
in-tree, no card):

- `tools/gate/test_families.py` - **21 tests, OK** (79 s).  Every PASS rule's failing case: answered (the mock
  scripted to answer nothing fails all four scenarios), cached (a save line with no restore line fails the
  restart with "no restore line - the turn re-read from 0"; a save with a restore line passes with its note;
  an engine that saves nothing gets its NOTE; the restart's follow-up carries turn 1's history), no error line
  (a watchdog line in the engine log fails the scenario that meets it), no hang (a server that answers
  `/health` but never the request fails on its own timeout; a deadline over fails every scenario without
  starting one).  Plus: the plan's numbers pinned (24K, 6 minutes, the four scenarios, small_ram's clock -
  chat-beside's reuse proven by the patched turn-1 time), the host-default constants read from the tree's own
  files (Ling True, deepseek/glm/hy4/minimax/ik2 False, qfn none), the selection (host-default selected,
  `--families` adds, a named family with no installed model skipped by name), the save/restore evidence lines
  (the engines' own, the RAM moves out), the occupied port (neither stopped nor used), the config on disk
  untouched to the byte and the derived copies (chat-beside's `--parallel 2`).
- `tools/test_release_gate.py` - **248 tests, OK** (2.8 s).  The gate's pure parts, including the new
  `FamiliesStep` class and the `bash -n` sweep over every host's generated scripts.

A scratch end-to-end run of the whole step against the toy (`scratch/families-smoke.py`, kept out of git):
PASS - all four scenarios answered, the restart's cached rule with its NOTE (the toy writes no saved
conversation), 16 s of the 300 s deadline.

## HIP / CUDA

No C++, CUDA or HIP source was touched (the step is Python; the engine binaries and `serve/` are untouched):
no HIP `-fsyntax-only` check is owed and no CUDA build is owed - say so, per the rules.

## GPU tests left to the manager (unrun here, as instructed)

The card runs must show, per host:

1. **The families step on the host-default family's models** - Ling on the model host (DEFAULT_HOST since
   1.4.4): the three short questions answer; the 24K first question answers non-empty on a fresh start (the
   first-request failures' shape, ref/9070xt-ram8.txt); the chat's first words and pause beside the read (the
   read-starvation figures' shape, ref/p40-wait-chunk.txt's beside them); the restart's chat goes on with its
   cached tokens - the first server's log carries the save line, the restarted one the restore line (the
   12-28/29 "chat back after a restart" fault's shape).
2. **`--families` on the hosts that carry other models** - e.g. `--families ik2` where the P40 install serves
   Inkling: the same four scenarios on that family.
3. The speeds recorded in the gate's out dir (`families-<model>.json`) read beside the last release's figures.
4. The full gate on an rc carries the step like the others (`--release` needs it as any model step).

### The one command per machine

From the checkout being gated (the gate sshes to the host; the Mac runs its own gate locally):

```
python3 tools/release_gate.py mangonel <ref> --only families
python3 tools/release_gate.py mortar   <ref> --only families
python3 tools/release_gate.py paul     <ref> --only families
python3 tools/release_gate.py mac      <ref> --only families     (locally, on the Mac)
python3 tools/release_gate.py win      <ref> --only families     (SKIPs without a card)
```

(`--only families` records the run partial; a full gate runs it between small-ram and load/soak.  The tool
also stands alone per model: `python3 tools/gate/families.py --config <cfg> --root <install> --port 8092`.)

## Open questions for the manager

1. **"Two chats beside a long read"** (the plan's why) is read as one chat conversation with two turns (the
   plan's item 2 names "a chat beside that read (first word and pause)"; small_ram's (c) is the same shape).
   If two concurrent chat SESSIONS beside the read are meant, the scenario grows a second thread - a small
   change, named here because the two readings differ.
2. **The 6 minutes a model vs a 24K prefill**: on the slow hosts a 24K-token first question's prefill plus
   the step's five starts can approach the budget; the tool FAILs with the figures (the plan's own rule).  A
   longer `--deadline-s` for the P40, or fewer scenarios there, is the manager's call.
3. **The cached rule's degradation**: an engine whose save line matches none of the three known formats gets
   the NOTE (not a FAIL) - the rule cannot be proved there.  If a production engine that saves in an unknown
   format should FAIL, the manager names its line and it joins `_SAVE_RES`.
4. **`--families` takes family names** (maya_quants.family_of's: qfn, deepseek, glm, ling, ik2, hy4, minimax,
   glimmer, mistral5), not model or config names.
5. **Qwen4 has no host-default constant** (`serve/qfn_host.py` carries SWITCH but no DEFAULT_HOST): Qwen4 is
   never selected by the constant, only by `--families qfn`.  If Qwen4 should be host-default on the
   production hosts, the constant is a serve/ change this plan did not touch.
6. **The toy engine's FIFO serializes requests**, so the toy tests pin the verdicts, not the concurrency; the
   chat-beside-a-read concurrency and the cached rule's real save/restore lines are proven only by the
   manager's card runs.

## Rules checked

No new `SAGUARO_*` setting read (nothing to allowlist).  The tests remove every folder they make
(`scratch/families-tests-*`, `scratch/families-sel-*`, added cleanup, also when a test fails); nothing is
written outside the worktree (scratch/ only).  No GPU run, no engine binary, no nvidia-smi/rocm-smi load.
Relative paths only; no cd; no git stash; no pkill -f/pgrep -f; no sub-agents; the plan's named test modules
run one at a time; no Co-Authored-By / Claude-Session / Assisted-by lines; no `git add -A`; nothing pushed.
The REPORT is committed as the task names it (the branch's own history carries its REPORT files; ref/RULES.md's
12-28 line is noted and the task's explicit instruction followed).