# REPORT-gate-small-ram-144: the release gate's small-RAM step

The plan's four items, done in the worktree, CPU + Python only, no card touched.  The gate's new steps run
against the toy engine here; the card runs are the manager's (listed below, unrun).

## What changed

**The step** - `tools/gate/small_ram.py` (new): one model at a time, four scenarios (the plan's a-d), each on
a fresh start the step stops again:

- (a) `first-long-read` - a fresh start whose FIRST request is a 20K+ token prompt (the tool builds ~26K
  tokens of text; the server's own `prompt_tokens` is recorded and checked against the 20K bound when it
  reports one).  The ik2 first-read OOM and the Ling first-request failures' shape.
- (b) `capped` - a start with the experts' RAM capped so some come from the drive: the flag the config already
  carries (`--expert-ram-gib` / `--ram-cap-gib` / the `expert_ram_gib` key), else the one the engine's own
  `--help` knows (the plan's two; `--resident-budget-gib` is the setup's RAM tier, not the plan's cap - an
  engine knowing neither skips (b) with a line).  The cap is worked out from the load's own figures: (a)'s log
  line "RAM store up to X GiB of Y GiB asked for" (`app/model_host/host_main.cpp:1103`) - the cap is half of
  the ask (at least 1 GiB), the rest read from the drive.  Then three short prompts, a long read, a follow-up.
- (c) `wait` - a short chat 2 s and 20 s into a long read, with a pause of 3 s between its two turns: first
  words and tok/s of each turn (the read-starvation figures' shape).  The derived config carries `--parallel`
  at least 2 (a config's own `--parallel` always wins; the scenario needs two conversations at once - lifted
  here, noted).
- (d) `stock` - the start from the STOCK setup's own config, UNCHANGED (its bytes are its bytes after the run;
  only the command line's `--port` names the gate's port), one short chat.

The model list is the install's own (`--list-models`: "name<TAB>config<TAB>model-path"): every config the
install serves (`tools/config_names.py`'s `list_configs`) plus the tree's Inkling reference configs
(`configs/Inkling-2-Mini-UD-Q4_K_XL*.json`, the variant whose cards fit the host's card count preferred),
deduped by model path.  The gate's step script skips a model whose file is not on the host machine with one
line (the plan's skip rule).

**Pass / fail** (item 2): an error, an empty or broken answer (a stream ended without its `[DONE]` /
`finish_reason`), an engine that ended = FAIL.  Speeds print beside their bound and into the `--out` JSON
(`small-ram-<model>.json`, with the bounds used) to be read beside the last release's figures; FAIL only past
the bound given per step (`BOUNDS`: a decode bound per scenario, (c)'s own chat first-words - 180 s - and
decode - 0.5 tok/s - bounds; `--min-tok-s` / `--c-max-first-s` move them).  Greedy texts are never compared
for equality.  The engine log's stop lines are judged by `release_gate.soak_stop_lines` (the gate and the
hosts read them one way).

**Budget and the port** (item 3): the whole within `--deadline-s` (900 = the plan's 15 minutes a model on a
P40) - a scenario past the deadline does not start and the step FAILs with the figures; `ask()` checks the
deadline too, so a hung stream is cut; one start's wait never runs past it.  Only the servers the step started
are stopped: a port already answering `/health` is a FAIL naming it, never a stop and never a use, and a
`finally` stops the run's own servers however the run ends (verdict, exception, signal).

**The gate wiring** - `tools/release_gate.py`: the `small-ram` step between `ram-growth` and `load`/`soak`
(`_step_small_ram`, Linux/bash; `_step_small_ram_win`, PowerShell, SKIPs without a card), in `MODEL_STEPS`
(the prod-clear wrap, the holds, the in-flight wait), `SMALL_RAM_DEADLINE_S = 900`, the module docstring's
step list.  `tools/test_release_gate.py`: the `SmallRamStep` class (the generated step's text, the model
step's place, the win SKIP, the tool's own `--list-models` run here) and the step-count consequences (11 paul
holds, the beta's last step now `small-ram`, the `$BETA:` wording the win script's variable rule forbids).
`docs/RELEASE-CHECKS.md`: the step as item 10, load/soak renumbered, the model-steps list carries it.

## Files

- `tools/gate/small_ram.py` (new, the step tool)
- `tools/gate/test_small_ram.py` (new, the plan's item 4's tests)
- `tools/release_gate.py` (the step, the wiring, the docstring)
- `tools/test_release_gate.py` (the step-generation tests)
- `docs/RELEASE-CHECKS.md` (the step's docs)

## Tests run and their results

Run one at a time, CPU only, no GPU, no engine binary (the toy engine is `serve/server.py --engine mock`,
in-tree, no card):

- `python3 tools/gate/test_small_ram.py` - **27 tests, OK** (49 s).  The toy-engine tests: the plan's numbers
  pinned ((c)'s 2 s / 20 s / 3 s clock, the 20K+ bound, the bounds' shape); each step's FAIL shown where it
  should fail (an error, an empty answer, a broken answer, an engine that ended, a chat that stood still past
  (c)'s bound, a decode under its bound, a deadline over, an occupied port whose server is neither stopped nor
  used); the cap worked out from the load's own RAM store line and carried by the derived config (`--expert-ram-gib
  4` from an 8.00 GiB ask); (b)'s SKIP line where neither the figures nor the flag are there; the whole's PASS
  on a healthy toy; (d)'s config unchanged to the byte.
- `python3 -m unittest tools.test_release_gate` - **243 tests, OK** (2.4 s).  The gate's pure parts, including
  the new `SmallRamStep` class and the `bash -n` sweep over every host's generated scripts.

A scratch end-to-end run of the whole step against the toy (`scratch/sanity_small_ram.py`, kept out of git):
PASS - (a), (c), (d) answered, (b) skipped with its line, 30 s of the 300 s deadline.

## HIP / CUDA

No C++, CUDA or HIP source was touched (the step is Python; the engine binaries are untouched): no HIP
`-fsyntax-only` check is owed and no CUDA build is owed - say so, per the rules.  `serve/qfn_engine.py` was
not touched (no engine change).

## GPU tests left to the manager (unrun here, as instructed)

The card runs must show, per host:

1. **(a) on the models the first-request failures were found on** - Inkling/ik2 on the P40 (the first-read
   OOM) and Ling on the 9070 host (the first-request "needs N experts from the drive at once, its cache holds
   16" failures, ref/9070xt-ram8.txt): the first request (20K+ prompt) answers non-empty, the engine survives
   it, no OOM; the first-words / tok/s figures recorded.
2. **(b) on a model whose load prints the RAM store line** - Ling on the 9070 (the 8.00 GiB ask → a 4 GiB
   cap): the three short prompts answer (the ref's failure shape), the long read and the follow-up answer, the
   capped start's log carries the cap line.
3. **(c) on the P40** - the chat's first words and tok/s at 2 s and 20 s into the read, beside ref/
   p40-wait-chunk.txt's figures (16.8 s / 3.0 tok/s with `SAGUARO_HOST_READ_WAIT_CHUNK` off; the on figures
   beside them).
4. **(d)** every model's stock config starts from its unchanged config and answers one chat.
5. The full gate on an rc carries the step like the others (`--release` needs it as any model step).

### The one command per machine

From the checkout being gated (the gate sshes to the host; the Mac runs its own gate locally):

```
python3 tools/release_gate.py mangonel <ref> --only small-ram
python3 tools/release_gate.py mortar   <ref> --only small-ram
python3 tools/release_gate.py paul     <ref> --only small-ram
python3 tools/release_gate.py mac      <ref> --only small-ram     (locally, on the Mac)
python3 tools/release_gate.py win      <ref> --only small-ram     (SKIPs without a card)
```

(`--only small-ram` records the run partial; a full gate runs it between ram-growth and load/soak.  The tool
also stands alone per model: `python3 tools/gate/small_ram.py --config <cfg> --root <install> --port 8091`.)

## Open questions for the manager

1. **The bounds' figures** (2.0 tok/s decode, 180 s first words) are generous readings of the ref figures;
   tighten them after the first card run if the numbers land well inside.
2. **The cap fraction** (half of the load's ask) is a decision the plan left open ("capped so that some come
   from the drive"); another fraction is a one-line change (`ram_cap_from`).
3. **Qwen4/qfn has neither of the plan's two cap flags** (`--resident-budget-gib` is the setup's RAM tier):
   (b) skips with a line on Qwen4.  If a capped scenario is wanted there, the manager names the flag.
4. **The Inkling config's variant** is picked by the host's card count (the variant that fits first); the
   manager may want to name one config per host instead.
5. **(c)'s "pause of 3 s between its two turns"** is read as: turn 1 at 2 s into the read, turn 2 at 20 s into
   the read, with at least 3 s between turn 1's end and turn 2's send.
6. **The toy engine's FIFO serializes requests**, so the toy tests pin the verdicts, not the concurrency; the
   chat-beside-a-read concurrency is proven only by the manager's card runs.

## Rules checked

No new `SAGUARO_*` setting read (nothing to allowlist).  The tests remove every folder they make
(`scratch/small-ram-tests-*`, added cleanup, also when a test fails); nothing is written outside the worktree
(scratch/ only).  No GPU run, no engine binary, no nvidia-smi/rocm-smi load.  Relative paths only; no cd; no
git stash; no pkill -f/pgrep -f; no sub-agents; the plan's named test modules run one at a time; no
Co-Authored-By / Claude-Session / Assisted-by lines; no `git add -A`; nothing pushed.  The REPORT is committed
as the task names it (the branch's own history carries its REPORT files; ref/RULES.md's 12-28 line is noted
and the task's explicit instruction followed).