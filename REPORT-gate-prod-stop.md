# REPORT - gate-prod-stop (the release gate clears production off the cards before its model steps)

Plan: `PLAN-gate-prod-stop.md` (1.3.4: hit twice - mangonel rc1 and mortar rc2 failed served-smoke because
production was loaded beside the beta engine; Paul had to stop his Qwen4 by hand). Base: saguaro/dev, branch
`saguaro/q1-gate-prod-stop`. No GPU was used at any point: everything below is CPU-only (text generation,
`bash -n`, mocked ssh).

## What changed

`tools/release_gate.py` - around the steps that load a model (`served-smoke`, `restart-saves`, `load` -
`MODEL_STEPS`), per host, the generated step script now opens with a prod-clear block and restores everything
through a `trap ... EXIT` (the script's try/finally: however the step ends - pass, fail, or its own AWAY -
production is back and the claim is gone):

- **Claim**: a `CLAIM release-gate: <ref> <date>` line appended to the host's `/tmp/gpu-status` (the repo's
  `tools/ik2/claim.sh` convention, removed again with the same exact-line grep/cat pattern). The ref is assigned
  plain (`shlex.quote`) and read back as `$GATE_REF`, so its text is never re-parsed.
- **mangonel**: `touch /tmp/mangonel.hold` (the local agents held), `sudo -n systemctl stop llama-swap`;
  restore: `sudo -n systemctl start llama-swap`, hold file removed, claim removed.
- **mortar**: `sudo -n systemctl stop saguaro` only if `systemctl is-active` says it was active; restore starts
  it only if it was active. No hold (the plan names none).
- **paul**: wait until its production server's own log
  (`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log` - llama-swap's journal does NOT log requests) shows
  no write for 5 min (up to 10 min of waiting; still busy -> the step exits 254, the host is recorded AWAY -
  never cut a request off); then stop ONLY the production Qwen4 server process
  (`pgrep -f "serve/server.py.*saguaro-qwen4-35b-a3b-ud-q4_k_xl.json"`, any process whose cmdline names
  `saguaro-beta` is excluded - never the gate's own install; SIGTERM, wait up to 90 s, then -9). Never
  llama-swap's unload API, never systemctl. The agents are held with `/tmp/paul.hold` **on mangonel** (the plan:
  the agents that manage Paul's box run there): `run_host` touches/removes it over ssh around every model step,
  also when the step fails or the host is unreachable. No restore action: llama-swap reloads the pinned model
  (ttl 0) on demand afterwards. Right before the step, GPU 1's VRAM is re-checked (llama-swap may reload at once
  for an in-flight request): over 1 GiB -> stop once more; still over -> exit 254, the host is recorded AWAY
  with the script's reason (`AWAY_RC = 254`, new: `run_host` maps it to an AWAY row and exit 2).
- **VRAM check** (all three hosts, after the stop, before the step): a card whose used VRAM is over half its
  total (nvidia-smi, rocm-smi on the AMD box) fails the step naming the holder (`--query-compute-apps` /
  `--showpidgpus`, best effort); no smi tool at all is a NOTE, not a verdict.
- **mac**: unchanged - it runs its own gate locally.
- `--dry-run` prints all of these actions (a summary line per host plus the scripts themselves); the module
  docstring and `docs/RELEASE-CHECKS.md` say the same (the doc's "the gate never touches production" was stale).

`tools/test_release_gate.py` - 17 new tests (50 -> 67), ssh/systemctl mocked or never called:

- `ProdClear`: only the model steps are wrapped (the Mac never); the claim line and its removal; the ref quoted
  safely; mangonel's stop/start/hold; mortar's conditional stop; Paul's quiet-log wait, process-only stop with
  the beta exclusion, GPU-1 recheck before the step; the VRAM fail-fast; ordering (stop and trap before the
  step's command).
- `RunHost` (fake `ssh_run`): the `/tmp/paul.hold` touch/rm pairs around every model step (3 with `--load`),
  in order and also on an unreachable host; a 254 recorded AWAY with the script's reason (exit 2); a FAIL still
  stops the run; the other hosts need no hold over ssh.
- `ProductionIsNeverTouched`: extended - every step on the Mac and every non-model step everywhere still never
  names `/opt/llm/saguaro`; Paul's clear names exactly one production path, the plan's log; mangonel's and
  mortar's clears name none.
- `MainModes`: the dry-run test updated to the new wording and a new test that `--dry-run` prints the
  prod-clear actions (and that the Mac's does not).

## Files

- `tools/release_gate.py` (commit ae9037b38)
- `tools/test_release_gate.py`, `docs/RELEASE-CHECKS.md` (commit ac58af411)
- `REPORT-gate-prod-stop.md` (this file, committed with it)

## Tests run and results

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_release_gate -v` -> **Ran 67 tests ... OK**
  (CPU-only; the generated scripts are syntax-checked with `bash -n` for all 4 hosts x 8 steps by
  `SyntaxOfTheGeneratedScripts`; nothing was run on a card, no ssh, no systemctl).
- Manual `--dry-run` for all four hosts (`scratch/dryrun-<host>.txt`, `--load`): rc 0, and every generated
  script passes `bash -n` (checked separately, all 32 OK).

## GPU tests left to the manager (none run here)

The change is only visible against the real hosts - please run the gate itself (it drives the cards there):

1. `python tools/release_gate.py mangonel <rc> --dry-run` then a real run on mangonel: watch the CLAIM line in
   `/tmp/gpu-status` appear and disappear, `/tmp/mangonel.hold` held, llama-swap stopped/started, and
   served-smoke passing with production off the cards.
2. The same on mortar (the `saguaro` service: confirm it is only started again when it was active before).
3. The same on paul: the quiet-log wait, the Qwen4 process stop (Paul's production), the `/tmp/paul.hold` on
   mangonel, the GPU-1 recheck; then confirm llama-swap reloads production on demand afterwards.
4. A failure drill (optional): make a step fail (e.g. a bad ref) and confirm production comes back anyway
   (the trap) and the claim line is gone.

## Open questions

1. **`/tmp/paul.hold` on mangonel** - implemented literally as the plan words it (the gate ssh's to mangonel
   and touches/removes it around each of Paul's model steps, `PAUL_HOLD`). If the hold file is actually expected
   on Paul's own host, it is a small change (`PAUL_HOLD = ("paul", ...)` would then move into Paul's step
   script).
2. **monitor and page also load a model** (they start the install's server when it is not up), but the plan
   names only served-smoke, restart-saves and load - they are left unwrapped. The same production-beside-beta
   failure could in principle hit them; say the word and I will wrap them too.
3. **Paul's quiet check** uses the log's mtime (no write for 5 min) as "no request in its log for 5 min", with
   a 10-min wait budget and then AWAY - the plan gives no fallback; confirm the budget.
4. **Paul's production is not force-reloaded** after the steps (the plan: "llama-swap reloads it on demand
   afterwards"), so it stays unloaded until the next request arrives. The p40_repeatability protocol does a
   reload request; the gate does not - confirm that is meant.
5. **The VRAM check covers every card** (the plan: "most of a card's VRAM"). If Paul's GPU 0 is persistently
   occupied by something else, Paul's model steps will FAIL by design - the p40 tools suggest GPU 0 is special
   ("GPU 1 ONLY - never GPU 0"); confirm whether the check should only cover the gate's own card.
6. `AWAY_RC = 254` is a new protocol between the step scripts and `run_host` (the step's last output line is
   the AWAY reason). Documented in the docstring; no other tool reads it yet.