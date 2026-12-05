# REPORT - u3-beta-channel-release-gate

Plan: `PLAN-u3-beta-channel-release-gate.md` (three steps, from the owner's 12-04 notes): set up the beta channel
as a real stock deployment of the candidate on all four test hosts before any release. Done: the deployment gate
is first in `docs/RELEASE-CHECKS.md` (the prerelease rule as the first rule), `tools/release_gate.py` runs the
gate's per-host steps over ssh with the stock commands only and refuses to print a release command for a commit
with no passing rc, and its command generation is tested (no ssh in the tests). Committed per step; no GPU
touched, no ssh run (the pure parts are what the tests and the self-checks exercise).

## What changed

**Step 1 (commit 8a7e62759) - `docs/RELEASE-CHECKS.md`**: the "Deployment gate" section, first in the release
procedure (right after the tools table, before section 1; and step 0 of "How a release uses it"):

- **The first rule**: every release - hotfixes included - starts as a PRERELEASE: tag `vX.Y.Z-rcN` (VERSION
  `X.Y.Z-rcN`), `gh release create --prerelease`, deployed by the gate onto the four hosts' `/opt/llm/saguaro-beta`
  with the stock commands; only after the gate passes is the SAME commit tagged `vX.Y.Z` (VERSION bump commit
  only) and released. About/Update offers prereleases only to installs on the beta channel.
  `tools/release_gate.py` refuses to print a release command for a commit with no passing rc.
- **The gate**: the candidate (branch or rc tag) installed/updated with the STOCK commands into
  `/opt/llm/saguaro-beta` - a second install beside production, which the gate never touches, nor its ports - on
  mangonel (4x T4, CUDA 13, AVX1, llama-swap), mortar (RX 9070 XT, HIP), Paul's box (P40 sm_61, CUDA 12 - the
  toolkit that broke 1.2.14's build) and the Mac (Metal); each host: the build log clean, `./saguaro.sh --report`,
  served_smoke (answer/stream/thinking/tool/parallel/drafting) against the beta install's own server on its own
  port, the CLI (`monitor --once`), a restart with saves, and for the engines that changed a short load run
  (`tools/parity_load.py --steady-s 120`). Only when all four pass: tag, release, then update production with the
  same commands. The incidents it would have caught are named: 1.2.15 (CUDA 12 build), 1.2.14's missing CLI on
  mangonel, mortar's stale config.
- **Away hosts**: the gate passes when the rc passed on EVERY host that is available to run it; the table records
  each host as PASS / FAIL / AWAY with the reason (unreachable, on hold by its owner, hardware down); a reachable
  host that was not run is a FAIL, not AWAY; the release notes' check line lists which hosts the rc passed on.
- **Test releases**: `/opt/llm/saguaro-beta` is also where test releases go (a feature branch deployed there with
  the stock commands on every host; card tests run against the beta install's server, not a dev tree's binary);
  the gate script's `<host> <ref>` mode does exactly this deploy for any ref, and the docs say so (with the
  usage lines).
- A tools-table row for `tools/release_gate.py`, and step 0 in "How a release uses it" pointing at the gate.

**Step 2 (commit 765e7fecc) - `tools/release_gate.py`** (493 lines):

- `HOSTS` (release_gate.py:65): the four hosts (ssh alias = the host's name) with what each is, the check line's
  words, and how the table names it.
- `steps_for(host, ref, a)` (release_gate.py:78): the pure command generation - `(name, shell script)` per step,
  in order: `update` (the stock install/update: the README's clone line when the beta install is missing,
  `git fetch origin --tags`, `git checkout <ref>`, `./saguaro.sh --yes --no-start` so the gate owns the server's
  lifecycle), `build-log` (no `[X]` in `maya-setup.log`, no error line in `build-engine.log` / `build-vision.log`;
  a missing log is clean - nothing compiled this run), `report` (`./saguaro.sh --report` + the file),
  `served-smoke` (`tools/qwen4/served_smoke.py --root <beta>` - the install's own server.py, not a dev tree's -
  on the gate's own `--port`, `--mtp 3` for the drafting item by default), `monitor`
  (`./saguaro.sh monitor --once --config <the install's most recently used config>`; the stock start when the
  server is not already up on the config's port, stopped again when the gate started it), `restart-saves`
  (`tools/qwen4/saves_check.py --items disk --served` - a conversation, the server restarted, the next turn read
  from disk), and `load` only with `--load` (`tools/parity_load.py --steady-s <n>`). Every script stays inside
  the beta install; the ref and paths are `shlex.quote`d; production is never named.
- The record: `scratch/release-gate.jsonl` (one JSON row per run; `--jsonl` overrides); `latest_by_host` - the
  newest run per (ref, host) is the table's row.
- `gate_verdict` (release_gate.py:270): PASS when every host is PASS or AWAY and at least one PASSed - a FAIL or
  a host with no recorded run is a FAIL (a reachable host that was not run is a FAIL, not AWAY), and a release
  needs basic checks that ran (every host AWAY is a refusal, not a pass).
- `table_text` (release_gate.py:281): the PASS / FAIL / AWAY / NOT RUN table per ref with the reasons and counts.
- `release_plan` (release_gate.py:314): the pure release decision - refuses a ref that is not an `vX.Y.Z-rcN` tag
  (printing the first rule), a host with no recorded run, a FAIL (with its reason), an unreadable row, or every
  host AWAY; on a passing table prints the release commands (`git checkout <rc>`, `echo X.Y.Z > VERSION` - the
  VERSION bump commit only, `git commit`, `git tag vX.Y.Z`, `git push`, `gh release create vX.Y.Z` - not
  `--prerelease`) and the release notes' check line listing which hosts the rc passed on (the AWAY ones with
  their reasons).
- `ssh_run` (release_gate.py:370) is the only function that touches ssh (`ssh -o ConnectTimeout=10 <host> bash -s`,
  the script on stdin); `run_host` runs the steps until one FAILs (its output's tail is the recorded reason) and
  records an unreachable host (ssh's 255) as AWAY, never FAIL.
- `main` (release_gate.py:414): the modes - `<host> <ref>` (run, or `--dry-run` to print), `--away REASON`
  (record AWAY, run nothing), `--table [ref]`, `--release <ref>`; the guards - unknown host, `--beta` equal to
  the production install (`/opt/llm/saguaro`, trailing slash included) refused, `--gguf` required for a host run.
  Exit codes: 0 a PASS or a recorded AWAY, 1 a FAIL, 2 nothing ran.

**Step 3 (commit 13bf0effa) - `tools/test_release_gate.py`** (450 lines, 44 tests): the steps and their order;
the stock commands only (clone URL, fetch/checkout, `./saguaro.sh --yes --no-start`, `--report`, served_smoke
with the beta install as its `--root`, monitor's start/stop guard and config resolution, saves_check's
`--items disk --served`, parity_load's `--steady-s`); the ref and beta dir quoted; `--mtp none` skips drafting
and the optional flags appear only when given; no generated script names the production install (a path-component
regex that keeps `/opt/llm/saguaro-beta` out of the match) and `/opt/llm/saguaro` is refused as `--beta`; every
generated script is valid bash (`bash -n`, over all four hosts x two knob sets, skipped without bash); the
build-log step's logic run against clean / stopped / errored / absent logs; the record's round trip, the corrupt
line skipped, and the newest-run-per-host rule; the table's verdicts (all AWAY and NOT RUN are FAILs); the
release plan (the VERSION bump, the tag, `gh release create` without `--prerelease`, the check line's exact
words, every refusal); the CLI's pure modes through `main()` (unknown host, missing `--gguf`, `--dry-run`,
`--away` + `--table`, `--release` refused and passing). No ssh (`ssh_run` is never called), no GPU, nothing
written outside temp dirs.

## Tests run and results (CPU only, one at a time)

- `python -m unittest tools.test_release_gate` - the plan's step-3 module: **44 OK**.
- Self-checks before the module was final (all ad hoc, all reproduced as tests now): `py_compile` on both new
  files; the CLI's refusal and recording paths (`--away`, `--table`, `--release` in every state, the production
  `--beta` refusal, the missing-`--gguf` refusal); the build-log script's logic against fake logs under
  `scratch/` (bash only); `bash -n` on 38 generated scripts (3 knob sets x 2 hosts x 6-7 steps) - all valid.
- The plan names no other test module; the run instructions allow only the plan's, so the full tools suite was
  not run. The docs edit was checked against the two strings `tools/test_rename_upstream.py` pins in
  `docs/RELEASE-CHECKS.md` ("sit on `./saguaro.sh --bench`", "`saguaro-nightly.json` in the checkout") - both
  intact (grep); that module was not run (not the plan's).
- Serve tests: none - no serve file touched.

## GPU runs left to the manager (none done here)

Nothing in this change runs a GPU from this worktree - no engine built, no card touched, no `nvidia-smi`, no ssh
to a host. The gate's own steps are GPU work ON the four hosts; the manager runs them:

1. The first real gate run, per host (the whole point of the tool): tag the candidate's rc (or pick a branch -
   the test-release mode), then on each host `python tools/release_gate.py <host> <ref> --gguf <the host's Qwen4
   shard 1>` - `--dry-run` first to eyeball the commands. The steps that need the per-host facts: `--exe`
   (served_smoke / saves_check default to the T4 build's `build-q4-sm75/saguaro-qfn` - mortar (HIP) and the Mac
   (Metal) need the install's engine), `--gpu` / `--split-gpus` (mangonel's 4x T4 split), `--config` (the beta
   install's run config, if the most recently used one is not it), `--port` (the gate's port for the smoke and
   saves servers - it must not be production's).
2. `--load` (the short parity run for the engines that changed) once `tools/parity_load.py` exists (open
   question 1) - until then run without `--load`.
3. `--release <rc>` on the machine holding the record, once the table passes - it prints the release commands and
   the check line for the notes.

## Open questions / observations (for the owner)

1. **`tools/parity_load.py` is not in this tree.** The plan (and so the docs and the gate's `--load` step) name
   `tools/parity_load.py --steady-s 120`; no file by that name exists here and `git log --all` has no history
   for the path. The `--load` step is opt-in and will fail with "No such file" until the tool lands - from
   another branch, or a task of its own?
2. **The beta channel is a documented rule, not yet code.** "The About/Update path offers prereleases only to
   installs on the beta channel" is now the first rule of the docs; `serve/update.py` has no channel concept -
   its check asks GitHub's `/releases/latest` (which excludes prereleases) and its TAG regex rejects `-rcN`, so
   no install is offered an rc today (production is safe). Offering rcs to beta-channel installs is beyond the
   plan's three steps; when it is built, the rule the docs state is what it must do.
3. **The per-host facts are knobs, not hardcoding.** `HOSTS` carries what each host is (and the check line's
   words); the engine paths, the model file, the config and the ports are flags (`--gguf` required, the rest
   optional with the tools' own defaults). The first real run on each host is what pins them; if a host needs a
   permanent default, it belongs in `HOSTS` or a per-host config the owner adds.
4. **The beta install's port vs production's.** The gate uses the install's own config port for the monitor step
   and `--port` (default 8091) for the smoke/saves servers; it cannot know production's port from here, so the
   docs say the beta install's ports must differ from production's. The monitor step starts the install's server
   with the stock start when it is not up and stops it again when it started it - on a host whose beta install
   runs as a service it monitors as it is; if the owner would rather the gate never start or stop anything, that
   is a small change to `_step_monitor`.
5. **This report is committed force-added past the ambient `REPORT-*.md` exclude** (the house pattern:
   a64797b17, 9a5a350d), because the run instructions say to commit it - but `tools/test_repo_tidy.py` fails on
   a tracked `REPORT-*.md` ("no agent task files in the product tree"; f10352f08 moved the earlier reports out
   the same way). Owner's call: keep it tracked (the tidy test flags it) or move it into the task plan.