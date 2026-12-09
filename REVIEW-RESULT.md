VERDICT: MERGE-WITH-NITS - gate-mac-setsid: no correctness findings; the fix is plan-complete and correct; the one nit is cosmetic (generated-shell indentation) and nothing blocks merge.

# REVIEW-RESULT - gate-mac-setsid

## Scope

The brief names `git diff ec20e9978..HEAD`. That range is 363 commits: the first 361 are the fast-forward the
report describes (ec20e9978 -> d4762a34c, `saguaro/release/1.3.5` / v1.3.5-rc5) - already-released work that is
not this task's. This review covers the task's own two commits, `d4762a34c..HEAD`:

- `41152e4e0` - the fix: `tools/release_gate.py`, `tools/test_release_gate.py`
- `050636e6c` - the report: `REPORT-gate-mac-setsid.md`

So the code under review is `tools/release_gate.py` (+37/-8) and `tools/test_release_gate.py` (+17).

## Verdict

MERGE-WITH-NITS. The change does what the plan asks (a Mac start that leads its own process group, a stop that
verifies the port is free and names/kills what holds it), it is correct, the Linux path is untouched, the tests
pass, and I re-verified the two runtime mechanisms myself. The only nit is cosmetic. Nothing blocks merge.

## Findings (by severity)

No correctness, security or behaviour-regression findings. One cosmetic nit, then informational notes.

### NIT-1 (cosmetic) - the port-check block is emitted at column 0 inside indented blocks

`_port_free()` (tools/release_gate.py:419-436) is interpolated verbatim, so its lines sit at column 0 while the
blocks that contain them are indented: inside `_server_up`'s `if [ -z "$up" ]` (tools/release_gate.py:413, where
the `exit 1` that follows it *is* indented) and inside `_server_down`'s `if [ -n "$started" ]`
(tools/release_gate.py:447). The generated step scripts therefore read a little raggedly at the stop. Purely
cosmetic - `bash -n` passes on every generated script on every host
(tools/test_release_gate.py:485-494) and behaviour is unaffected. Indenting `_port_free()`'s returned block to
its call sites would tidy the generated output; not worth a second commit on its own.

### INFO-1 - `_port_free` kills whatever holds the port, not only the server the step started

tools/release_gate.py:423-435 names (`ps -p`) and kills (TERM, then -9) every pid `lsof -ti ":$PORT"` returns.
That is exactly the plan's ask ("verify the port is free ... and kill what holds it, naming it"). Practical risk
is low: the check only runs when the step started the server (`$started` non-empty, tools/release_gate.py:443),
and during a step the config's port is the gate's own. Noted only in case a gate host ever shares that port with
another service - then an unrelated holder would be named and killed too.

### INFO-2 - the committed tests pin text + syntax; runtime behaviour is covered by scratch checks (disclosed) and re-run here

The committed tests assert the generated shell's text and syntax-check it: the setsid path, the
`command -v setsid` choice and the `os.setsid(); os.execvp` fallback (tools/test_release_gate.py:197-207,
:242-250); `lsof -ti ":$PORT"`, the `ps -p` naming, `kill $holders` / `kill -9 $holders` and that the check runs
after the group stop (tools/test_release_gate.py:209-216); and `bash -n` over every script on every host
(tools/test_release_gate.py:485-494). They do not exercise the runtime process-group / port-free behaviour, which
needs a real host. The report discloses that this was checked functionally in `scratch/` (not committed). I
re-ran the two core mechanisms here, CPU-only:

- the macOS fallback line makes the child its own group leader - `pid == pgid == sid == $!` - and the group stop
  `kill -- -"$started"` took it (scratch/review-verify-fallback.sh);
- `_port_free` named, TERMed (ignored) then KILLed a SIGTERM-ignoring localhost listener and ended with the port
  free (scratch/review-verify-port-free.sh).

So the change is verified beyond text. (These two scratch scripts are mine, left gitignored under scratch/.)

### INFO-3 - the report's open questions are accurate per the diff

`nohup` is the fallback's exec target and is assumed present on the Mac (tools/release_gate.py:396); `lsof` is
assumed on the gate hosts and the check skips silently where it is missing (tools/release_gate.py:423); the check
runs only when the step started the server (tools/release_gate.py:443). The start-timeout path also frees the
port before `exit 1` (tools/release_gate.py:413), so a failed start does not leave the port held either.

### INFO-4 - the fallback's `os.setsid()` assumes a non-job-control shell (the gate's model)

`os.setsid()` raises EPERM if the calling process is already a process-group leader, which a job-control shell
would make of a background job. The gate never runs that way: each step runs under `bash -s`
(tools/release_gate.py:656, 664), which is non-interactive, so a background start is not a group leader and
`os.setsid()` succeeds (confirmed by INFO-2's re-run). Were it ever run interactively, the fallback would fail
loudly and the start-timeout port-free path would clean up. Noted for completeness, not a concern.

## Checks performed (each with file:line above)

- **Correctness** - the fallback (tools/release_gate.py:396) does `os.setsid()` (own session + group leader) then
  `execvp` (pid preserved), so `$!` (tools/release_gate.py:398) is the group leader and the group stop
  `kill -- -"$started"` (tools/release_gate.py:412, 444, 446) reaches the server; verified at runtime (INFO-2).
  The Linux branch is taken where `setsid` exists (tools/release_gate.py:391-392). `_port_free`
  (tools/release_gate.py:419-436) is structurally sound - if/fi balanced, it runs after the group stop in both the
  normal stop and the start-timeout exit - and verified at runtime (INFO-2).
- **Behaviour with the feature OFF (Linux) unchanged** - the setsid start command and its comment are
  byte-identical to the pre-change line (tools/release_gate.py:392; only the leading indent differs, now inside
  the `if` branch), and on Linux `command -v setsid` succeeds so that branch runs. `_port_free` is additive and a
  no-op when the group stop already freed the port. No regression.
- **Locks / threads / stdout line interleaving** - N/A: the change generates sequential shell; it adds no locks,
  no threads and no concurrent stdout.
- **Generated file** - `serve/qfn_engine.py` is not in the diff (untouched); the source+generator rule is moot here.
- **Tests really exercise the change** - the text pins + `bash -n` pass (68 tests OK); runtime verified separately
  (INFO-2).
- **No paths outside the repo, no secrets** - the diff names only the gate's own host deploy paths (`$BETA`, the
  config's port) and the install's own log (`saguaro-gate-server.log`); no credentials, tokens or keys; nothing is
  written outside the install.
- **Hygiene** - the two task commits are single-author (Ken Sanislo), carry no Co-Authored-By / Claude-Session /
  Assisted-by trailers, and are named-path; the PLAN stays uncommitted (it is in the shared exclude); `scratch/`
  is gitignored.

## What I ran (CPU-only, no GPU, no ssh)

- `tools.test_release_gate` - **68 tests, OK** (the module the plan names), via `/opt/llm/saguaro/.venv/bin/python`.
- `scratch/review-verify-fallback.sh` - my check: the macOS fallback's group creation + group stop.
- `scratch/review-verify-port-free.sh` - my check: `_port_free`'s TERM->KILL escalation against a real localhost listener.

No CUDA/HIP binary, no engine, no nvidia-smi, no gate run was touched here.

## GPU tests left to the manager (carried from the report; none run in this review)

- The gate itself on the Mac: `python tools/release_gate.py mac v1.3.6-rc1` - the monitor/page/restart-saves steps
  load the Metal engine; the real proof that the step's server stop now frees the port.
- The other hosts' gate runs (mangonel/mortar/paul) if the rc is gated again; `--load` (tools/parity_load.py)
  where an engine changed.