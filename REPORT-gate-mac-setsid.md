# REPORT - gate-mac-setsid (1.3.6, small)

## What changed

The Mac path of the release gate's server lifecycle: 1.3.5-rc4's Mac gate run left its server on :8091 after the
monitor step, because macOS has no `setsid(1)` - the step's `setsid nohup ...` start failed (or the group stop
`kill -- -pid` had no group of its own to take), so the server outlived the step.

`tools/release_gate.py`:

- `_server_up`: the stock start now picks its way into its own process group on the host -
  `command -v setsid` keeps the Linux path exactly as 9a97af244 made it (`setsid nohup ./saguaro.sh ...`); where
  setsid does not exist (macOS) the beta install's own python leads the child instead:
  `"$BETA/.venv/bin/python" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup ./saguaro.sh ...`.
  `os.setsid()` makes the child its own session and group leader and `execvp` keeps the pid, so `$!` is still the
  group's leader and the group stop (`kill -- -"$started"`, TERM then -9) takes the server too.
- New `_port_free()`: after the group stop, the port is verified free - `lsof -ti ":$PORT"`; whatever still holds
  it is named (`ps -p ... -o pid=,command=`), killed (TERM, then -9). A host without lsof skips the check.
  It runs in both stop paths: `_server_down` (the normal stop) and `_server_up`'s start-timeout exit.
- Docstrings updated to say why (the 1.3.5-rc4 Mac gate's server on :8091).

`tools/test_release_gate.py` (the Mac step scripts' text):

- `MonitorStep.test_the_start_guard_and_the_stop`: now pins the `setsid` path, the `command -v setsid` choice and
  the `os.setsid(); os.execvp` fallback.
- New `MonitorStep.test_the_stop_verifies_the_port_is_free_and_names_what_holds_it`: pins `lsof -ti ":$PORT"`,
  the naming (`ps -p`), the TERM-then-KILL of the holders, and that the check runs after the group stop.
- `PageStep.test_the_server_is_started_and_stopped_as_the_monitor_step_does`: the same pins for the page step.

## Base note

The worktree branch was cut at ec20e9978 (the 1.3.4 merge), 361 commits behind the plan's named base. The branch
was fast-forwarded to `saguaro/release/1.3.5` (d4762a34c, v1.3.5-rc5) - an ancestor relationship, so no history
was rewritten - before the fix was made on top. The fix commit: 41152e4e0.

## Files

- tools/release_gate.py
- tools/test_release_gate.py
- scratch/ (gitignored): the functional-check scripts below, not committed.

## Tests run (CPU-only, no GPU, no ssh)

- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_release_gate -v` - **68 tests, OK** (includes
  `bash -n` syntax checks of every generated step script on every host).
- Functional checks of the generated shell, run here (scratch/, CPU-only):
  - the setsid start path: child's pgid == pid, `kill -- -pid` took it (group stop worked);
  - the macOS fallback line verbatim (`python3 -c 'import os,sys; os.setsid(); os.execvp(...)' nohup ...`):
    pgid == pid == sid, group stop worked;
  - the `_port_free` block against a real listener (python http.server): passes through when the port is free;
    against a SIGTERM-ignoring listener the group stop missed, it named the holder (ps), TERMed, then KILLed -
    port free at the end.

## GPU tests left to the manager (none run here)

- The gate itself on the Mac: `python tools/release_gate.py mac v1.3.6-rc1` (monitor/page/restart-saves steps
  load the Metal engine) - the real proof that the step's server stop now frees :8091 (or the config's port).
- The other hosts' gate runs (mangonel/mortar/paul) if the rc is gated again; `--load` (tools/parity_load.py)
  where an engine changed.

## Open questions

- `nohup` is assumed present on the Mac for the fallback's exec target (it is part of macOS's base system; the
  exec would fail loudly in saguaro-gate-server.log if not, and the step's start-timeout path now also frees the
  port).
- `lsof` is assumed on the gate hosts for the port check; where it is missing the check skips silently (the
  group stop remains the primary mechanism). The Mac has lsof.
- The check only runs when the step started the server (`$started` non-empty) - a server that was already up (a
  service) is never touched, as before.