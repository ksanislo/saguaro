# REPORT-ci2-test-starting-isolation - serve/test_starting.py's tests interfere with each other

Branch `saguaro/q1-ci2-test-starting-isolation` off dev 433e34680. One fix commit: 99a76fbe8.
No GPU touched: every run here is the mock engine and the Node page tests, CPU only.

## Which test leaks what, and which failure is which

**The CI failure (`RealStart.test_a_failed_load_ends_under_llama_swap_once_its_health_saw_it`,
"/health never said what we waited for (port N): None") is not a cross-test leak - it is a server
bug, a torn answer.** The /health handler of the starting service set `state.failed_seen` *before*
writing the answer (serve/server.py, make_loading_handler.do_GET). Under a supervisor that Event is
what wakes `load_state.failed_seen.wait(60)` in main(); main then shuts the server down and the
process ends - and the ending can tear the very answer that had just told the supervisor (the
handler thread is killed mid-`_json`, after the status/headers, before or during the body). The
poll that got torn saw nothing, and every poll after it is a refused connection: exactly the CI
message, `None` after 30 s. u85 did not change this path (the 121-line diff touches the request
paths and watch_parent, not the load page) - it moved timings so the window, open since 58acba53f,
started landing on CI's runner; pre-u85 green was luck, not correctness.
Reproduced with `scratch/repro_race.py` (the test's own WRAPPER child, polled like the test): a
/health whose 260-byte body came back as `http.client.IncompleteRead(0 bytes read, 260 more
expected)` - the connection died mid-answer on a process that was ending because its own handler
had just fired the Event.

**The local whole-module failure (`Loading.test_health_of_a_failed_load` fails with
`'last_good' unexpectedly found`, passes alone) is a file leak: the repo's real
`ROOT/.saguaro-last-good.json`.** `LoadState.health()` calls `read_last_good()`, which reads
`ROOT / models.LAST_GOOD` - the one path the test did not take into a temp folder (LastGood patched
`SV.last_good_note_path`; Loading did not). `RealStart`'s children record every successful load at
that real path (main(): `write_last_good`) and only its tearDown/tearDownClass take the note back -
so any run that ends before them (CI step timeout kill, Ctrl+C, an error between) leaves a note
whose config still sits in a temp dir that was not cleaned either. The next module run then fails
this test. Reproduced exactly by planting such a note (fails before the fix, green after). In the
full-discover CI order this symptom hides: `test_load_crash.RealCrash.setUp/tearDown` *unlink*
NOTE/SWITCH before test_starting runs - which is also why CI only ever showed the torn-answer
failure.

Ports, env (`SAGUARO_SUPERVISOR`, `SAGUARO_RESTART_ON_UPDATE`), child-kill and NOTE save/restore
were checked and are already sound: `RealStart.start` pops both env vars from the child, kills its
procs in tearDown, and saves/restores the notes at class level; `LastGood`/`TakeOver` patch what
they touch. No module-level `serve/server.py` cache was found to cross a test boundary.

## The fix (99a76fbe8)

- **serve/server.py** - the failed-load page answers until it ends: `/health` writes the answer
  first and only then sets `failed_seen` (when the body it just sent says failed). If the write
  dies (client gone) the Event is not set and the supervisor's next poll gets a whole answer, up to
  the unchanged 60 s cap. No timeout was raised anywhere.
- **serve/test_starting.py** -
  - `Loading.setUp` patches `SV.last_good_note_path` into the test's own temp dir (as `LastGood`
    already did): the in-process failed health can no longer see a note the repo or an earlier run
    left behind.
  - `test_health_of_a_failed_load` waits (bounded, 2 s) for `failed_seen`, which the server thread
    now sets one instruction after the response - the assertion races nothing.
  - `RealStart.wait_health`'s failure message gains every child's exit code, so a child that died
    before binding (rc 2 = argparse, e.g. the ephemeral port `free_port()` probed was taken during
    the child's 1-3 s start) reads as that instead of a bare `None`.
- **serve/qfn_engine.py** untouched: the extractor was re-run and wrote it byte-identical (153
  definitions, `git status` clean) - the changed code is the shared server's, not the QFN closure.

## Tests run (all CPU-only, stdin from /dev/null)

| run | result |
|---|---|
| baseline `serve.test_starting` x4, `test_load_crash`+`test_starting`, full discover pre-fix | all OK (1360, skipped=16) - the races are timing-dependent, this box is slower to lose them than CI |
| repro: planted NOTE → `serve.test_starting.Loading` | FAIL `test_health_of_a_failed_load` exactly as the plan describes |
| repro: `scratch/repro_race.py` (broken child + SAGUARO_SUPERVISOR) | torn 503 observed (`IncompleteRead` mid-body), first hit ~1 in 38 attempts |
| post-fix `scratch/repro_race.py` x15, under 6-way CPU load | 0 torn |
| post-fix planted NOTE → `Loading` | OK |
| plan step 3, clean worktree `git worktree add scratch/ci HEAD`: `python -m unittest serve.test_starting` x10 one at a time | 10/10 OK (24 tests each), no `.saguaro-*.json` left in the worktree |
| plan step 3, same worktree: `python -m unittest discover -s serve -p "test_*.py" -t .` | OK - Ran 1360 tests, skipped=16 (identical to the pre-fix baseline) |

Worktree removed after verification (`git worktree remove scratch/ci`). Scratch logs:
`scratch/run*.log`, `scratch/verify10-1..10.log`, `scratch/discover-before.log`,
`scratch/discover-after.log`, `scratch/repro_race.py`.

## GPU work left to the manager

None was needed or run here (the change is CPU-only Python). Left alone as always: the QFN HIP
build + ctest parity on a card (`tools/qfn/build_hip.sh`, CI's `qfn-hip-compile` job), and any
card-level start/stop bench - the failed-load path changed here is exercised on cards whenever the
next card session starts a model under llama-swap; its visible behaviour is unchanged except that
a supervisor's polling /health can no longer be torn.

## Open questions

1. The ephemeral-port window (`free_port()` closes the probe socket; the child binds it 1-3 s
   later) cannot be closed from the test side; a theft now shows as `children: rc=2` in the failure
   instead of `None`. A real fix means the child binds port 0 and reports its port - a small
   protocol change, deliberately not made here.
2. `test_load_crash.RealCrash` unlinks the real NOTE/SWITCH in setUp/tearDown without saving -
   consistent with the leak it hides, and destructive to a developer's own `.saguaro-last-good.json`
   during a discover run. Worth converting to RealStart's save/restore style in a follow-up.
3. `test_dashboard` leaves `SAGUARO_MOCK_RELOAD_S` in the runner's env after its class (0.3, and
   1.5); harmless for the modules that run after it today, but it is a leak of the same kind.
