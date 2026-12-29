# REPORT-place-wait-cancel-144: a client that leaves while its request waits for a place leaves nothing behind

Verdict: done. All three plan steps carried on commits; serve/test_model_host.py green with the toy built
here on CPU. No card run of any kind (no engine, no nvidia-smi/rocm-smi): the card sightings are the
manager's, listed below.

## What changed

**Step 1 (L2) - serve/model_host.py's place wait (the wait is now :645-719).** The request is sent at the
intake before the wait, and the wait yields a heartbeat each QUIET_S - so a driver that closes the
generator there left the sent request running: read and answered into a queue nobody reads (bounded by
max_new; the queue is replaced at the slot's next placement), and the chat's record carried an answer the
client never saw. A cancel was not looked at in the wait either. Now, in the wait loop:

- `cancel.is_set()` ends the heartbeats (`left`), and the request stops at its place through the main
  loop's own first turn - the main loop's `if cancel.is_set() and not stopped: self._stop(slot, q)`
  (serve/model_host.py:741-746), the same `_stop` path as everywhere else.
- The heartbeat's `yield None` is wrapped: a `GeneratorExit` there (`closed`) is caught, the wait runs to
  the place **without yielding again** (a closing generator yields nothing), and then the request is
  stopped through the same `self._stop(slot, q)` and the slot's queue is drained to its bdone
  ("STOP + drain to this slice's DONE", the file header's rule, model_host.py:9) - so nothing of it is
  left for the handle's next request. A refusal (`ok` false) or a bad handle placed nothing: there is no
  request to stop. A host that dies or whose pipe closes during the wait ends cleanly (`_stop_host` on
  the dead path) and the closing generator returns without raising into the departing caller.

The host drops a request that has no place yet at once: a bstop answered from the host's queue ends it
unread with bdone "cancel" (runtime/sched/src/host_loop.cpp:559-566, the queued-cancel branch - the
request is erased from `queue_`, never admitted, its conversation record untouched), and ends one already
reading at its next piece (:1035, :1155-1179). From the driver's side the stop is necessarily right after
the place: the wire's bstop names the slot (engine_client.py:318-324) and the slot is the host's to
choose at intake (host_loop.hpp:129-131, D-003), announced only by the bplace the wait is waiting for -
so "at once where the host can drop a request that has no place yet" is the host's queued-cancel branch,
reached by the bstop the driver sends the moment the place arrives. The slot is free again and the
conversation's record stands as before the request (a cancelled request is never remembered:
`_remember_turn` skips on `cancel.is_set()`, model_host.py:587, and a dropped request wrote nothing).

**The QFN reference, quoted as the plan asks.** serve/qfn_engine.py's own wait for its turn checks the
cancel every round and simply never sends what has no place yet - `_take_control`,
"if cancel.is_set():\n    return False" (serve/qfn_engine.py:2987-2988), and the room wait's
"if cancel.is_set():\n    return" (:3227-3228); the caller then ends the request without a slot
(:3142-3144, `ok = yield from self._take_control(...)` / `if not ok: return`). model_host.py cannot do
that from the other side - its bgen is sent before the wait - so it ends the same way at the place:
the close/cancel is caught, the wait runs to the place, and the request stops there through the main
loop's `_stop`. The comment at the catch site quotes this.

**Step 2 - serve/test_model_host.py: HostPlaceWaitCancelTest (four tests) + PLACE_WAIT_FAKE_HOST.**
The wire stand-in follows HostSlowReadTest's pattern (a fake host script over serve/wire, CPU only):
its first request's read beats (brp) for BLOCK_S - the sign of life the wait reads - while later requests
wait for their place; a placed request is held the way the host's queue holds one and a bstop for it
drops it unread (bdone "cancel", the chat's record standing), otherwise it is read and answered with a
reused count computed from the record. Every event goes to a mark file, which is what makes "the close at
the very moment the place comes" deterministic: the test waits for the stand-in's "placed 1" mark, then
closes while the generator waits at its heartbeat. The tests:

1. `test_a_close_during_the_wait_stops_the_request_and_leaves_nothing_behind` - close during the wait;
   the stand-in drops the request unread; the next request of the same chat reads only its own new tokens
   (reused 0).
2. `test_a_cancel_during_the_wait_stops_the_request` - cancel during the wait; the request ends with
   finish "cancel" and no tokens; the next request of the same chat reads only its own new tokens.
3. `test_a_close_at_the_moment_the_place_comes` - the close lands after the bplace and while the
   generator waits at its heartbeat; same drops, same next-request check.
4. `test_two_waiting_and_the_first_leaves` - two requests wait behind the read (the second at the
   intake - the wait holds `_intake` from the send to the place, model_host.py:630, so a second request
   cannot be sent before the first is placed); the first one's client leaves and its request is dropped
   unread; the second is still placed and answered whole, and the first one's chat's record stands.

The close-during-the-wait test was checked against the pre-fix code: it FAILS there (the stand-in answers
the request into the unread queue - "answered 1", and the record carries its tokens), passes with the fix.

**Step 3 - the two comments.**

- L1, models/ds4/ds4_runtime.hpp:43-47: the reads_yield comment reworded to the code as it is
  (ds4_runtime.cpp:465-473): the host's own ordering (reads_yield) is the fix this family takes; the
  engine's set_yield sees the stop flag alone (wired at bind, ds4_runtime.cpp:233); wiring ReadCtx::yield
  in was left out on purpose because the engine's yield can report fed()=0 when the flag is seen before
  the first chunk (no Ling ReadFeed "blk > 0" guard, src/ling/ling_host_seam.hpp:51) and the host reads a
  stopped call with done 0 and no parts as a cancel (host_loop.cpp:1170 area); the engine's first-chunk
  guard is the follow-up. Comment only.
- N1, serve/server.py:101-106: the comment above FAMILY_PICTURES dropped the ds4 half of the stale
  sentence (the table two lines below already carries `"ds4": ds4_pictures`); hy4 stays out until its
  module lands. Comment only.

## Files changed

- serve/model_host.py (step 1)
- serve/test_model_host.py (step 2)
- models/ds4/ds4_runtime.hpp, serve/server.py (step 3, comments only)

## Tests run and their results

The plan names the toy tests (MODEL_HOST_TEST_TOY); the module is serve/test_model_host.py, run once,
one module:

- `saguaro-model-toy` built here, CPU only: `cmake -B scratch/build-cpu -G Ninja -DMAYA_BUILD_TESTS=ON
  -DCMAKE_BUILD_TYPE=Release` then `nice -n 10 cmake --build scratch/build-cpu --target saguaro-model-toy
  -j 6`, rc 0.
- `MODEL_HOST_TEST_TOY=$PWD/scratch/build-cpu/saguaro-model-toy /opt/llm/saguaro/.venv/bin/python -m
  unittest serve.test_model_host` - **Ran 76 tests, OK (skipped=24)**. The 24 skips are the other runs'
  gates, unrelated to this change: 14 fake-card (MODEL_HOST_TEST_FAKE/_FAKE_PACK/_NC_RUN), 8 CPU Glimmer
  (MODEL_HOST_TEST_GLM_*), 2 card (MODEL_HOST_TEST_BIN/_NC_PACK/_NC_RUN). All 52 that ran pass, including
  the four new ones, HostSlowReadTest's two (the wait itself, unregressed), HostEngineTest's toy runs
  (the wait's normal path against the real host loop), and the seeded stress.
- The venv python was used because the system python3 has no jinja2 (the server half's skip reason);
  with it, the remaining skips are only the card/fake-card/Glimmer gates above.
- `python3 -m py_compile serve/model_host.py serve/server.py` - OK.

A note on the toy: the plan's scenarios need a place wait that lasts (a read under way while a second
request waits) and a hold on a placed request - the real toy's reads are instant, so the four new tests
drive the wire stand-in exactly as host-slow-read-144's HostSlowReadTest does, and the toy binary runs
the rest of the module (its HostEngineTest half exercises the changed wait's normal path against the
real host loop). No test file or folder is left in /tmp: every test's folder is a `tempfile.mkdtemp()`
under the system temp with an `addCleanup(shutil.rmtree)`, as the file's existing tests do.

## HIP and CUDA

- HIP: the branch's only C++ change is a comment in models/ds4/ds4_runtime.hpp. The header rides
  models/ds4/ds4_runtime.cpp and models/ds4/register.cpp; both were run through their exact
  compile_commands.json commands with -fsyntax-only at gfx1201 - **rc 0, no output** (register.cpp has
  two entries, both rc 0). The one-time configure ran with
  `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 --build-dir scratch/hip-syntax`
  (757-entry database written to scratch/hip-syntax/configure/compile_commands.json); its full sweep was
  stopped the moment the database was ready (the process group terminated, no orphan compiles left -
  `ps -o pid,pgid,comm -g` on it is empty). serve/model_host.py, serve/test_model_host.py and
  serve/server.py are Python: no HIP part, said, not deferred. The integration runs the 668-file sweep
  and the full builds once, as RULES says.
- CUDA: no target touched - no .cu file changed, and no changed file is included by one (the changed
  header is included by two .cpp TUs only). There is no CUDA build to run; said, not deferred.

## GPU tests left to the manager (none run here; no card, no engine, no nvidia-smi/rocm-smi)

1. The fix's card sighting, the host-slow-read case it closes (REPORT-int-review3-144's open question 2,
   its item 1): DS4 on a slow drive, a wide prompt reading for minutes, a second request arriving
   mid-read, and its client leaving during the wait - the request must be dropped unread (the host's log
   shows the cancel, no read of it), the chat's next request must read only its own new tokens, the slot
   free again, no -9, no 140 GB reload. And the same with a cancel during the wait.
2. Two chats and a leave under load: the two-waiting case on a real pair (two T4) with the late prompt
   behind a 6K read (REPORT-host-late-prompt-144's card test's shape), the first leaver's request gone
   unread, the second's tokens identical to an alone run.

## Open questions

1. The intake lock (`_intake`, model_host.py:630) holds from a request's send to its place, so a second
   waiting request waits at the intake, not in the wait - "two waiting" in the strict sense (two bgens
   on the wire at once) cannot happen from one engine today. The fix covers both shapes (the second's
   send simply follows the first's cleanup); whether the intake should release at the send instead is a
   protocol question for the manager, not owed here.
2. The close-during-wait cleanup holds `_intake` while it waits out the place and drains (bounded by
   DRAIN_S, 60 s, but in practice one host step - the bstop's bdone follows at the host's next drain).
   Same reasoning: the lock must not release before the place or a later bplace would answer out of
   step (the F14 comment, model_host.py:693-694). Said, not changed.

## Rules and brief followed

ref/RULES.md 1.4.1 + 12-28: no card run, no model start; only the targets the change touches built
(saguaro-model-toy, -j 6, nice -n 10); the HIP check scoped to the changed header's two TUs through the
one-time configure, the full sweep stopped at once; no new SAGUARO_* setting (so no env_reads_allow /
SETTINGS.md line - checked: `git diff` adds none); the report committed by the plan's naming with
named-path `git add -f` past the shared git-dir exclude (the 12-28 report-commit tension, known and
manager-routed as at 57d969bf67 and int-review3); no Co-Authored-By / Claude-Session / Assisted-by
lines; no git add -A; nothing pushed; commit per numbered step. Worktree-contained: relative paths only,
scratch/ for every log and build (scratch/build-cpu, scratch/hip-syntax, scratch/*.log), the brief's own
toolchain paths and the sanctioned /opt/llm/saguaro/.venv/bin/python excepted; no cd, no git stash, no
pkill -f/pgrep -f (the stopped sweep's process group was terminated by its own PID); no sub-agents; the
plan-named test module run once, one at a time; no GPU command of any kind. No REQUIRED step was
blocked, so no BLOCKED.md.