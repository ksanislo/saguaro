# REPORT-cancel-test-145

`test_greedy_drafting_two_cancel_continue` no longer depends on timing. One commit (the fix + this
report). Base int-145-prep. CPU-only: no GPU test binary, no engine, no nvidia-smi/rocm-smi load.

## 1. Which wait is a race

The race is between the **host finishing the answer on its own** and the **driver's bstop reaching the
host**. The test sets `cancel` when it has collected 5 tokens, then asserts `e.last["finish"] == "cancel"`
(serve/test_model_host.py:194). The cancel request asks for `max_new=100000`, but the toy's context is
`kContext=1024`, so an uncancelled answer ends at the context's end with finish `"length"`
(host_loop.cpp:1837, `emit`: `fed.size()+1 >= max_cells` -> `finish(r, "length")`) - about 1006 tokens for
this request.

The host generates asynchronously and is never throttled by the driver: the whole ~1006-token answer fits
in the stdout pipe buffer, so the host can write every frame plus its `bdone "length"` while the Python
driver has only consumed a handful of tokens. The bstop is sent only after the driver thread resumes and
checks `cancel` (model_host.py:750). On a loaded machine that Python thread is preempted long enough for
the host to run to the context's end first; the driver then books the already-queued `bdone "length"`.
The outcome - `"cancel"` or `"length"` - is therefore a coin flip on machine load, not a property of the
cancel path.

Reproduced here before the fix: **5 of 30 runs failed under load** (this box also carries other worktrees'
builds), always `AssertionError: 'length' != 'cancel'` at line 194; 0 of 5 failed with the machine idle.
The failure is a test-design race, not a product fault: with the host ahead of the driver, `"length"` is
the correct finish.

## 2. The fix - the cancel lands at a known point

Per the plan's first option, **the toy engine waits at a fixed token until the cancel is in**. No sleep and
no longer answer; every assertion kept (cancel, continue, and the two chats' text).

- `app/model_host/tests/toy_family.hpp` - a `"hold"` pack and `kHoldAt = 200` (above every other request's
  token count in this test - its two chats reach ~91 - and below `kContext`).
- `app/model_host/tests/toy_family.cpp` - a pack carrying `"hold"` (the existing `slow_`/`join_`/`pic`
  pattern) makes `decode` hold a row once its state reaches `kHoldAt`: it returns `Status::wait` with
  `out.refused` naming the row, the host's memory-hold path (host_loop.cpp:2061-2066). Nothing runs, so the
  held step writes no logits.
- `serve/test_model_host.py` - this test's engine is started with `pack="toy-hold"` (one line; `engine()`
  already takes it through `**kw`). The hold bites only the cancel request: every other request here answers
  whole and stays far below 200 tokens.

Why this is deterministic: the held row cannot advance, so the answer can never reach the context's end on
its own - the test's cancel (set at the 5th token) is the only thing that ends it. The bstop, whenever the
driver gets around to sending it, is answered from the hold: `drain()` sets `r.cancel` (host_loop.cpp:651),
`end_cancelled` finishes the held row `"cancel"` (host_loop.cpp:599), and the driver books `bdone
"cancel"`. The wait ends exactly when the cancel arrives - not on a timer. (`HostLoop::cancel` notifies the
loop's cv, host_loop.cpp:268, so the held row is ended at once; even if it were not, the hold's 500 ms
retry re-runs `drain()`.) Verified live: the host logged `slot 0 waits at 201 tokens ... holds past 200`
then `slot 0 done (cancel): 184 tokens`, `finish='cancel'`, `got=5` - under this box's real load, i.e.
exactly the preemption the old test lost to. The 120 s stuck clock (grow_wait.hpp `kStuckMs`) can never
fire first: the cancel lands in milliseconds.

The toy is the test's own stand-in engine (app/model_host/tests/), the thing the plan names for this
option; **no production engine or server code changed** - host_loop.cpp, model_host.py and server.py are
untouched. The race was a test-design flake, not a real fault, so per the plan nothing in the engine or the
server needed to change.

## 3. The file's other cancel tests - same race?

Looked at each; **only `test_greedy_drafting_two_cancel_continue` had this race** (the real host running a
finite answer to its end before the bstop, with a `finish` assertion that catches it).

- `HostSlowReadTest.test_a_cancel_ends_the_read_and_the_wait_goes_on` - the "answer" is a 30 s read the
  wire stand-in holds open; only the cancel ends it early (`bdone "cancel"`), `"length"` only after the
  full 30 s. The cancel lands at ~0.6 s, so the margin is ~29 s. Not this race. **5/5 under load.**
- `HostPlaceWaitCancelTest.test_a_cancel_during_the_wait_stops_the_request` - the stand-in holds the
  waiting request `DROP_S=0.8 s` for its bstop, answering `[200,201]`/`"length"` only if the bstop is late.
  A related-but-milder dependency (the bstop must beat the stand-in's deadline; the driver checks `cancel`
  every `QUIET_S=0.5 s`, leaving ~0.3 s of margin), not the real-host-completes race, and it needs an
  unusually long preemption at one instant to bite. **8/8 under load.** Left as is - it is a fake-host
  timing knob, not the plan's race, and the plan's hold does not apply to a wire stand-in.
- `HostPlaceWaitCancelTest.test_a_close_at_the_moment_the_place_comes` and the two `close_*` cases -
  synchronised to the wait's heartbeat (`next(it)` then close), deterministic; closes, not cancels.
- The `test_turn_reuse` cancel+close case (serve/test_model_host.py:615) - the generator is driven by the
  test thread and closed before it can resume, so `_remember_turn` never sees an uncancelled answer; the
  assertion is on the Python-side ring. Deterministic.
- `HostStressTest` / `stress_round` (`cancel_mid`, `cancel_early`) - the house's own answer to mid-answer
  cancels against the real host: it asserts only that the answer is a **prefix** of the toy's, never a
  finish reason, so host-finish-vs-cancel cannot fail it. This is why the stress never went red on this
  race while the one test that does assert `finish` did.

**20 passes in a row, loaded:** 40 of 40 consecutive passes of
`test_greedy_drafting_two_cancel_continue` (two batches of 20) with the machine loaded - this box's other
worktrees' builds plus a few busy Python loops at nice 15 (`scratch/load.py`). Before the fix the same load
failed 5 of 30.

## Tests run and results (all CPU-only)

- Build: `saguaro-model-toy` (CPU, `-j6 nice`, the one target the change touches) - rc 0, no new warnings
  from the changed file.
- `serve.test_model_host` (the plan's module, one process): **76 tests, OK (30 skipped)**. The 30 skips are
  pre-existing and unrelated (fake-card / Glimmer-CPU / card runs not asked for; 6 server tests skip for no
  jinja2 in this Python). The cancel test ran and passed.
- `test_greedy_drafting_two_cancel_continue`: 6/6 idle; **40/40 consecutive under load** (two batches of
  20).
- Reproduction before the fix: 5/30 fail under load, `AssertionError: 'length' != 'cancel'`.
- Other cancel tests under load: place-wait cancel 8/8, slow-read cancel 5/5.
- `scratch/verify_hold.py`: the hold engages (`waits at 201 tokens` ... `done (cancel)`), `finish='cancel'`.

## HIP / CUDA

The change touches no GPU code, so there is no HIP part and no CUDA target to build:

- `toy_family.cpp` / `toy_family.hpp` - the toy family is CPU-only test code (host memory). It carries no
  GPU-specific code (no `__HIPCC__`/`__CUDA_ARCH__`/`hip*`/`cuda*`/`__global__`/`gfx`), and every TU that
  includes the header or links `saguaro_toy_family` is a CPU test binary under `app/model_host/tests/`
  (saguaro-model-toy, host_loop_test, host_stress_test, scheduler_replay_test, host_pictures_test,
  host_devices_test, host_place_test); none is a HIP or CUDA target. It compiled clean in the CPU build.
  **No HIP check needed** (per the brief: files with no HIP part need none - stated here), and the one-time
  `hip_syntax_check.py` configure / 668-file sweep was left to the integration as instructed.
- `serve/test_model_host.py` - a Python CPU test ("the model host end to end on CPU"). No HIP, no CUDA.
- CUDA: the change touches no CUDA target, so there is nothing to build with nvcc; nothing is deferred.

## GPU tests left to the manager

None owed by this change - it is CPU-only (a test fixture and a CPU test). No GPU test binary, engine, or
nvidia-smi/rocm-smi was run here. The manager's standing card runs (the full HIP sweep and the six earlier
branches' card runs) are untouched by this diff: no GPU source changed.

## Open questions / notes for the manager

- The toy's hold reuses the memory-hold path, so it logs a `bwait`/`"memory"` wait and sits under the 120 s
  stuck clock. That is the only park-without-ending a row the Model interface offers (a family cannot see a
  per-row cancel, and blocking `decode` would stall the loop and trip the watchdog), so it is the honest
  way to "wait until the cancel is in" without touching the engine. If a cleaner test-only park is ever
  wanted, the family would need a hold hook of its own - an engine change, out of scope here.
- `kHoldAt=200` is chosen against this test's request mix (two chats reach ~91). If this test grows a
  request that answers past 200 tokens without cancelling, the hold would bite it; the constant is named and
  commented for that reason.
- The place-wait cancel test's ~0.3 s bstop-deadline margin is a theoretical flake under extreme load. It
  is stable here (8/8) and is a fake-host knob, not the plan's race; raising `DROP_S` or synchronising the
  bstop would be a separate, optional tidy-up.

## Rules

- ref/RULES.md line 14 says REPORT-/PLAN-/REVIEW- files are never committed into the branch's tree, but the
  brief says to commit this report, and the standing pattern (REPORT-int-145-prep.md and REVIEW-RESULT.md are
  tracked at this tip; the int-145-prep review logged it as nit N1, "the house answer being the manager's
  merge dropping it") is that the coder commits it and the manager's merge drops it. Committed here per the
  brief; flagging the tension as those prior jobs disclosed. `tools/test_repo_tidy.py` will read red at this
  tip for the tracked report until the merge drops it - the same disclosed nit.
- One commit (the plan's "One commit"): the fix and this report together. Named-path `git add` only (never
  `git add -A`); scratch/ is gitignored and holds every log and helper script. No Co-Authored-By /
  Claude-Session / Assisted-by lines. Nothing pushed.