# REPORT-host-slow-read-144: a long read call is not a dead engine

Base: saguaro/q1-int-144 (HEAD 6d02e6e96a). CPU only: no card, no model start, no GPU binary run.
Plan: PLAN-host-slow-read-144.md. ref/RULES.md binds.

The card sighting: DeepSeek (ds4) on the model host, model files on a slow disk - one `prefill()` call ran
over five minutes.  The client left; the cancel had no effect while the call ran; the NEXT request waited for
its place, then "the model host did not place the request in time (its pipe closed)", the server ended the
engine (exit -9) and loaded 140 GB again.  Two faults, the plan's two steps.

## Step 1 - serve/: a waiting request is not a dead engine's victim  (COMMITTED 2ba72b7b1f)

`serve/model_host.py`'s `ModelHostEngine.generate` waited for the `bplace` answer at a fixed `PLACE_S` (120 s)
and then ended the host - quit, SIGTERM, SIGKILL (the card's -9), reload - however alive it was.  The host
places a request at its intake, on the thread that drives the reads (runtime/sched/src/host_loop.cpp:532
`ev_.placed`, inside `drain()` at the top of `step()`), so a request that arrives while another's prompt read
runs waits for its place while the host is busy, not dead.

The wait now keeps going while the host shows a sign of life, and says so to the client's stream with a
heartbeat each `QUIET_S`; only a host with no sign of life at all for `PLACE_S` is ended, ended cleanly as F14
asks (quit, exit save, then SIGTERM, then SIGKILL).  The signs, in the order the plan names them:

  * the sign that already exists - progress events: the reader stamps `client.last_heard` on every frame
    (serve/engine_client.py:260), so a read under way beating (`brp`, the wire-3 progress event; the RHB beat's
    wire-3 sibling) is a sign of life.  `client.last_heard` advancing while the place is awaited = alive.
  * the host sending none during a long `prefill()` call - a single blocking read emits no `brp` until it
    returns - is covered by the process's own work: `ModelHostEngine._activity` / `_worked` (the port of
    StrataEngine's `_stall_check` / `engine_frozen`, serve/server.py:2348 / :1708) read the host process's CPU
    seconds and disk bytes (psutil); a slow drive's read moves the disk counter, so the host is "silent but
    working" and is never ended.  This is the plan's "add one from its watch thread" answered on the serve side
    (no C++/GPU change): the drive's read is the sign the frame stream cannot carry.  StrataEngine's line drivers
    already had this rule (serve/qfn_engine.py:313-343 `ENGINE_STALL_S` / `engine_frozen` / `gpu_busy`;
    serve/server.py:1652-1710) - the wire-3 model host was the one place missing it.

Files: `serve/model_host.py` (the wait, `_activity`, `_worked`, `ACT_EVERY_S`), `serve/test_model_host.py`
(`HostSlowReadTest` + its wire-3 stand-in).

## Step 2 - a cancel during a call: the stop flag between blocks  (NO CODE CHANGE; verified)

The contract (include/saguaro/model/model.hpp:662-665): the host hands a family its stop flag once
(`set_stop_flag`); a family whose `prefill()` works in pieces checks it between pieces and ends early with
`Status::stopped` + `done`; one-piece families ignore it and end at the call's end.  The host sets it
(runtime/sched/src/host_loop.cpp:170 `m_.set_stop_flag(&stop_)`), and a cancel of the reading chat sets
`stop_`/`yield_` (host_loop.cpp:261-269), so a multi-block read ends at its next block.

Per family - does `prefill()`/its read look at the stop flag between blocks?

| family | checks between blocks | where |
|---|---|---|
| ds4 | YES | `models/ds4/ds4_runtime.cpp:390` `set_stop_flag`; `bind` wires `engine.set_yield` to the stop flag (:212); `prefill` reports `fed()`/`stopped` (:271-274) - the engine's `feed()` ends between blocks |
| ling | YES | `models/ling/ling_host.cu:501` `set_stop_flag` -> `engine_->host_stop`; `:248` `host_yield(ctx.yield)`; `src/ling/ling_host_seam.hpp:45` `ReadFeed` checks stop/yield between blocks, used on both read paths (`src/ling/ling_model.cu:6073` multi-GPU pipe, `:6200-6205` single-GPU block loop); `reads_yield` true (`ling_host.cu:448`) |
| qfn | YES | `models/qfn/qfn_model.cpp:214` `set_stop_flag` -> engine; `reads_yield` true (`qfn_model.hpp:43`); QFN's ReadPath (the reference) |
| glimmer | YES | `models/glimmer/glm_model.cpp:3031` `set_stop_flag`; `do_prefill`'s sub-block loop checks it between walks (`:2881-2884`, `Status{true,"",true,t0+m}`) |
| mm3 | YES | `models/mm3/mm3_runtime.cpp:240` `set_stop_flag`; checked between blocks (`:266-268`, `:643-645`) |
| nemochonk | YES | `models/nemochonk/model/nc_model.hpp:208` `set_stop_flag`; checked between read passes (`nc_model.cpp:2621`) |
| ik2 | YES | `models/ik2/ik2_model.hpp:53` `set_stop_flag`; `run()`'s row batches pass `stop` and report `done` (`ik2_model.cpp:204`, `:155-164`) |
| hy4 | YES (per chunk) | `models/hy4/hy4_family.cpp:54` `set_stop_flag`; `run_row` looks at it before the engine call - "between the read's chunks" (`hy4_run.hpp:16-17,25`) |
| glm | NO place | no `set_stop_flag` override; `prefill`/`read_begin` are one engine call (`glm_model.cpp:378/453` `prefill_run`), the engine takes no stop flag - a one-piece family at the model-host seat, ends at the call's end.  Its engine is the Metal/GPU `maya_engine` (models/glm/CMakeLists.txt:14), out of this CPU job's scope; wiring a stop into it is a card-engine change, not named by the plan |
| fake | n/a | test stubs (`models/ds4/register.cpp:19`, `models/ling/register.cpp:12` refuse) |

The plan's named fix seat - Ling's `ReadFeed` - is already in the base (f10f999f12 "a stop ends a read at one
block on every card", an ancestor of HEAD) and fully wired (stop, yield, and a progress beat: `ling_host.cu:249`
hands `ctx.read_to` to the engine, so Ling's read emits `brp` while it runs - the step-1 sign exists for it).
Every multi-block family already checks the stop flag; glm has no place at this seat.  So step 2 is the
enumeration: nothing to fix here, and no C++ file changed.

## Tests run (CPU only, one module, the plan's toy-model module)

`serve/test_model_host.py` (the `host_e2e_py` module; `MODEL_HOST_TEST_TOY=scratch/build/saguaro-model-toy`,
built here CPU-only with `cmake -DMAYA_BUILD_TESTS=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF
-DMAYA_ENABLE_METAL=OFF`, target `saguaro-model-toy`, `nice -n 10 -j6`):

  * the whole module: **Ran 70 tests ... OK (skipped=24)** in 29.5 s (the 24 skips are the card/model-bound
    classes - `HostFakeCardsTest`, `HostGlimmerCardsTest`, `HostNemoChonkTest` need a built family engine or a
    pack).  No regression from the step-1 change.
  * `HostSlowReadTest` (new, the plan's "slow read + a second request + a cancel; no restart, both end right",
    on a wire-3 stand-in whose first request's read beats `brp` while a second waits for its place):
    `test_a_wait_outlives_a_slow_read` and `test_a_cancel_ends_the_read_and_the_wait_goes_on` - **2 tests OK**.
    The wait outlives the read (PLACE_S 0.4 s, read 1.5 s), a cancel ends the read at its next beat and the
    waiting request is then answered whole, and `e.proc.poll()` stays None throughout - no restart, no reload.
  * **Fail-before proven**: with `serve/model_host.py` reverted to HEAD, `test_a_wait_outlives_a_slow_read`
    FAILS - "the host ended under a waiting request", returncode -6 (the old fixed wait ended the live host).
  * `HostEngineTest.test_placement_timeout_stops_cleanly` still **ok**: a host that shows no sign of life is
    still ended, and ended cleanly (quit, exit 0, exit save kept) - F14 preserved.  `HostEngineTest` (17) ok.

Why a stand-in and not the toy binary for this one: the toy's reads are fast and its scheduler returns to the
loop between chunks (host_loop.cpp `step()` -> `drain()` places the next request), so a waiting request is
placed within one chunk and the toy cannot hold a place wait open past `PLACE_S` while alive - the single
long blocking `prefill()` the card saw.  The stand-in emits the same `brp` progress events a real host's read
emits (the sign that already exists), which is what the fix keys on.  The toy binary still drives the module's
other 68 tests (no regression).  The cancel-between-blocks half (step 2) is the families' own code, checked by
the enumeration above and by the C++ `host_loop_test`/toy `read_begin` stop path (read-join-144), not by a
Python test.

## HIP / CUDA

No C++ file changed in this job - only `serve/model_host.py` and `serve/test_model_host.py` (Python).  There is
no changed target to build and no file with a HIP or CUDA part, so no `-fsyntax-only` HIP check and no CUDA
build were run; nothing is deferred.  (The toy host binary was built CPU-only here to run the module; it is the
test vehicle, not a changed target.)

## GPU / card tests left to the manager (none run here)

  1. The card sighting reproduced end to end: ds4 (DeepSeek) on the model host with the pack on a slow drive -
     a wide prompt whose `prefill()` runs for minutes, a second request arriving mid-read, and a cancel during
     the read.  Must show: the second request's place wait survives (no "did not place the request in time", no
     exit -9, no 140 GB reload), the read ends at its next block on the cancel (ds4's `feed()` stop check), and
     both requests end right with the engine never restarted.  This is the one place the serve-side `_worked`
     disk-CPU sign must be confirmed against a real GPU read (see open questions).
  2. The family host modules on a card build, one at a time, if they need the real engine: `serve.test_ds4_host`,
     `serve.test_ling_host`, `serve.test_glm_host`, `serve.test_hy4_host`, `serve.test_ik2_host`,
     `serve.test_mm3_host`, `serve.test_qfn_host` - reads and cancels against real family engines.
  3. The C++ `host_loop_test` / `host_stress_test` (CPU over gpu::fake, but run under the card build's ctest) -
     the toy `read_begin` stop-between-parts path and the cancel-at-any-moment stress.

## Open questions

  * `_worked` reads the host process's CPU and disk (psutil), the port of StrataEngine's `engine_frozen`.  It
    does NOT carry StrataEngine's third sign, `gpu_busy` (NVML; serve/server.py:1364, :2370, wired for
    StrataEngine at :5868).  A prefill that is pure GPU compute with the host process's CPU and disk near idle
    could still read as frozen.  The card sighting is a slow DRIVE (disk IO moves, so `_worked` catches it), and
    ds4's read streams experts (disk/RAM), but a card run on a fully VRAM-resident model should confirm; if a
    pure-GPU read is ever ended, wire a `gpu_busy` callback into `ModelHostEngine` as StrataEngine has.
  * `PLACE_S` (120 s) is now also "how long the host may show no sign of life and stay ended".  A chunked read
    whose `brp` beats can gap more than 120 s (worse than the 5-24 s seen on T4s, ref/test_read_rate_beats.py)
    would still be ended between beats; the process-activity sign covers a drive read, but a family that neither
    beats nor moves the host's CPU/disk in that window is at the mercy of the threshold.  Left at 120 s (the
    old value); raising it, or adding the beat from the host's watch thread the plan mentions, is the follow-up
    if a card shows a gap that long.
  * glm has no stop-flag seat at the model-host level (one engine call per chunk).  A cancel mid-`prefill_run`
    waits for the call.  Wiring one needs the Metal/GPU engine; not named by the plan, left as noted.

## Constraints honoured

Stayed in the worktree (relative paths only; the one absolute path is the brief's own
/opt/llm/saguaro/.venv/bin/python for Python).  No GPU: no card run, no engine start, no nvidia-smi, no CUDA/HIP
test binary - the toy host was built CPU-only and the module run on CPU.  No sub-agents.  Only the plan's
toy-model test module run, one at a time.  Temp/build under scratch/.  No cd, no git stash, no pkill -f/pgrep -f.
Committed per step (step 1: 2ba72b7b1f, named-path add, never `git add -A`); step 2 changed no file, so it has
no code commit.  No Co-Authored-By / Claude-Session / Assisted-by lines.  Nothing pushed.  This REPORT matches
the repo's local exclude (ref/RULES.md 12-28) and the plan names it a deliverable, so it is committed with -f
(the repo's convention, 6e8585dc5d / 4d8b2df43b).