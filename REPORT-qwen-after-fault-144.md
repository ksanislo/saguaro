# REPORT-qwen-after-fault-144 - Qwen goes on after a failed step on the model host

Base: saguaro/q1-int-144. Commits: `e79765cbe5` (step 2, the change), `5a7e56da0e` (step 3, the tests), and this
report's commit. Nothing pushed. No GPU touched: no engine, no GPU test binary, no nvidia-smi/rocm-smi load.

## Step 1 - the findings (file:line)

### What Model::recovers()/after_fault() is for

`include/saguaro/model/model.hpp:632-636`: "The device failed under a call, and its error stays. A family that can
go on lets go of every step and read under way, calls recover() (the memory seat's) with none of its threads at work,
and stands ready for new calls: the weights are there, what those calls wrote is not known. recovers(): it has this,
now." The default `recovers()` is false and the default `after_fault()` fails ("this family starts anew after a
fault") - a family without it ends the session on a sticky device fault.

Who has it: **Glimmer** - `models/glimmer/glm_model.cpp:2949` (`recovers()` = bound and no vision tower: "a tower's
encode may be on the card"), `:2951` `after_fault()` delegating to the Impl (`:2827-2838`: drops the read's threads
and the steps in its lanes; its drafter drafts again when the device was what failed it). **NemoChonk has none** -
`models/nemochonk/model/nc_model.hpp:142` carries only the base defaults; it is this branch's "family with none".
**Qwen lacked it too** - `models/qfn` had no `recovers()`/`after_fault()` before this change (the base defaults).

### What the loop does when a family has none

The gate is both sides: `runtime/sched/include/saguaro/sched/host_loop.hpp:387`
`keeps_undo() = m_.recovers() && mem_.recovers()`. `HostLoop::go_on()`
(`runtime/sched/src/host_loop.cpp:2138`) opens with `:2139 if (!keeps_undo() || !device_lost()) return false;` -
where the family does not recover, `after_fault()` (`:2152 m_.after_fault([this] { return mem_.recover(); })`) is
never reached, and the callers end the session: `:796 if (!go_on(what)) end_lost(what);` (and `:682`, `:972-973`,
`:1157-1160`, `:1195-1207` likewise). `end_lost()` (`:2194-2209`) prints
`[host] the device does not answer after a failed step (<what>) - the session ends`, fails every request under way
with "the device failed: ...", drains the queue and quits. A **non-sticky** failure never enters go_on at all:
`device_lost()` (`:2131-2136`, a small probe copy from the logits window) is false, so `:973` fails just that
request and the session goes on (D-054: "those requests end, the engine goes on").

The seat half of the gate: `runtime/mem/include/saguaro/mem/part_memory.hpp:63-64` default `recovers()`/`recover()`
false; `runtime/mem/src/part_memory_device.cpp:181-184` overrides them **only under `SAGUARO_GPU_METAL`**
(`recover()` = `strata::gpu::metal::recover()`, `engines/qfn/metal/src/gpu/runtime.cpp:870-886`;
`engines/qfn/metal/include/saguaro_qfn/gpu/metal.hpp:53`: "No other thread may use the GPU meanwhile"). The go-on
path is therefore reachable only where the seat recovers - Metal - which matches the engine's own answer on
CUDA/HIP below.

### What saguaro-qfn does after a failed read, draft or verify step, for the other chats

`engines/qfn/src/program/generate.cpp` - the reference. Two classes of failure:

* **A sticky device error poisons the context**: `device_fatal_if_sticky` (`:7379`, `:7658`, `:14038`) - the engine
  prints one FATAL line and exits non-zero, and the server starts the engine again, "every conversation is on disk"
  (`engines/qfn/include/saguaro_qfn/core/device_error.hpp:1-16`, the P125z mortar class: "Nothing in-process
  recovers a poisoned context"). Nothing in-process goes on over it on CUDA/HIP.
* **Everything else is per-chat**: the failed call's own windows are wrecked, never written back later -
  `models/qfn/qfn_step.cpp:457 StepPipe::wreck`: the steps under way end, the draft windows' deferred commits run
  (keep=1) so no pending fold writes back after the fact, and the seats are freed (StepPipe::finish's error path);
  refusals name the refused rows (`refuse_runs`, `models/qfn/qfn_faults.hpp:22`, called at `qfn_step.cpp:441-444`);
  non-finite logits end only their chat - "its chat ends, the others go on" (`qfn_step.cpp:407-413`); the drafter's
  chat drafts no more until its next prompt (`DraftFault`, `qfn_faults.hpp:32`; its seat goes idle, `idle_seat_of`,
  `:50`).

The answer QFN has for "who pays a failure" is thus: **the failed call's half-written state is dropped or restored
and never written back later; the other chats are untouched.** The host's go-on ports exactly that to the host
level - `go_on()` additionally puts every chat back to its last kept state and reads on from there
(`host_loop.cpp:2168-2189`: `store_.go_back`, `unslide`, `restart`) - and this change gives Qwen the model side of
that contract.

## Step 2 - the change (commit `e79765cbe5`)

What Qwen lacked: `Model::recovers()`/`after_fault()` (it had the base defaults, as NemoChonk does). What was
written, in the QFN way (port, invent nothing):

1. `models/qfn/qfn_host.hpp:94-103` - the engine-side contract: `HostEngine::recovers()` (default false) and
   `HostEngine::after_fault(recover)` (default refuses: "qfn: this engine starts anew after a fault"), with the
   contract comment.
2. `models/qfn/qfn_model.hpp:80-83` / `models/qfn/qfn_model.cpp:238-242` - `QfnModel::recovers()` = bound and the
   engine's; `after_fault()` delegates (unbound: refuses "qfn: after_fault: not bound").
3. `models/qfn/qfn_host_engine.cpp` - the engine's, `:279` `recovers()` = `loaded_` (set at the end of `load()`,
   `:119`; a loaded engine has the weights and can take work again - the picture reader is another process, its
   encode is not on these cards' context, so there is nothing to stand down, unlike Glimmer's in-process tower);
   `:280` `after_fault(recover)`:
   * `OnDevice(main_)` - the engine's card current, as every call does;
   * **the read under way is let go of first**: `cut_short()`, `finish()`, `read_beside(false)` - its thread is
     joined and what it half wrote is dropped, not settled (the host's store puts the conversation back to its last
     kept state via go_on's `go_back`, and nothing of the read stands pending to write over it). `recover()` allows
     no other thread on the card (`metal.hpp:53`), so the read's thread ends before it;
   * **a failed step needs nothing here**: the call that failed already wrecked its windows (`StepPipe::wreck` -
     the steps under way end, the draft windows' deferred commits run so no pending fold writes them back) and
     freed their seats; the drafter's rows of a failed step are those commits and the residuals the next window
     overwrites, and the chat drafts no more until its next prompt (`DraftFault`);
   * the adaptive tier, if on, stands still (`tier_->quiesce()`);
   * then `recover()` - the memory seat's - and the engine stands ready for new calls; if the device takes no work
     any more, `after_fault` refuses ("qfn: the device takes no work any more").
   * **The Metal comment the plan asked for** (step 2): on Metal the window keeps a copy for every seat - the conv
     history it turned for the step, each QSA layer's indexer tail and the pending fold:
     `engines/qfn/metal/src/engine/window.cpp`'s `ghist` (`:386`), `pend_fold` (`:389`) and `mtail_`/`mdead_`
     (`:583`) - those per-seat copies must be reset in `after_fault` too. That port is on another branch; this is
     the CUDA/HIP engine's, whose windows work in the seats' own sessions.

Decisions (the plan: nobody reads questions - decided, reasons here):

1. **The memory seat is not touched**: on CUDA/HIP the device seat's `recovers()` stays false
   (`part_memory_device.cpp:181-184`). Reason: on CUDA/HIP a sticky fault poisons the context and nothing
   in-process recovers it - the engine's own answer is the FATAL line, the non-zero exit and the server's restart
   (`device_error.hpp:9-13`); this branch has no CUDA/HIP runtime support for in-process recovery (no counterpart
   of `metal::recover`). The consequence, stated plainly: **on T4 and Radeon the host's gate stays false, a sticky
   fault still ends the session cleanly exactly as before this branch, and the new engine code is dormant there.**
   The change is what makes Qwen meet the contract where going on is reachable (Metal, with the seat and the
   window's per-seat copies on that branch), and brings the CUDA/HIP engine to the interface's parity.
2. **The engine's `after_fault` does not re-read or re-draft the failed chat itself**: the host's `go_on()` already
   puts every chat back to its last kept state and reads on (`host_loop.cpp:2168-2189`); the engine's job per the
   contract (`model.hpp:632-634`) is to let go of every step and read under way and to make `recover()` safe to
   call with none of its threads at work - "what those calls wrote is not known."

## Step 3 - the tests (commit `5a7e56da0e`)

The plan names the toy and the CPU seat; both were run, one at a time, and both were shown to fail without the
change.

### The CPU seat - `models/qfn/tests/qfn_engine_test.cpp`

The fake engine's window calls now record the working copies a failed call half writes (`Fake::log.pending` -
the stand-in for the conv history and the pending fold - and `Fake::log.half_written`, the indexer tail and the
drafter's rows) and can fail them on demand (`log.fail_window`); its `recovers()`/`after_fault()` overrides mirror
the real engine's (drop `pending` + `half_written`, answer `recover()`). The new section (`:400-508`) covers:

* `recovers()` delegation: the model does not recover where its engine does not, and recovers where it does;
* a read's window fails: the error reaches the Status, the read half wrote its copies, `after_fault` goes on (the
  engine's was called), the copies are dropped, the failed read wrote no token back;
* the memory seat refuses: `after_fault` refuses - and still drops what the failed call half wrote;
* a fault in a **verify** step (width 1) and in a **draft** step (width 2), **beside 1 and beside 4 other chats**
  (the 2x2 of rigs): the failed step half wrote every row's copies; `after_fault` drops them; **every chat - the
  faulted one and each beside it - goes on with its right text** (each decodes on and its row matches), and no
  token was written back by the failed step;
* a read's fault beside another chat: the other chat goes on with its right text, and the reading chat reads again
  from the start.

**Result: `qfn_engine_test: OK`** (`scratch/qfn_ok.out`). **Shown to fail without the change**: with
`QfnModel::recovers()`/`after_fault()` temporarily back at the pre-change base behavior, the run ends
`qfn_engine_test: 19 FAILED` (`scratch/qfn_nochg.out`; the failing checks are the new section's - the recovers
delegation, `after_fault`'s go-on and its refuse, the dropped half-written copies, and each rig's "goes on with
its right text"). Restored from the backup; re-run `qfn_engine_test: OK`; the tree is clean afterwards.

### The toy seat - `app/model_host/tests/host_loop_test.cpp`

`recover_beside_cases(device)` (`:751-787`, registered in `main()` at `:3824` after `recover_cases`): a fault in a
**read** or in a **step** (verify - no drafts - or a draft step, width 3), at positions 5 and 11, **beside 1 and
beside 4 other chats**, each rig judged against a no-fault reference run of the same chats: every chat's tokens
equal the reference's, every answer finishes "length", no error; and `got_over > 0` - the seat's recovery count -
proves the faults were met and got over. It runs on both seats (host and gpu::fake device).

**Result: `host_loop_test: OK`** (`scratch/hlt_final.out`, the full run's last line). **Shown to fail without the
change**: with the toy family's `recovers()` temporarily false and only `recover_beside_cases` run, the run ends
`host_loop_test: 34 failures` (`scratch/hlt_toy.out` - the last being `:786 got_over > 0`; the per-rig failures
name "beside N, a read/step fault at P, verify/draft"). Restored; the full run is OK.

The pre-existing recovery tests (`recover_cases`, `:535`, and the feature commit's "where nothing recovers" case)
are unchanged and pass in the full run.

## HIP / CUDA

**HIP** - the files the branch changed, `-fsyntax-only` through the tool's own configure: `scratch/hip_changed.py`
imports `tools/hip_syntax_check.py` (its static scan, `prepare()`, `run_configure()`, `entry_command()`) and runs
only the database entries of the changed files - the tool's full sweep of 668 files is stopped as the plan directs
(the integration runs it once). Result (`scratch/hip_changed.out`): the static scan is clean ("every engine library
that reaches <cuda_runtime.h> links the GPU runtime target"); the configure (`-DMAYA_ENABLE_HIP=ON
-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON`, `--rocm /data/llm/toolchains/rocm-7.1-syntax`,
`--ggml /data/llm/toolchains/llama.cpp-3cf03257`, `--arch gfx1201`) wrote 737 database entries;
`models/qfn/qfn_model.cpp` **OK** and `models/qfn/qfn_host_engine.cpp` **OK**. The two changed headers have no
entry of their own and are checked through those TUs: `qfn_host.hpp` via `qfn_host_engine.hpp:4` and
`qfn_model.cpp:7`; `qfn_model.hpp` via `qfn_model.cpp:4`.

**CUDA** - the setup's own configure line (`tools/build.py scratch/build-cuda --nvcc /usr/local/cuda-13.1/bin/nvcc
--print`: sm_75, `/usr/local/cuda-13.1/bin/nvcc`, `CUDAToolkit_ROOT=/usr/local/cuda-13.1`; the ggml dirs name
`/data/llm/toolchains/llama.cpp-3cf03257`, the setup's pin, because `third_party/llama.cpp` is not in the worktree
- `build_matrix.sh`'s `--llama-dir` role), then **only the touched targets**:
`cmake --build scratch/build-cuda --target saguaro_qfn_host qfn_model -j 6` - `saguaro_qfn_host` compiles
`models/qfn/qfn_host_engine.cpp` (`engines/qfn/CMakeLists.txt:1661`) and `qfn_model` compiles
`models/qfn/qfn_model.cpp` (`models/qfn/CMakeLists.txt:8`). Result: **both targets built, no error** -
`models/qfn/CMakeFiles/qfn_model.dir/qfn_model.cpp.o` and
`qfn/CMakeFiles/saguaro_qfn_host.dir/__/__/models/qfn/qfn_host_engine.cpp.o` compiled and `libqfn_model.a`,
`libsaguaro_qfn_host.a` linked (`scratch/build_cuda_touched.out`, 293 steps at `-j 6`). The log's only warnings
are pre-existing and not this branch's files (`-Wmissing-field-initializers` in
`engines/qfn/src/core/conversation_file.cpp:1553,1717`).

The tests, the toy family and this report have no HIP part; the branch changes no engine kernel and no CMake.

## GPU tests left to the manager (I ran none - no GPU)

This branch changes no GPU kernel; the changed files are host-side (`qfn_model.cpp` and `qfn_host_engine.cpp`,
compiled into `saguaro-model` through `qfn_model` + `saguaro_qfn_host`). What a card run must show, with the
gating fact stated first because it decides what the cards can and cannot prove here:

**On T4 and Radeon the go-on path stays gated off, by design.** `keeps_undo()` (`host_loop.hpp:387`) needs the seat
too, and the device seat's `recovers()` is compiled only for Metal (`part_memory_device.cpp:181-184`). On CUDA/HIP
a sticky fault poisons the context, nothing in-process recovers it, and the answer is the engine's one FATAL line,
its non-zero exit, and the server restarting the engine with every conversation on disk (`device_error.hpp:9-13`;
`serve/model_host.py:522` maps "the device failed:" to EngineDied and `:395`'s restart starts the next one). The
card test below verifies the branch did not change that, that the new code loads and serves on the real cards, and
- on the faulted run - that `QfnModel::recovers()` is met on the host's path without changing the outcome.

### The exact card test (an injected fault on one T4 and one Radeon)

From each machine's checkout of this branch. Stop the production server first (the card hold keeps production off
the cards; a production model already running holds VRAM the test copy's plan would refuse). Each machine's live
config is only read; the test copy gets its own port, session folder and engine log (the `lost_read.sh` pattern;
`tools/card_tests/cardrun.py` for the card hold).

**Part 1 - load, serve, and an in-band injected step fault (runnable now, no debug build).** The config must be the
one the model host serves (this branch's code is the host's: `SAGUARO_QFN_HOST=1` in the test copy's env, as
pause_pressure.py's decision 4 did - a config the host does not serve answers NOT TESTED there). The engine's own
test hooks give a failed step on a real card without a poisoned context: `SAGUARO_TEST_VERIFY_STALL=<N>`
(`engines/qfn/src/core/verify.cpp:568-573`: the N-th verify window's last-layer flag is withheld, so the bounded
window wait ends it) and `SAGUARO_TEST_HANDOFF_DROP=<N>` (`:581-585`: the N-th window's hand-off flag stays down).
Send 5 counting-task chats at once (known right answers, as `pause_pressure.py` judges them) with the stall armed
at the 3rd verify window. The plan names no card tool for this job (its step 3 is the toy and the CPU seat), so
the run is by hand on the `lost_read.sh` pattern - a test copy of the config with its own port, session folder,
engine log and no api_key, the card hold taken - and the manager may script it; the steps and the lines are the
test:

    # the test copy's engine line, the stall armed (the host passes its env to the in-process engine):
    SAGUARO_TEST_VERIFY_STALL=3 SAGUARO_QFN_HOST=1 /opt/llm/saguaro/.venv/bin/python \
        -m serve.server --config scratch/qaf-<machine>.json --port 8095
    # then the 5 chats at once (curl /v1/chat/completions, as lost_read.sh's ask()), max_tokens ~40:

1. The faulted request ends once, failed; the other chats' answers come out whole and right (the non-sticky path:
   `host_loop.cpp:973`'s `fail(r, err, false)` - the session goes on; D-054). This is the card-side shape of the
   CPU/toy tests' "the others go on".
2. The engine's stuck-verifier rule ends it on the "did not finish within 5 s" line (`verify.cpp:560-566`'s
   `released_note`; the server ends the engine on that line), the server restarts it (`model_host.py:395`), and
   the conversations reload from disk answering right - the failed step's half-written state was never written
   back (the store's checkpoint discipline).
3. The log holds **no** "[host] the device failed ... and takes work again" line: `keeps_undo()` is false on
   CUDA/HIP, so `go_on()` returns at `:2139` before `after_fault()`. But `keeps_undo()` evaluates
   `m_.recovers()` first (`host_loop.hpp:387`), so the new `QfnModel::recovers()` IS met on every failed call's
   path - a crash or a hang there is this branch's regression.

**one T4 (mangonel - 4x Tesla T4, CUDA; the 1M x16 config):** the test copy of
`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.json` above, on port 8095, with the card hold taken.

**one 9070 XT (mortar - 1x RX 9070 XT, HIP; docs/AMD_SAGUARO.md:14's config name):** the same with
`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl-hip.json`.

**Part 2 - the sticky fault (the plan's "injected fault"; the manager's injection).** There is no in-band hook for
a poisoned context (searched: the `SAGUARO_TEST_*` hooks - verify stall, handoff drop, `SAGUARO_TEST_COPY_FAIL_AT`
`conversation_copy.hpp:117-120`, `SAGUARO_TEST_CACHE_FAIL` `qfn_engine.cpp:6657-6665` - produce refusals, bounded
clean ends or malloc failures the engine retries, never a sticky 700-class error; the host's env knobs are config
only). The faithful injection is the P125z class (`device_error.hpp:3-8`: a kernel writing an unmapped address -
mortar's gfxhub page fault), i.e. a debug engine build carrying the one-line guarded unmapped write (env-gated,
e.g. the N-th step), or a real fault if one is reproduced. The run must show, on both cards:

* `[host] the device does not answer after a failed step (<what>) - the session ends` (`host_loop.cpp:2195`) -
  and **not** the go-on line (`:2189`): the seat does not recover on CUDA/HIP. If the go-on line ever appears on
  T4/Radeon, the seat's gate changed - investigate before trusting anything else.
* every request under way ends once, failed with "the device failed: ..." (`end_lost`, `:2194-2209`); the queue
  drains; nothing hangs; the engine prints its one FATAL line and exits non-zero.
* the server maps the failure to EngineDied (`model_host.py:522`) and the next request restarts the host (`:395`);
  after the restart the conversations answer right (the counting tasks' known answers) and the session folder is
  clean (the `lost_read.sh` non-empty-folder check applies to the restart too).

The go-on behavior itself - "after a fault of one chat every other chat goes on with right text" - is verified on
CPU here (`qfn_engine_test`, `host_loop_test`, above, both shown to fail without the change) and belongs on the
Metal card run with the branch that carries the seat's recovery and the window's per-seat copies.

## Open questions

1. Part 2's injection needs the manager's debug build (no in-band hook exists; decision above). If the integration
   would rather have a standing hook, the one-line guarded unmapped write belongs in engines/qfn (the reference's
   tree), not in models/qfn - a separate change.
2. Whether Qwen's Metal engine branch (the window's per-seat copies: `window.cpp`'s `ghist`, `pend_fold`,
   `mtail_`/`mdead_`) picks up this change's `Engine::after_fault` shape when it ports: the comment at
   `qfn_host_engine.cpp:292-295` names what must be reset there. The manager's call when that branch lands.
3. The device seat's `recovers()` staying false on CUDA/HIP is this branch's stated design (decision 1 above); if
   a future runtime grows an in-process recovery for CUDA/HIP, the seat override is the one line that would open
   the go-on path there - not this branch's to write.