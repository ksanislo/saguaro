# REPORT-repin-off-batch - the 1.3.5 release blocker's fix: the expert RAM tier's take-back is off the batch thread

Base: `saguaro/q1-int-135f` (2044e885f, the rc tree).  The worktree branch `saguaro/q1-repin-off-batch` was
created at ec20e9978 (the merge-base) and was fast-forwarded to the plan's base 2044e885f before any work -
the branch had no commits of its own, and the plan's evidence (the stall gate's detector lines) and TODO 3
(the detector label) need the q1-gate-read-stall work that only exists on q1-int-135f.

Three commits, one per numbered step that changes code (step 1 is the confirmation, step 5 the check - neither
changes a file, so neither commits):

| commit | step | what |
|---|---|---|
| `ed00bea00` | 2 | the take-back moves to the tier's own background thread, in steps (the fix) |
| `fbfae2b13` | 3 | the stall detector names it: the ask is wrapped in a `"expert re-pin"` phase marker |
| `600526227` | 4 | `take_back_test` - the unit/CPU tests for the stepping and the lock holds |

## 1. The cause (the plan's TODO 1, confirmed from the code; line numbers at the base 2044e885f)

The gate's evidence (engine.log lines ~620-645, paul-run3): after a 90K read, the expert RAM tier "takes back
1.15 GiB (re-pins 587 hot experts from the files)" at 17:32:38.574 and the batch logs "stall 2676 ms: park
tick" at the same instant while slot 0 had an answer in progress (gate 2000 ms).  The chain, all in the qfn
engine:

- **The serve/batch thread** is `main()` (engines/qfn/src/program/generate.cpp:3113): the `--serve` loop reads
  the BGEN lines and drives `batch_step()`/`pump()` - the batch windows run there.  `park_tick` (the lambda at
  generate.cpp:21852) is called from that loop at generate.cpp:22456 (the `batch_on()` branch, right before
  `batch_step()`/`pump()`), :22489 (the idle-wait loop) and :26867 (the solo reply loop).
- **The re-pin ran on that thread.**  `park_tick`'s calm branch (generate.cpp:21984-21998) called
  `src.restore_resident(want, &kn)` at generate.cpp:21989 - synchronously, whole - and said the "takes back
  ... re-pins %lld hot experts" line at :21992.  The whole lambda is wrapped in the detector's
  `BatchStallPhase _stp(stall_watch, "park tick")` (generate.cpp:21853; the detector's policy is
  engines/qfn/include/strata/program/stall_watch.hpp, the watch/guard at generate.cpp:519-554), so the gap the
  re-pin cost was named "park tick".
- **What `restore_resident` did per round** (engines/qfn/src/core/expert_source.cpp:3768): for every trimmed
  expert, hottest first - `copy_from_files` (:3804, the file read: pread/memcpy of the expert's blob, outside
  `complement_mu_`), then under `complement_mu_` (:3805): the offset re-check, the offset flip
  (:3812, `atomic_ref` release store), the working-set re-lock (`lock_resident`/mlock, :3815-3822), the trim
  record drop; and at the round's tail the give-way's unregistered prefix re-registered
  (`re_register_prefix`, :3835 -> `cudaHostRegister` at :3732 under `complement_mu_` + `complement_gate_`).
  Paul's 587 experts / 1.15 GiB at SATA-class read speed is the 2676 ms - one synchronous block on the thread
  that runs the batch windows, so no window ran while slot 0 was answering.
- **Why it was allowed to:** unlike the give-way branch beside it (generate.cpp:22023-22024: `!conc_serving &&
  !in_prompt_read && !share_live && cy_held_n == 0 && !adm_active && !pipe_inflight()` - quiet engine only),
  the take-back branch had NO quiet-engine guard.  The comment on `restore_resident` claimed it ran "only ever
  ... while the engine is quiet (park_tick's calm path)" - but "calm" there means calm RAM, not a quiet engine:
  `park_tick` runs on the serve thread while slots decode (its call sites above).  That false claim is the bug's
  shape; the comment is corrected in the fix.

## 2. The fix (the plan's TODO 2)

The take-back moves to **FileExpertSource's own background thread** - "saguaro-repin", the source's own (the
plan's "or its own"): NOT the reader pool, because the reader pool (`io_workers_`, the fetch threads) is the
decode's read-ahead machinery and the drive's queue stays the decode's first (the same reasoning the existing
`saguaro-ram` promotion thread's comment carries).  The experts become resident as they land: each one's offset
is published (`atomic_ref` release store) when its bytes are in, and every expert the round has not reached is
still `kNoComplement` - its reads go to the files meanwhile (`blob()`'s existing fallback), so the round never
blocks a decode or a growing K/V (context wins over caches).

- **Pure policy** (engines/qfn/include/strata/core/ram_giveback_policy.hpp, the give-way/take-back's home):
  - `kRepinStepBytesDefault` / `repin_step_bytes` (:91-97): one step is at most **64 MiB**
    (`SAGUARO_REPIN_STEP_MIB`; unset/0/below/unparsable fall to the default, as `stall_warn_ms` does its bar's).
  - `take_back_round` (:105): the round driver - steps of at most one step's bytes, a step answering less than
    asked ends the round (the trims ran out, a place was re-homed, a guard refused), the stop flag ends it
    between steps.  Pure (no locks, no clock): the stepping is the policy, the bytes are the source's.
- **The source** (engines/qfn/include/strata/core/expert_source.hpp, src/core/expert_source.cpp):
  - `take_back_request(bytes)` (expert_source.cpp:3859): the serve tick's NON-BLOCKING ask - refused while a
    round runs (`take_back_busy`), after `close()`, or without a copy; the cancel flag clears with the ask.
    Spawns the worker once (the house pattern of `ram_stage`'s lazy thread).
  - `take_back_cancel()` (:3877): the give-way wins over the growth - a running round stops at its next expert.
  - `take_back_worker()` (:3884): the round via `take_back_round`, each step one `restore_resident` capped at
    the step; it says the tier's old "takes back ... re-pins ... hot experts" line when it lands (the tier's
    live bytes and the host's free RAM sampled on the worker's thread at the round's end).
  - `restore_resident` gains the per-expert `stop` check (:3801-3803): the cancel lands at the next expert, not
    the next step; the trims left are remembered for the round after it.  Its comment's false "while the engine
    is quiet" claim is corrected.
  - `take_back_stop()` (:3926): `close()` joins the worker (:1562) BEFORE the arena and the mapping go.
- **The serve loop** (engines/qfn/src/program/generate.cpp):
  - `park_tick`'s calm branch (:21989-21998) asks instead of re-pinning: `!src.take_back_busy()` gates the ask,
    `src.take_back_request(want)` (:21997) replaces the synchronous call, and the rate limit
    (`SAGUARO_EXPERT_TIER_TAKE_S`, `gb_last_take`) stays - stamped on the ask now.
  - The give-way branch cancels a round in flight before it trims (`src.take_back_cancel()`, :22027).
- **The lock-hold bound** (the plan's "no single step holds any lock the batch needs for more than ~50 ms"):
  the structure gives it - the file reads (the slow part) run OUTSIDE `complement_mu_` (as before), and the
  critical section inside it is one expert's bookkeeping (offset check/flip, one blob's mlock, the record drop)
  - unchanged per-expert code, now on the worker thread.  The stepping bounds each step's total work (64 MiB of
  reads, ~150 ms at Paul's drive speed, no lock held across it), and the cancel lands between steps AND per
  expert.  `take_back_test`'s threaded model pins the pattern against a batch-side lock holder (below).

## 3. The detector label (the plan's TODO 3)

`park_tick`'s take-back ask is wrapped in `BatchStallPhase _repin(stall_watch, "expert re-pin")`
(generate.cpp:21994).  With the round on the background thread, the only re-pin work left on the serve thread
is the ask itself (the policy arithmetic, the request, the thread spawn at most once): should it ever hold the
loop, the stall line says "expert re-pin" instead of "park tick" - the mislabel class the q1-gate-read-stall
round set out to fix.  The calm branch's other work (the pressure stage machine - inert when calm - and the
memory sampling - microseconds) cannot realistically hold the loop, so the inner marker cannot steal a line
from a real earlier holder, and the detector's one-line-per-stall latch keeps the first exit over the bar the
only one said.

## 4. The tests (the plan's TODO 4) - run CPU-only, one at a time, no GPU

**`take_back_test`** (the plan's named unit/CPU tests; engines/qfn/src/core/take_back_test.cpp, CMake target
beside `giveback_policy_test`, header-only, CPU) - 30 checks:

- **stepping**: the knob's parsing (unset/0/below/unparsable -> the 64 MiB default; "128" -> 128 MiB); the
  round driver - 300 of a 64-byte step lands as 64,64,64,64,44 (no step asks more than the step, the last asks
  the remainder); a short step ends the round; a zero step is asked once and lands nothing; want 0 / step 0
  never call the source; the cancel lands between steps and before the first step nothing is asked.
- **lock hold**: one threaded model of the round against the lock a batch window needs - the model of
  `restore_resident`'s per-expert pattern (the read outside the lock, the critical section inside it) with a
  batch-side thread (the model of a window's `ram_install`/`commit_flip`, which take the same lock) fighting
  it throughout the round: no critical section holds over the plan's ~50 ms bar, the batch-side thread never
  waits over that bar, and it gets the lock throughout the round (never locked out).

Results (all CPU-only, `CUDA_VISIBLE_DEVICES=` empty, `nice -n 19`, one at a time):

| run | result |
|---|---|
| `take_back_test` direct (g++ -std=c++20 -O2 -Wall -Wextra) | PASS (30 checks), rc 0 |
| `take_back_test` x5 repeated (flakiness check of the threaded part) | 5x PASS |
| `ctest -R "^take_back_test$"` at the built tree | Passed 0.05 sec |

**Builds** (building GPU code is allowed; nothing GPU-side was RUN): full engine build in
`scratch/build-repin` (CUDA 13.1, sm_75, `SAGUARO_NATIVE_EXPERTS=ON` against the pinned llama.cpp shallow-cloned
into the gitignored `third_party/llama.cpp`, parallel 16, nice 19): rc 0, `saguaro-qfn` 108,765,792 B built
never run; `expert_source.cpp.o` and `generate.cpp.o` (the step 3 state) compile clean - the only warnings in
the tree are the pre-existing ones (generate.cpp:18269's unused `w`, the conversation_file/layer nits, the
expert_source.hpp #611-D prefetch remarks), none in any edited range.  After the step 3 edit the engine relinks
clean and `take_back_test` passes again at the final tree.

**Built but NOT run** (not plan-named - the house discipline: only the plan's named modules run; listed for the
manager/CI): `file_expert_source_test` (the closest regression cover of the changed file - its default path is
CPU-only), `giveback_policy_test` (covers the changed policy header), `stall_watch_test`.

## 5. Every engine sharing this code (the plan's closing ask) - checked, nothing to change

The take-back code (`park_tick`'s branch, `FileExpertSource::restore_resident`, the give-way policy) exists in
the **qfn engine only**.  Verified: `relieve_ram`/`restore_resident`/`complement_trims`/`tier_take_back` appear
nowhere under `src/` or `include/` (the maya tree); **Ling** (src/ling - no expert_source use at all), **hy4**
(src/hy4), **ik2** (src/ik2), **mm3** (src/mm3) are their own engines (build/saguaro-hy4, saguaro-ik2,
saguaro-mm3, ...) with their own VRAM/elastic mechanisms and no file-backed RAM tier give-way/take-back; the
Metal engine (engines/qfn/metal) has none of it either.  The maya tree's `FileExpertSource` (include/maya/core)
is a different class without the P125y tier.  Within the qfn engine, all three `park_tick` call sites share the
one lambda - the single fix covers them all, and every model family the qfn engine serves (Qwen4,
Qwen3.8-Flash-Next) goes through it.  No change needed anywhere else.

## 6. What the manager re-runs (the GPU half - none of it was run here)

1. **The stall gate on Paul - the plan's ask**: `SLOTS=2 ./tools/card_tests/stall_gate.sh saguaro-qwen4.json`
   (with `SAGUARO_TEST_EXE` naming the candidate engine).  Expect: no "stall ... ms: park tick" line, the gate
   PASS; the tier's growth-back lines ("expert RAM tier takes back ... re-pins ...") now come from the
   "saguaro-repin" thread and say their line when the round LANDS.  (mortar `SLOTS=4` as the previous rounds
   carried.)
2. **The CUDA/HIP builds** (this build is CUDA 13.1 sm_75; Paul's P40 needs the sm_61/CUDA 12.x build the setup
   makes) and the **C++ unit modules under a tests-on build**: `take_back_test`, plus the three built-not-run
   above (`file_expert_source_test`, `giveback_policy_test`, `stall_watch_test`).
3. **The live behaviour on a card**: after a pressure storm trims the tier and RAM goes calm, watch the tier
   grow back in steps (the "takes back" line per round, ~64 MiB-sized work spread over rounds), a slot decoding
   throughout (no all-slot gap), and a growing K/V never waiting on a re-pin (the give-way cancels a round at
   its next expert - a "gives back" line during a round is the cancel working).
4. **The Windows build** (the new code is platform-neutral C++; `restore_resident` returns 0 on WIN32 as before
   and `has_trims()` is never true there, so no round is ever asked - the worker thread never spawns).

## 7. Files changed

- `engines/qfn/include/strata/core/ram_giveback_policy.hpp` - the step knob + the round driver (pure).
- `engines/qfn/include/strata/core/expert_source.hpp` - the take-back API, the worker's state, `restore_resident`'s stop parameter.
- `engines/qfn/src/core/expert_source.cpp` - the worker, the ask/cancel/busy/stop, `close()`'s join, `restore_resident`'s per-expert stop + the corrected comment.
- `engines/qfn/src/program/generate.cpp` - the calm branch asks instead of re-pinning; the give-way cancels; the "expert re-pin" phase marker.
- `engines/qfn/src/core/take_back_test.cpp` (new) + `engines/qfn/CMakeLists.txt` - the plan's tests.

## 8. Open questions / disclosures

1. **The round's tail is still unbounded under `complement_mu_`**: `re_register_prefix`'s `cudaHostRegister`
   (expert_source.cpp:3736 at this branch's HEAD; :3732 at the base) - rare (only after a give-way unpinned the prefix, `allow_unpin`) and on the worker
   thread now, but the driver's registration time is not bounded in userspace; a serve thread blocking on that
   lock would be named by whatever phase it was in, not "expert re-pin".  Pre-existing exposure (the same call
   ran under the lock before); splitting it out would touch the pin's safety contract - left as is, disclosed.
2. **The K/V-grow give-way path does not cancel a round**: `layer.cpp`'s `qsa_host_grow` -> `relieve_ram` (the
   pin-failure relief) leaves a running round to finish its step; only `park_tick`'s pressure branch cancels
   (within ~1 s).  The round's lock holds are short per expert, so the grow is never blocked - at worst a
   round's worth of drive/RAM is used until the cancel.  Left as is (the minimal change); extendable if the
   card run shows contention.
3. **The rate limit's stamp moved**: `gb_last_take` is stamped on the ASK, not on the landing (a round that
   landed 0 bytes - all places re-homed, a guard refused - is retried after `SAGUARO_EXPERT_TIER_TAKE_S`
   instead of the next tick).  Intentional; the round rate is unchanged for the rounds that land.
4. **The log line's free-RAM figure** is sampled at the round's END (on the worker) instead of at the request
   (the serve thread) - the line's shape is unchanged; a storm arriving mid-round makes the figure later than
   the old one.
5. **The nested "expert re-pin" marker** could in theory steal a line from a slow operation earlier in the same
   `park_tick` call - in the calm branch everything before it is inert (the pressure stage machine is
   pressure-driven) or microseconds (the sampling); unreachable in practice, disclosed for completeness.
6. **CHANGELOG.md untouched** - the plan did not ask for a line; the manager may want the 1.3.5 entry.
7. **Commit policy**: the plan says "never commit REPORT/PLAN files"; the task's instruction says to commit the
   REPORT.  The REPORT is committed past the shared `info/exclude` that names it (the house way -
   `git add -f`), the PLAN stays uncommitted, and the merge drops the report as the house merges do.
8. **The generated-file rule was moot**: this task is pure C++ (no `serve/qfn_engine.py` change); neither
   `engines/qfn/serve/server.py` nor `tools/saguaro/extract_qfn_engine.py` exists in this tree, so nothing was
   regenerated.
9. **`third_party/llama.cpp`**: a depth-1 clone at the pinned commit (3cf03257f2, the engine's own
   `third_party/ggml/VERSION.txt`), gitignored, used as `SAGUARO_GGML_DIR` for the verification build - the
   standard build fetches the same tree (the setup's getter); the worktree carries no other copy.
10. **`NATIVE_EXPERTS=OFF` is broken at link** in this tree (pre-existing, not touched): `expert_layout.cpp`
    references `q2_0_gguf_rows_multi_avx1*` unconditionally while `q2_avx1.cpp` compiles only with the option
    on - the verification build used the standard ON configuration.