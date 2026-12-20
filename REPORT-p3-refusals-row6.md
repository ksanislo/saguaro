# p3-refusals-row6 - REPORT

**Base:** `int-14l` (`d9b0d8a21`, the integration-fix tip; it carries p3-pause-engine's hold -
`engines/qfn/src/program/pause_path.hpp` - and p3-delete-engine-refusals-2's rows 1/3/4). **Job:**
`PLAN-p3-refusals-row6.md` - the last memory finish words (`ram` / `vram`) become waits; the 1.4.0
exit is *no refusal path*. **Role:** coder. **CPU only** - no GPU, no engine run, no `nvidia-smi`,
no CUDA/HIP *test binary* (the builds are compiles; the engine is never started).

**Landed - two commits, named paths, plain messages, no attribution:**
- `e783e6715` - the engine: the four memory finish-word sites hold and retry; `tools/test_grow_or_wait.py`
  pins each site.
- `2fbbbdf29` - the driver: the stray `ram`/`vram` finish-word branches go with them.

The plan named three sites (generate.cpp YaRN move, `end_slots_vram`, the solo one-shot). Re-found on
this base, the grep post-condition ("no `ram`/`vram` finish word left in engines/qfn or serve") exposed a
**fourth**: the solo prompt read's `read_vram` end (`finish = ... read_vram ? "vram" : "cancel"`). It is
the same rule (CTX-1: a read that cannot get its memory waits, never fails), so it is converted here too -
leaving it would have failed the plan's own grep. The three named sites and the fourth are below.

## What changed (named paths, current line numbers)

The hold is the grow path's wait - p3-pause-engine's `kHold` branch (`pause_path.hpp:108-114`: "the wait
stands, retried at the next settle") - at the sites that had no settle to retry at: each says
`BWAIT <slot> memory` once (the server's heartbeats carry the reason, `serve/qfn_engine.py:720`
`PAUSE_LINES`), runs the give-way at the wait's pace (`grow_wait::kRetryMs`, 500 ms), logs a line, and
retries when the Broker frees room. A stop ends every hold as a `cancel` (Ken's rule: running answers
finish on stop); the driver's last resort stays D-053's `_leave_slot` bound, never these paths.

| # | Site | Was | Now |
|---|---|---|---|
| 1 | `slot_yarn`'s tail - `engines/qfn/src/program/generate.cpp:18718-18759` | `slot_end(b, "vram", true)` for a failed YaRN move and the `SAGUARO_TEST_YARN_REFUSE` hook | EVERY shape of `why` is memory (the rows, the move, the hook) -> the slot holds: `BWAIT <slot> memory` once, `device_fatal_if_sticky` before the wait, the give-way (`elastic_idle`) at the wait's pace, the move retries at the next settle (a failed move left the rows plain - `qsa_rope_move` answers false without moving them); the stop still ends it `cancel` |
| 2 | `end_slots_vram` -> `hold_slots_vram` - `generate.cpp:19489-19516`, call `:19897` | `slot_end(b, "vram", false)` for every slot in a group whose window found no VRAM on its stage | the group's slots HOLD (they stay active, state whole), `BWAIT <slot> memory` once each; the pump's staging loop sits a held slot's window out until the retry is due (`generate.cpp:19817-19825`), and the launched window clears the hold - the wait is served (`generate.cpp:19914-19922`). The stages before k already ran the window: the retry re-runs it (the `commit_deferred` at the caller landed what they held back) |
| 3 | the solo one-shot's reply grow - `generate.cpp:28351-28385` | `finish = vram ? "vram" : "ram"` when `solo_host_fit_r` refused | the reply holds: `BWAIT -1 memory` once, the give-way runs (`solo_host_fit_r`'s `ram_reclaim` + `park_tick`), the grow retries until the room is there; a stop ends it `cancel`. The P124e device-vs-host distinction stays a DIAGNOSTIC in the log line, never a finish word |
| 4 | the solo prompt read - `generate.cpp:28042-28095`, `read_vram` gone (`:27998-28001`, `:28273`) | `read_vram = true` -> `DONE ... vram` for the card's OOM and the coverage gate's refusal | the read holds: `BWAIT -1 memory` once per request, the segment retries - re-lent (`lend`) - until the room is there; a stop ends it `cancel`. The `read_vram` flag and its `vram` finish word are gone; the non-memory faults (nonfinite, unwell device, stuck GPU) keep their own ends |

The driver (`serve/qfn_engine.py`): the two branches that read those words are gone - the tail capture's
BDONE drop (`:2344-2346`) and the slot reader's held-read drop (`:2934-2939`). `#879`'s `nonfinite`
handling is unchanged; D-053's last resort (`_leave_slot`, `:3142`) is untouched - a finish word was never
that site.

**The grep post-condition holds.** No `slot_end(b, "vram"/"ram")`, no `finish = ... "vram"/"ram"`, no
`bdone_say(... "vram"/"ram")` remains in `engines/qfn` (grep rc 1). The engine's other `ram`/`vram` words
are not finish words: the `ple_io` option's `"ram"` mode (`generate.cpp:4091`), the checkpoint source's
`"ram"` label (`:25830`), and the driver's memory-figure dict keys (`info["vram"]`, `s["ram"]`) and the
BADM admission marker / D-053 last resort (`adm.get("why") in ("ram","solo")`, `why == "ram"` - the marker
`p3-delete-qe-refusals` retires, not this job).

## Rules checked

- **CTX-1** (a conversation that cannot fit is not a valid state; the request WAITS, never fails for
  memory): the rule all four sites now carry. Each memory shortfall is a hold-and-retry, never an end -
  the `ram`/`vram` finish words are gone from the engine, so no request is failed for memory on these
  paths any more. The wait is the grow path's `kHold` (p3-pause-engine's mechanism): `BWAIT memory` once,
  the retry at the next settle, the give-way at the wait's pace.
- **D-053** (a memory refusal is the LAST RESORT, raised only at `_leave_slot`'s bound where nothing could
  make the request viable): untouched and respected. The engine never refuses for memory on these paths -
  it waits. The driver's last resort (`serve/qfn_engine.py:3142`, `ROOM_IDLE_REFUSALS_MAX`, pinned by
  `serve/test_delete_qe_refusals.py`) is the one site that raises `EngineOutOfRam`/`EngineOutOfVram`, and
  it is reached only by an admission refusal (BADM), never by a finish word or these holds.
- **D-054** (a named error, never an abort - the loader/type and sampling rules): untouched. No site here
  adds an abort; the sticky-device case still says so through `device_fatal_if_sticky` (site 1 now checks
  it BEFORE the wait, so a poisoned card exits fatally rather than waiting on a dead context - the one
  behaviour addition, in the safe direction), and the read's non-memory faults keep their ERR/exit ends.
- **CTX-2** (`length` is max_context's alone): untouched - no site here ends a slot `length`, and the
  `length` verdicts (pm_verdict / fl_verdict) are not memory paths.

Nothing weakened: no test changed from answered to refused; the one obsolete pin (`test_grow_or_wait`'s
"the faults' end, kept") is repurposed to pin the deletion (grow-path F3's pattern) - it now asserts the
`vram` end's ABSENCE and the hold's presence. The staging-loop gate and the launch-clear are pinned
(`test_the_hold_paces_the_window_and_the_launch_serves_it`).

## Verification (CPU only; the run list one at a time; logs under scratch/)

The plan names "tests on gpu::fake / the pause path's existing harness for each site". The sites are
serve-loop/pipeline runtime paths in `main()` (no fake-engine or host-compile coverage exists for them -
the prior report's blocker), so each site's wiring is pinned by the harness that already pins these very
lambdas (`tools/test_grow_or_wait.py`), and the mechanism harnesses the holds ride on run green:

- `tools/test_grow_or_wait.py` - **12 OK** (the wiring harness: each site's hold, retry, `BWAIT` heartbeat,
  give-way, log line, and the staging gate / launch-clear; plus the grep post-condition pin
  `test_no_memory_finish_word_anywhere_in_the_engine`).
- `grow_wait_test` (the decision header's harness) - **all passed**.
- `pause_path_test` (the pause path's existing harness) - **86 checks passed**.
- `grow_path_test` (the grow/broker wait mechanism) - **49 checks passed**.
- `slot_fit_pair_test` (the **gpu::fake** harness) - **12 checks passed**.
- The four serve modules the driver change touches (not plan-named run modules; run per the int-14 review's
  I3 precedent - strengthening, directly exercise the changed driver): `serve.test_qfn_vram_finish` **5 OK**,
  `serve.test_vram_refusal` **5 OK**, `serve.test_delete_qe_refusals` **13 OK**,
  `serve.test_batch_admit_fallback` **14 OK**.

**The CUDA sm_75 build** (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, the brief's path):
configured `engines/qfn` standalone (`scratch/build-cuda`, Ninja, `SAGUARO_ENABLE_CUDA=ON`,
`CMAKE_CUDA_ARCHITECTURES=75`) and built the `strata` target - **the build completed and `saguaro-qfn`
linked, 0 errors / 0 FAILED across the whole build** (`scratch/cuda_build.log`; the executable is at
`scratch/build-cuda/saguaro-qfn`). `generate.cpp` (the only changed compiled file) compiled clean:
**0 errors, 0 warnings** (`scratch/gen_compile.err` empty). The engine is never run.

**The HIP syntax check** (the brief's command, `--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): **src/ 101 of 101, engines/qfn 82 of 82
HIP compiles clean for gfx1201**, 0 FAIL (`scratch/hip_check.log`). (The check compiles the tree's `.cu`
sources; `generate.cpp` is host C++ and is gated by the CUDA build above, which is clean.)

## Open questions (for the manager)

1. **The solo paths' heartbeat slot number.** Sites 3 and 4 run on the main context (no batch slot), so
   their hold says `BWAIT -1 memory`. The driver's `_pause_line` records it under key `-1` and the 10 s
   HTTP heartbeat carries it; on a `--batch` engine the pump routes `SLOT_LINES` to `slot_q[int(slot)]`,
   and `slot_q[-1]` is Python's last element - so the line can ride to the last batch slot's queue as a
   harmless heartbeat (it yields `None`) while being recorded under `-1`. The wire has no slot-less wait
   form (`wire/schema.toml:1196`). Either `-1` is acceptable as "the main context's wait", or the protocol
   needs a slot-less form - a manager call. (Noted in the code at `generate.cpp:28045`, `:28353`.)
2. **The read hold's structural case.** Site 4's retry re-lends the segment; a coverage-gate refusal whose
   loan is genuinely too short for the chunk holds until the elastic backing grows ahead of it (the read
   loop's per-chunk grow) or the client's deadline ends it - CTX-1's trade (wait, never fail). If a read
   that can NEVER fit should end with the numbers rather than wait for ever, that is a D-053 scope call for
   the read path (the admission path's bound is `_leave_slot`; the read path has no such bound today).
3. **The `SAGUARO_TEST_YARN_REFUSE` hook now holds.** Site 1's test hook (a lane slot simulated "no room
   for a read") used to end the slot `vram`; it now holds like any memory short. No behavioural test
   depends on it ending (only the name-only catalogs `tools/test_repeatable_switches.py:715`,
   `serve/env_switches.py:1853`, and the updated pin). Flagged so a future card test that sets the hook
   expects a hold, not an end.

## GPU work owed to the manager (never run here - the cards serve other work)

The four sites are serve-loop/pipeline runtime paths with no CPU-testable coverage (the prior report's
blocker, unchanged): the wiring is pinned and the mechanism harnesses are green, but each hold's *runtime*
behaviour needs a card (CB2):

- **Site 1 (YaRN move hold):** a slot whose YaRN move fails (or the test hook) holds with `BWAIT <slot>
  memory`, the move retries when the give-way frees the card, and the request is ANSWERED - never failed
  for memory. The sticky-device check exits fatally on a poisoned card rather than waiting on it.
- **Site 2 (window hold):** a window that finds no VRAM on its stage holds the group's slots (they stay
  active); the pump re-stages at the hold's pace (no busy-spin, no flooded `BWAIT`); the launched window
  clears the hold; a window that dies after stage 0 re-runs (the stages before k re-compute the same rows -
  idempotent). The request is answered, never failed `vram`.
- **Site 3 (solo reply hold):** the reply holds with `BWAIT -1 memory`, the grow retries, the request is
  answered; a stop ends it `cancel`.
- **Site 4 (solo read hold):** the read holds, retries the segment (re-lent), the request is answered; a
  stop ends it `cancel`.
- **The hold's pace and the launch-clear** under real memory pressure: the group sits windows out until the
  retry is due, the give-way frees room, the window re-runs and the hold clears - no stuck hold, no window
  that never re-runs, no flooded busy-spin (the three risks the prior report named).
- **The `BWAIT -1` heartbeat** reaches the driver as a heartbeat on a real solo request (open question 1).

## Process

No GPU, no engine run, no engine binary started, no `nvidia-smi`, no CUDA/HIP *test binary* (the builds are
compiles; `saguaro-qfn` is linked, never executed). The run list only - the plan-named harnesses
(`tools/test_grow_or_wait.py`, `grow_wait_test`, `pause_path_test`, `grow_path_test`, `slot_fit_pair_test`)
plus the four directly-affected serve modules (I3 precedent) - one at a time. Relative paths only;
worktree-contained; scratch under `scratch/` (the build dir, logs, and the compiled test binaries). No
`cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked. The two toolchain paths
the HIP check and the CUDA build need (`/data/llm/toolchains/...`, `/usr/local/cuda-13.1/bin/nvcc`) are the
brief's explicit, named commands - the only outside paths touched, never explored. Committed with named
paths, never `git add -A`; this REPORT is `git add -f` per the plan. No `Co-Authored-By` / `Claude-Session`
/ `Assisted-by` lines. No secrets; no outside-repo paths in the code diff.