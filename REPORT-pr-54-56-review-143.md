# REPORT pr-54-56-review-143 — three QFN speed-ups by StrikeDeader

Base: `saguaro/q1-merge-142c` (HEAD `f0959635ef` before the merges). CPU only, no GPU run.
All merges were `--no-ff`, author's commits kept as written. One conflict in each of
`docs/MODELS.md` / `docs/models/nemochonk.md` on the `pr-54` merge (the PR branches carry the 1.4.1
release docs, the base carries 142c's): kept the PR's picture-file wording and its measured speeds,
which supersede the base's "early speeds" text; `VERSION` moved `1.4.1-rc2` → `1.4.1` with the
release docs. `pr-55` and `pr-56` merged clean.

## Verdicts

| PR | Verdict | Why |
|---|---|---|
| #54 turn save waits 3 s | **TAKE WITH OUR FIXES** | The gate itself is sound (see below), but with no other idle work the serve loop blocked on the next line forever, so the deferred capture could be delayed indefinitely instead of 3 s. Fixed by polling the idle loop while a session dir with turn saves is on. |
| #55 picture tail through windows | **TAKE** (with our extraction) | The `max(j.at, j.turn_at)` scan, the `turn_at > at` / `n - turn_at <= kVerifyMaxT` bounds, and the `slot_rope_enabled()` condition are all correct in every path checked (CUDA `verify.cpp`, HIP via the same `verify.cpp`, Metal `window.cpp` all resolve lane rows through `SlotRope`). Extracted to a pure function and pinned off-card; no behavioural change except a defensive `at >= n` guard. |
| #56 spec_pipe round stops early | **TAKE WITH OUR FIXES** | `round_ends` and its `n - 1 - after` indexing are correct. `draft_need` was set on only one of the two `draft_launch` sites, so a previous short-mode round's `after` could leak into the mtp_pass fallback. Fixed by setting it there too (`after = 0`). |

## #54 review

- The tick is called from two sites only: the batch/pipe branch and the 1 s idle-wait branch
  (`engines/qfn/src/program/generate.cpp:24439`, `:24471` pre-fix). The idle-wait branch runs only
  when `vlen_pause::idle_waits(eidle_on, conversations.enabled(), give_on)` — all false on a
  low-RAM serve with `--conversation-cache-mib 0` / slots 0 and the give path off, while a
  `--session-dir` turn save is still on. Then `next_line` blocks indefinitely
  (`generate.cpp:14200`) and the capture, previously taken on the first tick after `slot_end`,
  is deferred until the next request or shutdown. **Fault, fixed**: `idle_polls()` now also
  polls when `sdir != nullptr && turn_save_on` (`generate.cpp:24465`), through the extracted
  `turn_save::rested_for` gate (`generate.cpp:23801`, `include/saguaro_qfn/program/turn_save_gate.hpp`).
- Within the 3 s: a stop is fine by default — the exit save (`generate.cpp:29286-29288`)
  calls `persist_slot(..., turn=true)` directly, bypassing the gate. With
  `SAGUARO_EXIT_SAVE=0` a stop inside the 3 s loses that turn (previously captured immediately);
  that switch's documented contract is "what is on disk is what the last turn left", and the
  gate narrows it — flagged as an open question, not changed (changing it would break the switch).
- A second chat taking the slot, a park, or a memory give-way are not lost: admission persists
  the old conversation synchronously (`generate.cpp:20998`), `park_tick` runs before
  `turn_tick` and parks write the conversation themselves. A failed capture retries via
  `h.retry` / `recapture_pause_s` after the rest, unchanged.
- `ended` is set in `slot_end` (`generate.cpp:17658`, pre-fix) for every ending, including
  `cancel` and `nonfinite`, so a cancelled answer is also deferred (harmless: `keep=false`
  clears `sl.ids`, which the tick skips; `keep=true` lane cancels keep a whole state).
  A request that never starts sets no `ended`, but the stale value is already in the past, so
  the gate passes — correct. `begin()`/`reset()` need not clear it for the same reason.
- The 120 s delay (`generate.cpp:19480`, `SessionDir::turn_save_delay`) is on the write queue,
  after the capture; deferring the capture 3 s only shifts the queue by 3 s.

## #55 review

- `j.at` is `j.resume >= 0` (`generate.cpp:21146`); `turn_at` is `admit_turn_cut`'s index in
  `(resume, n-1]` or `-1` (`include/saguaro_qfn/program/batch_read.hpp:132`), so
  `max(j.at, j.turn_at)` is always in `[0, n)` and the `std::find` is in bounds. A picture
  between `at` and `turn_at` is read by the prompt path (the windows only take `turn_at` on);
  a picture at or after `turn_at` fails `tail_text`. A picture after the turn checkpoint is
  therefore never windowed.
- Positions: lane rows are resolved per slot through `SlotRope` — `verify.cpp:5038-5041`
  (CUDA and HIP, one verifier for all stages) and `window.cpp:621-631` (Metal) — and
  `slot_rope_set` runs before `adm_seat` (`generate.cpp:21807-21825`). Text cells after a
  picture carry their three-part positions from `j.pos3`, including for a saved chat resumed
  past a picture. With `slot_rope_enabled()` off (no `--vision`, no `--batch`, or
  `picture_serial`, `generate.cpp:4373`) `tail_text` is false: prompt path, as before.
  The multi-admission path sets `slot_rope` to null but excludes `BGENI` (`generate.cpp:23110`),
  so it is text-only.
- Missed optimisation, not a fault: a picture chat whose resume is past the turn cut and
  whose text tail fits the fast lane still uses `read_end = n - 1` (the `at` form is text-only).
  The prompt path then reads only from `at`, so nothing is staged twice; the card test below
  can check whether extending it is worth it.

## #56 review

- `round_ends(n, after, most, sure, prob)` (`include/saguaro_qfn/program/window_plan.hpp:334`)
  is only consulted when `n > after`, so `prob(n - 1 - after)` is always in `[0, n)`, and the
  short-circuit keeps the accessor uncalled for `n <= after`. `after` is `spec_rows_lo - 1`
  (>= 1, clamped at `generate.cpp:5770`) only in short mode; `after = 0` makes it inert,
  so `spec_pipe`/`spec_pipe_adapt` off and `live > 1` rounds are unchanged.
- `core/mtp.cpp` including `program/window_plan.hpp` is pre-existing (line 9, for
  `drafter_end_cell`); the layer order is already sanctioned in this tree.
- **Fault, fixed**: `draft_need` was set only at the per-slot launch (`generate.cpp:18530`);
  the mtp_pass fallback launch (`generate.cpp:18581`) did not set it, so a previous
  short-mode round's `need_after_` could leak into a later round (in a multi-slot ungated
  round it could stop the round early). Every `draft_launch` is now preceded by a
  `draft_need` (`generate.cpp:18583`, `after = 0` there). The runner path (`mtp_pass.cpp`)
  does not use `draft_poll`, so `need_*` is irrelevant there.
- Threads: `draft_need` and `draft_poll` are both called only on the serve thread
  (`generate.cpp:18530`, `:18630`). `sure_` after an early stop is recomputed from
  `draft_prob` in `pm_collect` (`generate.cpp:18636`), so no stale `sure_drafts()` leaks.

## What changed (our commits on top)

- `e28f6f83a2` — #56: `draft_need` on the mtp_pass fallback; `round_ends` edge tests
  (`engines/qfn/tests/program/window_plan_test.cpp`).
- `bc458a7ff5` — #55: extracted `prompt_tail_read_end` to `batch_read.hpp` (with the
  `at >= n` guard), used at `generate.cpp:21213`; tests in `batch_read_test.cpp`.
- `f097ed207b` — #54: new `turn_save_gate.hpp` (`rested_for`, `idle_polls`), wired into
  `turn_tick` and the idle branch; new `turn_save_gate_test` (+ CMake registration).

## Tests run (CPU only, one module at a time)

Build: standalone `cmake -S engines/qfn -B scratch/qfn-cpu -DSAGUARO_BUILD_TESTS=ON
-DSAGUARO_ENABLE_CUDA=OFF -DSAGUARO_ENABLE_HIP=OFF`, `-j6`.

| Test | Result |
|---|---|
| `window_plan_test` (ctest, incl. new edge checks) | pass |
| `batch_read_test` (ctest, incl. new `prompt_tail_read_end` checks) | pass |
| `turn_save_gate_test` (ctest, new) | pass |
| `vlen_pause_test` (ctest, idle_waits neighbours) | pass |
| `fast_lane_test` (ctest, lane neighbours) | pass |
| #56 revert check: `round_ends` removed from `window_plan.hpp` → `window_plan_test` fails to build (`'round_ends' was not declared`); restored → pass | as expected |

CUDA (compile only, no run): top-level configure `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
-DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_QFN=ON` (ggml from the fetched pin under
`scratch/build-cpu/_deps`), `cmake --build scratch/build-cuda --target strata -j4` (resumed
across timeouts) — **built clean**, including `generate.cpp.o` and `mtp.cpp.o`.

HIP: `tools/hip_syntax_check.py` configured once (rocm-7.1-syntax, gfx1201, 676 entries;
full sweep stopped — integration runs it once), then `-fsyntax-only` through
`compile_commands.json` on the two changed TUs only: `engines/qfn/src/core/mtp.cpp` rc 0,
`engines/qfn/src/program/generate.cpp` rc 0. Changed headers (`window_plan.hpp`, `mtp.hpp`,
`batch_read.hpp`, `turn_save_gate.hpp`) have no HIP entry of their own; both TUs above
include them. The GPU-runtime link scan reported no bad libraries. No GPU was run.

## Card tests owed (manager)

- **#54** — 2× P40 (or any), Qwen4-35B UD-Q6_K, 4 slots, `--session-dir`, `spec_pipe` on.
  (a) Ten short agent turns sent 1 s apart after each answer: no first-token pause > 0.3 s,
  and after 4 idle seconds each turn's file has the full prompt (kill the engine 10 s after
  the last turn, restart, first request reuses >= 99% of tokens). (b) Same with
  `--conversation-cache-mib 0 --conversation-cache-slots 0` and the give path off
  (`SAGUARO_ELASTIC_SLOTS_GIVE=0`): the save must still land within ~5 s of the answer
  (this is our fix's case). (c) Stop the engine 1 s after an answer with default
  `SAGUARO_EXIT_SAVE`: the turn is on disk after restart; with `SAGUARO_EXIT_SAVE=0`
  it is not (documented behaviour, confirm only).
- **#55** — 2× P40, picture chat ~127K tokens, 8 pictures, turns of ~580 text tokens after
  the last picture, `slot_rope` on (default with `--vision --batch`): answers about earlier
  pictures all correct (8/8 as in the PR), first-token time <= before, K/V stagings per
  turn down from 6 to 4. Repeat on RX 9070 XT (HIP) and M2 Max (Metal), one layer split
  22/18, and with `SAGUARO_PICTURE_SERIAL` (slot_rope off): output identical, no speed claim.
  Saved-chat variant: park a picture chat, resume it, answer about a picture read before
  the resume.
- **#56** — 2× P40, `spec_pipe` on, `spec_pipe_adapt 0.8`, a low-accuracy conversation
  (short mode): drafting ms/round down vs base, tokens identical to base on three
  deterministic texts, and `spec_acc` crossing the adapt threshold mid-run (normal-mode
  rounds must not inherit the short-mode stop — watch for draft counts dropping below
  `mtp_alone + spec_rows_lo`). Repeat with `SAGUARO_MTP_DRAFT_PASSES=1` to exercise the
  fallback launch fixed here.

## Open questions

1. `SAGUARO_EXIT_SAVE=0` + stop within 3 s loses the last turn (see #54). Accept, or make
   the exit path capture regardless of that switch? Left as documented behaviour.
2. Should the #55 `at` form extend to picture chats (resume past the turn cut, text tail
   fitting the fast lane)? Safe by the same scan, unmeasured.
3. The PR branches also carry the 1.4.1 release docs/VERSION bump on a 142c base; whether
   `VERSION` should stay `1.4.1` while 142c work is unreleased is for the manager.
