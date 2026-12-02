# M2 - MiniMax-M3.1: saved conversations without KV streaming and with several conversations

Coder report, 2026-12-02. Branch `saguaro/q1-m2-mm3-saves` off 9637c63de (1.2.7-dev).
Plan: ./PLAN-m2-mm3-saves.md. The map: ref/REPORT-a2-parity-127.md section 2, MiniMax row
(saves only with `--kv-streaming` and one conversation at a time; `src/mm3/mm3_main.cpp:392/794/1269`).

## What changed

**Step 0 — 9170db947**: ref/REPORT-a2-parity-127.md re-extracted from this repo's git history
at ea56ad97d (the plan's source path is off-limits from this worktree), added with `-f`. No code.

**Step 1 — 441d8b6d6**: `src/mm3/mm3_state_gate.hpp` - one host-testable header, no CUDA:
- `state_ok_rule(tp, drafter)` - the whole rule now: saving asks only for neither `--tp` nor a
  loaded DSpark drafter; the cache layout is not asked at all.
- `state_refusal_note(tp, drafter)` - the words a refusal says, so a `SAGUARO_MM3_SLOT_DIR`
  that is ignored says why in the log instead of going silent.
- `StateRows` / `state_layer_bytes` / `state_file_bytes` - one byte rule shared by the `.bin`,
  the park image and `kv_row_all()` (K codes, K scales, V codes, V scales, index keys).
- `tests/mm3_state_gate_test.cpp` + a ctest entry in CMakeLists.txt beside `hy4_plan_test`
  (the CPU block; m1-mm3-pause adds its test beside `ds4_marks_test` a few lines away).

**Step 2 — 990513daf**: `src/mm3/mm3_model.cu` (+ `.hpp` decls) - the resident layout saves:
- `Model::state_ok()` (mm3_model.cu:4981) rides on the step-1 rule; no ring is asked.
- `Model::state_refusal()` (:4988) for the notes.
- `rows_io_dev()` (:5009): the same file rows against a device cache array, 4096 positions a
  chunk (:5008) through a grown-once `Impl::kv_scratch` - a 262K conversation is never held
  whole in host RAM by the save (the streamed layout's host copy already lives there; the
  resident one deliberately does not).
- `state_save` / `state_load` pick per layer: `l.kvh.ring > 0` takes the host streaming copy
  exactly as before (unchanged bytes, old files keep working), else the bound conversation's
  VRAM rows (`l.kc`/`l.vc` BF16, `l.kvq.ks/vs` scales). A resident load fills caches + index
  keys, `ctx_ensure`s the bound sequence's room, and skips the ring fill (`if (l.kvh.ring <= 0)
  continue`). `state_id()` was NOT touched: it says nothing about the layout, so a file written
  under one layout restores under the other and old `.meta` files still match.
- The park path (S7, off the serve thread): `park_begin` plans device rows behind a new
  `ParkPlan::dev_rows` (:5237); `park_capture` enqueues them with `cudaMemcpyAsync` on the
  park's own stream behind the already-recorded gate event (:5324 onward), the index-key copy
  and the per-device done events exactly as before - the rule the QFN fault taught (no host
  buffer freed or reused while a queued copy may still write it) is unchanged, and the other
  conversations' decode never waits.
- `--parallel` needed nothing else: `bind(s)` already points `Layer::kc/vc/kvq` at sequence s's
  arrays, and `serve_multi` already calls `slots.save/load/await_cache` per sequence with the
  bind first (:1616-1631) and saves every idle conversation at QUIT (:1779-1787) - before this
  those calls only worked when `SAGUARO_MM3_PAR_STREAM=1` had made the rings; now both layouts.

**Step 3 — b27f8d2b6**: `src/mm3/mm3_main.cpp` (SlotStore header comment; both gates at :794 and
:1269 answer a refusal with `m.state_refusal()`), docs/DIVERGENCE.md item 6 (the "ignored without
KV streaming or with several conversations" sentence is gone; the park pool's clamp text corrected
to the [512 MiB, 32 GiB] the code has had since the 8 GB park lesson), and a CHANGELOG line under
1.2.8 (unreleased).
**READY words**: mm3's READY already carries `keepread` on both shapes (mm3_main.cpp:817 solo,
:1279 multi) - the plan's "keep/park words in READY" needed no change there; keep/park talk is in
the engine's notes (folder opened, pool sized, "parking a conversation of N tokens: background").
The PAUSE wiring was left untouched on purpose (see overlap below).

## What did NOT change
- The streamed layout's file format and code path, byte for byte; old saved conversations stay
  readable, and both layouts read each other's files (`state_id()` unchanged).
- `serve/server.py`, `saguaro.py`, `serve/qfn_engine.py`, `src/mm3/mm3_slots.hpp`,
  `mm3_park.hpp`, `mm3_meta.hpp`: not touched.
- The two refusals kept on purpose: `--tp` (the caches live in mm3_tp.cu's body, which carries
  no state_save) and a loaded DSpark drafter (a file covers the target's caches alone; a restored
  conversation would leave the drafter drafting against some other conversation's rows). `mm3_state_gate_test` pins both texts.

## Tests run (no GPU, nothing outside the worktree)
- `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Isrc/mm3 tests/mm3_state_gate_test.cpp` + run: **ok** (twice, step 1 and after step 2).
- Same g++ line for the neighbours that guard the plumbing this rides on:
  `tests/mm3_slots_test.cpp` **ok**, `tests/mm3_park_test.cpp` (-pthread) **ok**.
- The whole tools suite, the CI way: `python -m unittest discover -s tools -p "test_*.py"`
  (/opt/llm/saguaro/.venv/bin/python): **1668 tests, 1 failure, 84 skipped**. The one failure
  is this worktree session's own environment (empty `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`
  in `os.environ`; `test_maya_metal.test_server_environment_for_metal` asserts they are absent) -
  run with those unset: **OK**. Baseline skips unchanged (84, as in the recent reports).
- `python tools/check_hip_compat.py`: **ok** (every CUDA name used by the HIP build mapped -
  the park copies already used `cudaMemcpyAsync`, no new API entered).
- Serve suite: no serve/ file was touched, so no serve test applies. The ctest entry follows the
  neighbouring CPU entries line-for-line; the engine itself cannot be compiled here (no CUDA/HIP
  toolchain in this worktree) - the card list below is for the manager.

## Lines m1-mm3-pause and this plan both sit beside (merge care)
Both branches edit `src/mm3/mm3_main.cpp` inside the same two functions, within sight of each
other, without editing the same lines:
- solo gate + notes at :794-798 and the READY printf at :817; multi gate at :1269-1273 and the
  READY printf at :1279. m1's branch (8a9667adf, 244d5b919, a721b27d7) rewrites those READY
  printf lines (it adds `pause`); this branch edited ~15 lines above each. Expect a textual
  conflict in those hunks at merge; the resolutions are independent.
- m1 also edits the Lines stdin reader (~:235-271), `sweep()`/`admit()`/`forget()` and the STOP
  wiring in serve_multi; this branch touched none of that (only the SlotStore open/refusal notes,
  the header comment and the refusal call sites).
- CMakeLists.txt: this plan's test entry is beside `hy4_plan_test` (~:266), m1's beside
  `ds4_marks_test` (~:248) - adjacent, trivially mergeable.

## Manager: card tests owed (no GPU here)
1. CUDA and HIP builds of `maya-mm3` (this branch compiles a .cu that was not compiled anywhere here); `ctest -R 'mm3_state_gate_test|mm3_slots_test|mm3_park_test'`.
2. Solo resident: `--kv-streaming off` + `SAGUARO_MM3_SLOT_DIR`: a 100K+ conversation, QUIT,
   restart - the log says "folder ...: N saved conversation(s)", the next request's `PP` reads
   only the tail, the greedy answer after the restore is identical to the cold read. Same with
   streaming on (regression).
3. Cross-layout: a conversation saved resident, restored after a start with `--kv-streaming on`
   (and back). The `.bin` bytes must be interchangeable - that is the claim this whole change rests on.
4. `--parallel 2` resident (no PAR_STREAM): two chats interleaved, QUIT, restart, both continue
   from their own files; the QUIT save line parks every idle conversation; a park's copy must
   never stall the other conversation's decode (watch tok/s during a park, as S7's test did).
5. Refusals: start with `--tp` and with a drafter pack and set the slot dir: each must print its
   mm3_state_gate.hpp note and touch no files.
6. Park pool: the "parking a conversation ... background" note and `SAGUARO_MM3_PARK_MB` clamp
   unchanged for a >4 GB conversation on a roomy host (the 32 GiB top).

## Open questions for the manager
- `saguaro.py` writes `SAGUARO_MM3_SLOT_DIR` for no mm3 config (only DS4's, saguaro.py:7202/7548),
  so the engine's new reach is opt-in by hand today; enabling it in the mm3 configs is a one-line
  setup change this plan deliberately did not make.
- The drafter gate: files cover the target's caches alone, so saves stay refused while a DSpark
  drafter is loaded (as before - but now with a stated reason). If the goal is saves WITH drafting,
  the drafter's own caches must join the file format (a format change the plan forbade here).
- Nothing in the server needs a new READY word for this: mm3 already says `keepread`; m1's `pause`
  line will land beside it.
