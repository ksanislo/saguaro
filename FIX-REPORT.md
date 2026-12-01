# MP4 (Metal P1+P2, round 3) review-fixes — the findings of REVIEW-RESULT.md, worked one per commit

Branch `saguaro/q1-mp4-metal-parallel-p1p2`, on top of the round-3 review commit `1614793f7`.
Every finding: what was changed (or why not), and how it was checked here (no Mac, no GPU, per the plan).
Round 1's report (F1..F6) is unchanged in history at `176538227`, round 2's at `eeac70f0d`; this file now covers round 3.

## F-1 (high, Metal runtime) — a batch slot's PLE read ran on a session with no PLE table — FIXED (`f11058d16`)

What changed:
- `engines/qfn/metal/src/engine/window.cpp` (`Window::init_slots`) — beside the registration it already does
  (`conv_[ci]->ss = x; slot_ss_.push_back(x); register_owner(...)`), a new slot's session is now given the
  window's shared PLE read side: `if (ss_ != nullptr && ss_->ple.ready()) { x->ple.table = ss_->ple.table;
  x->ple.consts = ss_->ple.consts; }`.

Why this is the whole fix: `run()`'s PLE block (the MP4 P1 move to `cur_->ss`) reads exactly three things from
the session — `ple_prev` (per conversation: the session has its own), `ple.consts` and `ple.table->gather_batch`
(shared host code: now wired). The gather lands in the window's own `emb_`, and hist/scratch/emb never go
through a session in the Metal window, so nothing else of the `PleRun` moves. This mirrors the review's
suggested form and the slot-admit wiring it pointed at (`generate.cpp:18062`'s `s0.ple = ss.ple`, which
rebinds only the per-session pointers on top of the same table/consts), and it is what CUDA's staging already
does by construction: it reads the STAGE session's table/consts for all rows and takes only `ple_prev` from
each slot (`verify.cpp:4251-4262`). Repeat inits skip the wiring with the slot's existing `conv_of_slot_`
entry — the session keeps what it was given. The gate matches `ple_on_`'s own term (`window.cpp:696`); with
PLE off nothing reads the two fields either way.

Checked here: `window.cpp` cannot be compiled in this worktree (no Metal-C++ headers — the standing list), so
this is the review's own method for that file: a reading fix, and the added statement is two member
assignments from the always-live main-session `PleRun` (`ss_` is set at `Window::init`, which the `init_slots`
guard already implies has run). **The regression test is Ken's GPU run**: the two-curl check at `--parallel 2`
— a segfault at the first `BT 1` says F-1 is not in; the review's "Ken's two-curl check is then also the
regression test for this finding" stands as the acceptance criterion.

## F-2 (low, latent, Metal) — the Metal batch step never wrote `last_rows_` — FIXED, with its nit (`245e76539`)

What changed:
- `engines/qfn/src/core/verify.cpp` (`Verifier::run_slot_rows`, the Metal arm) — the success path now writes
  `for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_pos_b_[t] = pos[t]; }` beside the `last_batch_`
  / `last_t_` it already set — CUDA's staging's own shape (`verify.cpp:4285,4288`).

This covers the F-2-adjacent nit in the same line: `last_pos_b_` was stale on Metal for the same reason, and
the review said the same one-line habit covers it. `last_tokens_` was left alone deliberately: every reader of
it (`verify.cpp:3802,5153,5375`) sits on the solo/pipelined paths that the Mac window runs through its own
code, and the batch-path reader (`verify.cpp:4526`) is past the `return` of the Metal arm of
`commit_slot_prefixes` — filling it on the batch step would have been bookkeeping no Metal path reads.
With F-2's line the maps that DO read their arrays on Metal — `commit_slots`' `keep[]` (counted off the init-
zeros before: every row into slot 0), `note_never_rang`, and the 20 s watchdog's `bwindow_note` — are true
before anyone leans on them.

Checked here: `verify.cpp` syntax-compiles clean in BOTH views after the commit (`g++ -std=c++20
-fsyntax-only`; Metal through `metal_compat` with `-DSAGUARO_GPU_METAL=1`, CUDA against the real
`cuda_runtime.h` with `-DSTRATA_VERSION` as CMake sets it; logs under `scratch/fix3/`). The write lives inside
the `#if defined(SAGUARO_GPU_METAL)` arm, so the CUDA view preprocesses it away — off Metal nothing moves.
`S ≤ mac_slot_cap = 4 < 8 = last_rows_`'s extent (verify.hpp:441) by the gate the round-3 review re-derived.

## Nit — the shim's `cudaGetErrorName` said `cudaErrorUnknown` for 704 — FIXED (`455e47a5a`)

What changed:
- `engines/qfn/metal/include/metal_compat/cuda_runtime.h` — one `case` added to the switch: the 704 the header
  itself aliases (line 32) now names itself. The review called it "fine to leave" (704 is neither sticky nor
  reachable on one GPU, so no engine behaviour depends on it); it is one header-inline line, so it went.

`runtime.cpp`'s `error_string` is left as it was, on purpose: the nit named the NAME function, the string side
keeps mirroring CUDA's wording as it always did, and that `.cpp` is Metal-C++-only — uncompilable here, and
this round's whole method is "compile what you touch".

Checked here (pure host code, no device call): a scratch driver through the shim over every alias prints
`704 -> cudaErrorPeerAccessAlreadyEnabled` and the other seven names as before (`scratch/fix3/name704.cpp`);
`device_error_test` — the name's real consumer — compiles and **passes in the Metal view** (and in the CUDA
view, which never sees the shim).

## Nit — YaRN-threshold conversations in slots (`slot_yarn` stubs in `batch_step`) — NOT A FIX, said

The review itself filed this as MP4-neutral: the solo path hits the same stubs past the threshold, the refused
admission of an already-rotated conversation keeps the common case clean, and what remains is that a Mac
batch run at 262K+ is untested territory. No code to change; it is re-stated below for Ken's run.

## What was run here (one at a time, per the plan; all CPU-only — no GPU was touched)

- `engines/qfn/tests/program/batch_gate_test.cpp`: **16 checks OK**.
- `engines/qfn/tests/program/batch_read_test.cpp`: **ok**.  `engines/qfn/tests/core/batch_rows_test.cpp`: **ok**.
- `engines/qfn/metal/tests/arena_budget_test.cpp` (GPU-free, the P2 memory math): **all passed**.
- `engines/qfn/tests/core/device_error_test.cpp` (the nit's consumer): CUDA view **ok**, Metal view through
  `metal_compat` **ok**.
- Syntax-only compiles of every shared file the header or a fix touches — `verify.cpp`, `generate.cpp`,
  `session.cpp`, `conversation_state.cpp` — in BOTH views, no scratch prologue: **all clean** (the shim change
  is seen by the Metal view of all four; the CUDA view is byte-for-byte the pre-round code by construction).
- `py_compile` of `engines/qfn/serve/server.py` + `serve/qfn_engine.py`: OK; `tools/saguaro/extract_qfn_engine.py`
  re-run afterwards leaves `serve/qfn_engine.py` **byte-identical** (153 definitions) — nothing here touched the server.
- Binaries, logs and the scratch driver under `scratch/fix3/`.

## GPU tests left to the manager / Ken's Mac run (not runnable here — the cards serve other work)

1. **The F-1 regression test: the two-chat check itself.** Mac rebuild (`engines/qfn/metal/setup_mac.py` / the
   documented command), `--parallel 2`, the two curl streams at once — METAL.md's steps: the four log lines
   (`batch_slots=2`, the state-sets line, `BADM`, alternating `BT`), `--bench`'s 2-chat row, the
   `--parallel 1` fallback. A SIGSEGV at the first `BT 1` means F-1's wiring is not in the built binary.
2. `--spec` drafting beside the two slots (the F3 fold flush; and F-1's block runs on every slot row now).
3. A picture request beside two busy chats: refusal line, patient drain, the answer IN FULL on the solo lane.
4. A RAM-pressure park: the slot zeroes its own set (round 1's F2 routing).
5. Still-untested territory (the carried nit): a slot conversation crossing the YaRN threshold at 262K+.
6. The full `tools/qfn/build.sh` CUDA build + ctest, which no round has reproduced in this worktree (no
   `third_party/llama.cpp` pin), and `engines/qfn/serve/test_parallel.py` (no `serve.turbo_live` at the base).

## Still not compilable in this worktree (the standing list, unchanged)

`engines/qfn/metal/src/engine/window.cpp` and `prompt_chain.inc` (no Metal-C++ headers) — so F-1 carries the
standing risk this host cannot retire, one this time sitting on a crash-level path: the two-assignment
statement is checked by reading only, and the first compile of the file happens on the Mac, where the first
`BT 1` is simultaneously its compile check and its runtime test (item 1 above). `metal/src/gpu/runtime.cpp`
likewise (left untouched, see the nit above). None of it changes the CUDA-visible build, which stays clean in
both views above.
