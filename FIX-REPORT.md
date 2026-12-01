# MP4 (Metal P1+P2) review-fixes — FIX-FIRST findings of REVIEW-RESULT.md, worked one per commit

Branch `saguaro/q1-mp4-metal-parallel-p1p2`, on top of the review commit `081b86715`.
Every finding: what was changed (or why not), and how it was checked here (no Mac, per the plan).

## F1 (high, Metal) — the picture/YaRN "answers solo" refusal truncated the reply to ONE token — FIXED (`ed4ea8e37`)

What changed:
- `engines/qfn/src/program/generate.cpp` — the Metal refusal arm sets `mac_solo = true` and the protocol line becomes
  `BADM <slot> 0 solo` (the `ram` flavour rides beside it unchanged; off Metal the printed line is byte-identical —
  the tag is empty and the arm is compiled out).
- `engines/qfn/serve/server.py` — `_stream_batched` learns the `solo` flavour right beside the `ram` one. On `BADM <b> 0 solo`:
  the request's slot is freed (the engine touched nothing in it — `cont` is false before `persist_slot`/`copy_to_slot`),
  the figures are carried (`carry_leg`), the control lines are handed back, and the request waits on `slot_cv` for the
  decoding slots to end their turns; then it re-requests the conversation on the **solo lane** (`to_solo`, like `ram`).
  The main session still holds prompt + first token (nothing was copied out), so the solo GEN resumes from it and the
  answer completes in full — the plan's "refuse a second slot for them with a clear line, the engine keeps serving".
  Said once per request; a cancel or an exhausted `max_new` ends the request with what already streamed. If a slot gets
  carved between the drain and the re-request, the loop re-runs the refusal dance (engine serial-wait, `BADM solo` again)
  instead of racing — it always advances at least one token and always terminates when the chats quiet.
- `serve/qfn_engine.py` — re-extracted with `tools/saguaro/extract_qfn_engine.py` (153 definitions; re-running the
  extractor afterwards leaves the file byte-identical).
- `docs/METAL.md` — the "Still solo" section now says the refused conversation answers **in full**, in the solo session
  after the drain, via `BADM <slot> 0 solo`.

Why this option of the review's two: the engine-side "let the turn continue on the main leg" would need the decode loop
to resume after its DONE (the picture is only known after the live/checkpoint match — `live_imgs` is also non-empty for a
picture chat's *next* turn sent as a plain `BGEN`, so it cannot all be predicted when the BGEN line is parsed).  The
server-side re-request is the review's second option, uses the `ram` lane's existing resume machinery, and keeps the
main-leg state ownership exactly as the refusal left it.  Why not the plain `ram` tag: its `not alone → 503` and its
"no RAM" wording would 503 a picture request every time a text chat is queued — the Mac refusal is a scope refusal,
not a memory one, so it gets its own tag and a wait instead of a 503.

## F2 (high, Metal) — `session_zero()` on a slot session reset conv 0 and never the slot — FIXED (`cdf2137a3`)

What changed:
- `engines/qfn/metal/src/engine/window.cpp` — new `Window::reset_ss(const SessionState*)` (declared beside `reset()`,
  defined after it) and a new hook `window_reset_ss(const SessionState*)` beside `window_reset()`.  Routing: the main
  leg's session (`ss_`) → `reset()` exactly as before (the drafter's `mtail_/mdead_` ride along); a registered session
  → `conv_of()` → `reset_conv()` of **that** conversation's set; an unregistered session → nothing (its set is fresh,
  or a copy overwrites it whole — and silently wiping conv 0 is what the finding was).
- `engines/qfn/src/core/session.cpp` — `session_zero`'s Metal arm calls `window_reset_ss(&s)`; forward declaration added.

This is the same `conv_of()` routing P1 built for save/restore/copy, so every runtime zeroing the review listed
(`ram_reclaim` 20159, the elastic give-backs 15041/15089/15104, the slot-admit reads, PFMULTI's `zero_slot` 23135) now
zeroes the slot's own ConvState and leaves the main leg's live solo conversation alone.  The comment at the
`Window::reset` definition ("batch slots are zeroed by their own session's reset path") now describes a path that
exists.  The startup `session_zero`s (6136/6167) run before `init_slots` registers the slots: they become no-ops on
Metal — the sets do not exist yet then, and a slot's first conversation is written whole by `copy_running`, which is
what made the first-use case correct before too.  `window_reset()` itself stays (still the main-leg zeroing; the
`session_zero` path is its only former caller).

## F3 (medium-high, latent, Metal) — a pending GDN fold could be replayed on a slot's rows — FIXED (`b5d78054d`)

What changed: `Window::run_slot_rows` now lands conv 0's pending fold **before its first row** — `checkpoint_save`'s
flush, the same parity (`fold(m, ds, m.pend_fold_, 1 - m.hp_); cx_->run_graph(ds); m.pend_fold_ = 0`), at the one
point where the shared scratch provably still holds the rows that commit left behind (nothing has run since).
After this no `pend_fold_` survives into another conversation's window, and the fold's result is unchanged (the same
dispatch, run one submit earlier).  A slot can never hold a pending fold (its row is T=1, `commit(1)` never defers),
so flushing conv 0 covers the hazard from both triggers the review named — Mac `--spec` drafting beside carved slots
and the opt-in `SAGUARO_METAL_PROMPT=window` — without a drafting refusal.  The review's first option (refuse drafting
when `on_mac && o.batch > 0`) was deliberately not taken: it would only close one of the two triggers.

## F4 (low, latent) — `copy_running`'s pooled-row bound used the WINDOW's `max_cells_` — FIXED (`0758d00ec`)

`ConvState` gained `max_rows_` (the `MB` the set's `pooled_` rows were sized with — `new_conv` is the one place that
count is made), and the copy now bounds the write by the **target** set's `t.max_rows_`.  Behaviour identical today
(init_slots insists the slots are carved alike); the latent OOB write the day they may differ is closed.

## F5 (nit) — the state-set cap keyed off `MAXT` — FIXED (`c928d6814`)

`window.cpp` gained `constexpr int MAX_CONV = 8` beside the geometry constants, with a comment naming the reason (the
wcache key's 3 conversation bits).  It is now used in both places that must agree: the key's last factor
(`* MAX_CONV + cur_->idx`, window.cpp:1342) and `init_slots`' cap (`slots.size() + 1 > MAX_CONV`).  Behaviour identical.

## F6 (nit) — the REPORT's gate-test sentence — FIXED (`f7b8b1a7e`)

Reworded to what the diff did: the 10 shared checks carry over verbatim; the Mac block is 6 checks where MP2's 16-entry
loop ran; 26 was the old **runtime** count (16 + 10) and the file now runs 16.  Verified against the old test file at
`6118d904e` and the current one (counted both blocks).

## What was run here (one at a time, per the plan)

- `engines/qfn/tests/program/batch_gate_test.cpp` — rebuilt standalone (`g++ -std=c++17 -I engines/qfn/include`, output
  under `scratch/`): **16 checks OK** (unchanged by these fixes — none touched the gate rule).
- `engines/qfn/tests/program/batch_read_test.cpp` (the shared rule): **ok**.
- `python3 -m py_compile engines/qfn/serve/server.py serve/qfn_engine.py`: OK; `tools/saguaro/extract_qfn_engine.py`
  re-run afterwards leaves `serve/qfn_engine.py` byte-identical (the F1 commit carries the extraction).
- Stronger than the review round: **syntax-only compiles of both changed shared files** —
  `generate.cpp` with `g++ -std=c++20 -isystem /usr/local/cuda-13.1/include -DSTRATA_VERSION=...` (CUDA view: clean),
  and `session.cpp` both **with** `-DSAGUARO_GPU_METAL=1 -I engines/qfn/metal/include/metal_compat` (the Metal host arm,
  including the new `window_reset_ss` call, compiles clean through the shim) and without it.  The Metal branch of F2 is
  therefore compiled here, on the host side.
- The plan's full `tools/qfn/build.sh` CUDA build + ctest: still **not reproducible in this worktree** — the pinned
  `third_party/llama.cpp` checkout is absent and fetching it is outside the allowed paths (the review reached the same
  conclusion).  The CUDA-visible changes are one `bool mac_solo` + two `%s` in a printf, both covered by the syntax-only
  compile above; the CUDA code paths themselves are untouched.

## Metal lines added this round that could NOT be compiled here (the Mac / the macOS CI will be their first build)

All in `engines/qfn/metal/src/engine/window.cpp` (no Metal-C++ headers exist in this worktree — grep-verified):
the `reset_ss` declaration and definition, the `window_reset_ss` hook, the pending-fold flush at the head of
`run_slot_rows`, `ConvState::max_rows_` (declaration, `new_conv`'s assignment, `copy_running`'s bound), and
`MAX_CONV` (constant, key factor, cap).  Each mirrors a pattern that already compiles on Ken's Mac builds (the
`checkpoint_save` flush, the `conv_of` route, the constants block).  In `generate.cpp`, the `mac_solo = true;` line
inside the existing `#if defined(SAGUARO_GPU_METAL)` arm is likewise only built on the Mac.

## For Ken's Mac run — the review's three extra checks, re-stated for the fixed build

1. `--parallel 2` + a picture request WHILE the two text chats run (F1): expect the refusal line, the drain
   (`BT` lines stop, `BDONE`s come), then the picture answer **in full** on the solo lane (one `GENI`, streamed `T`
   tokens, its DONE) — not a one-token stop.  `BADM <slot> 0 solo` is the engine's line for it.
2. `--parallel 2 --mtp ... --spec 2` alternating a solo (refused) conversation with slot decoding (F3): the solo
   conversation must not drift — conv 0's fold is now flushed before every batch step (a small extra GPU graph per
   step only while a fold is pending).
3. A RAM-pressure park while a solo conversation is between turns (F2): the parked slot zeroes its OWN state now —
   the solo conversation's next turn must stay correct.
