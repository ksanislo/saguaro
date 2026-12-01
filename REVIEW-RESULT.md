# Code review — MP4 (Metal, P1+P2): the QFN window answers several conversations at once

Reviewed `git diff 6118d904e..HEAD` (50f5943b8 + 31d0bf9ec) against PLAN-mp4-metal-parallel-p1p2.md and
REPORT-mp4-metal-parallel-p1p2.md.  Metal files cannot be compiled on this host; they were re-read line by line
and cross-checked against every caller of every hook they change.

## Verdict: FIX-FIRST

Three of the findings are Metal-only correctness/behaviour holes that the Mac run will hit; the rest of the diff
is careful and the off-Metal chain is genuinely unchanged.

---

## Findings (severity order)

### F1 (high, Metal) — the picture/YaRN "answers solo" refusal truncates the reply to ONE token

- `engines/qfn/src/program/generate.cpp:24949-24962`: the new Metal arm forces `cont = false` for a picture or
  YaRN-rotated admission, and `BADM <slot> 0` is printed (`generate.cpp:25107`).
- In every existing path BADM 0 means *the reply is already complete on the main leg* — that is exactly what the
  `cont` conditions say (`generate.cpp:24950-24951`: only true when `produced_n == 1 && admit_max_new > 1 &&
  finish == "length"`, i.e. the admission stopped after its first token and hands the rest to the slot; a batch
  admission is "prompt + first token, then continues in that slot" — `generate.cpp:783`).
- The server (same tree) treats BADM 0 accordingly: `engines/qfn/serve/server.py:2660-2663` — `not cont` →
  `raise_bad_finish(self._done_finish())`, which for finish `length` does not raise and the request simply ends
  with the one token already streamed (`server.py:2664-2684` — the ONLY BADM-0 continuation into the solo lane is
  the `"ram"` flavour, `adm_ram` in the engine at `generate.cpp:24965`, which this branch does not set).
- Net effect with `--parallel 2` + `--vision`: a picture request that arrives while other conversations decode is
  routed to BGENI (`server.py:2564`), the engine makes it wait until every slot drains
  (`generate.cpp:20357-20370`), then answers with exactly one token and finish `length` — instead of the plan's
  "refuse a second slot for them with a clear line, the engine keeps serving" (answer it solo, in full).
  The 2-text-chat check in `docs/METAL.md` cannot observe this.
- Fix in the engine alone: on the Mac refusal, take the existing fallback channel — keep the conversation on the
  main leg and let the turn continue there (or set the ram-style tag the server already falls back on) — or
  extend the server to re-request such a conversation on the solo lane.  As written, "the slot takes the next
  one" is true, and so is losing the conversation's answer.  (The YaRN arm is mostly theoretical on the Mac —
  `yarn_move` never rotates there — but the picture arm is the default Mac vision flow.)

### F2 (high, Metal) — `session_zero()` on a batch slot resets the WRONG conversation's state (conv 0), and never the slot's

- `engines/qfn/src/core/session.cpp:383-391`: `session_zero(SessionState& s, ...)` on Metal calls
  `window_reset()` for *any* session; `engines/qfn/metal/src/engine/window.cpp:2864-2866` → `Window::reset()`
  (`window.cpp:1741-1752`) resets `conv_[0]` (+ the drafter's `mtail_/mdead_`) only.  There is no per-session
  reset: the comment at `window.cpp:1740` ("batch slots are zeroed by their own session's reset path") and
  REPORT:33-34 describe a path that does not exist — no caller ever routes a reset through `conv_of()`.
- `session_zero` is called on SLOT sessions at runtime, not just at startup: RAM-pressure parking
  `generate.cpp:20159-20161` (`ram_reclaim`, reached from `generate.cpp:15149` and `:6449`), elastic give-backs
  `generate.cpp:15041, 15089, 15104`, slot-admit reads `generate.cpp:18153, 18588, 18931`, PFMULTI
  `zero_slot` `generate.cpp:23135`.  The guards on those sites (`if (u.slot_cells < 0 &&
  !session_host_elastic(u)) continue;`, `generate.cpp:20160, 15085, 15102`) do NOT skip on Metal because the
  slots' host copies are elastic by default under `--serve --batch` (`generate.cpp:6099`).
- Consequences: (a) the main leg's LIVE running state — a BADM-0 solo conversation between turns, or a prompt
  read between chunks — is silently zeroed by an unrelated slot's housekeeping (GDN recurrences, conv/PLE
  histories, tails), giving wrong answers from that point; (b) the slot's own `ConvState` keeps the previous
  conversation's state — mostly re-overwritten by the next checkpoint restore, but nothing else ever clears it.
- Fix: give the reset a session — e.g. a `window_reset_ss(const SessionState*)` hook routed through
  `conv_of()` (window.cpp:159-163), called by `session_zero` with `&s`; keep `window_reset()` for the
  main-session case.  This is exactly the same routing P1 already built for save/restore/copy.

### F3 (medium-high, latent, Metal) — a pending GDN fold lives in SHARED scratch and can be replayed on another conversation's rows

- The deferred fold is now per-conversation state (`s.pend_fold_`, `window.cpp:1807`), but it replays from the
  shared scratch of the LAST window that ran — `qkvL_/alL_/beL_/zL_/ydump_` — at the same conversation's next
  window (`window.cpp:1359`), at `prompt_chunk` (`window.cpp:2468`), in `checkpoint_save`
  (`window.cpp:1719`) and in `copy_running` (`window.cpp:767`).  The file's own comment (`window.cpp:300-303`)
  states the old invariant: nothing runs between the commit and the fold — in MP1 that meant "no other
  window at all".
- A batch row writes that scratch (`layer()`, `window.cpp:1008-1016`, via `run_slot_rows`,
  `window.cpp:827-843`), and `batch_step()` runs between prompt chunks (`generate.cpp:22856-22862`) and between
  requests (`generate.cpp:20288`).  So any conv-0 `pend_fold_` that survives across a batch window is folded
  from a slot's rows → corrupted GDN state on the main leg.  Reachable whenever the main leg commits a
  partially-accepted multi-row verify window with lazy fold on: i.e. main-leg MTP drafting (`--spec`) — which
  the server's solo lane uses ("the solo path (GEN, with drafts)", `server.py:2376`) — or the opt-in
  `SAGUARO_METAL_PROMPT=window`.  A slot conversation can never hold a `pend_fold_` (rows are always T=1), so
  the hazard is one-sided but silent.
- The plan's clause "MTP drafting off while 2+ slots are active if the drafter is window-global (say what you
  did)" was implemented only for the SLOT drafts (`--batch-mtp` refused, `generate.cpp:6040-6051`); nothing
  stops `--mtp/--spec` drafting on the Mac main leg while batch slots are carved.  Either refuse drafting when
  `on_mac && o.batch > 0` with a said line, or flush a conversation's pending fold before yielding to the batch
  (e.g. fold at request end / at the top of `run_slot_rows` for `conv_[0]`).

### F4 (low) — `copy_running`'s pooled-row bound uses the WINDOW's `max_cells_`, not the target conversation's capacity

- `engines/qfn/metal/src/engine/window.cpp:777-780`: `row < max_cells_/4 + 2` guards the copy into
  `t.pooled_[j]`, whose row count is the TARGET conv's own `MB` (sized by that session's `max_cells` in
  `new_conv`, `window.cpp:710`).  Equal today because `Verifier::init_slots` insists the slots are "carved
  alike" (`verify.cpp:3828-3835`); latent OOB write the day slot sessions may differ.  Bound against the
  target set instead.

### F5 (nit) — the state-set cap in `Window::init_slots` keys off `MAXT`

- `engines/qfn/metal/src/engine/window.cpp:799` rejects `slots.size() + 1 > MAXT` because `MAXT` happens to be
  8 (`window.cpp:55`) and the wcache key carries the conv in 3 bits (`* 8 + idx`, `window.cpp:1327-1328`,
  verified collision-free for idx ≤ 7 under the 4-slot clamp `generate.cpp:6052-6061`).  A named constant tied
  to the key shift would keep the two edits in sync.

### F6 (nit) — REPORT wording on the gate test

- REPORT:85-88 says "the old 26 checks stand as they were (16 checks now ...)": 26 was the old *runtime* count
  (16 Mac-loop + 10 shared); the file now runs 16 (6 new Mac + the same 10).  The sentence is self-contradictory
  as written; the change itself is right and the test passes (below).

---

## Checked and found consistent (with the brief's checklist)

- **Off Metal unchanged.** `batch_gate.hpp:26-38`: the `metal` arm moved after the shared reasons returns
  `nullptr` there; off Metal the chain returns the same strings in the same order.  `generate.cpp:4571-4581,
  20357, 20370`: `mac_batch = false` off Metal, and the wait block's conjunct reorder and
  `slot_admit ? pump(true) : batch_step()` preserve the old behaviour exactly (the block only ran with
  `slot_admit` true before).  Every hunk in `verify.cpp` (3839-3845, 4333-4347, 4472-4475),
  `conversation_state.cpp` (201-218, 254, 288-298) and `generate.cpp` is inside
  `#if defined(SAGUARO_GPU_METAL)`; `window.cpp`/`prompt_chain.inc` are Metal-only files.  New `else if
  (on_mac && ...)` arms are `false`-gated off Metal.
- **Generated file.** `serve/qfn_engine.py` is not in the diff and its source (`engines/qfn/serve/server.py`)
  needed no change (server protocol untouched), so the extractor was correctly not run.
- **Hooks/signatures.** `window_init_slots`, `window_run_slot_rows`, `window_checkpoint_copy` and the changed
  `window_checkpoint_save/restore` signatures match exactly across declaration (`verify.cpp:95-97`,
  `conversation_state.cpp:203-209`), definition (`window.cpp:2852-2899`) and every call site (grep-verified;
  no stragglers).
- **Metal renames are complete.** No bare `gst_/ghist_/kq_/pleHist_/hp_/pend_fold_/last_*/ple_hist_/qdirty_`
  reference survives outside `ConvState` access in either Metal file (grep-verified) — the Mac compile should at
  least not trip on a forgotten member; `<map>`/`<memory>` were already included.
- **The P2 trio's bookkeeping.** `batch_step` calls `run_slot_rows` then `commit_slots`
  (`generate.cpp:15565`); `commit_slots` builds `keep` from `last_rows_` (`verify.cpp:4463-4466`), which the
  Metal branch never fills (array stays zero-initialised, `verify.hpp:441`) — harmless because the Metal
  `commit_slot_prefixes` ignores `keep` (`verify.cpp:4472-4475`); `nonfinite_in` reads `nf_mask_`, never set on
  Metal → never fires, as reported.  `set_slot_sampling` is header-only, safe on Metal (`verify.hpp:304-306`).
  `Verifier::run_slots` (no Metal arm) has no caller.
- **State routing.** `kv_pools` via `qsa_owner_` (`window.cpp:170-180, 736-741`) reproduces the old
  `st - ss_->qsa_states` indexing for the main session (`qsa_ord0 == 0` on one stage, `session.cpp:106`) and
  extends it to slot sessions, which is what the file tier/snapshot/slot-copy routes pass
  (`conversation_snapshot.cpp:121-143`).  `conv_` is append-only `unique_ptr`s → the `conv_of`/`qsa_owner_`
  pointers are stable.  PLE: `run()`/`commit()` use `cur_->ss`/`s.ss` per conversation
  (`window.cpp:1302, 1817`); `prompt_chain.inc` keeps `*ss_` and the prompt path pins conv 0
  (`window.cpp:2955`).
- **`qids_` shared scratch.** `qdirty_ → qowner_` (`window.cpp:1314-1318`) is the exact single-conversation
  rule for idx 0 and fixes the cross-conversation stale-selection case; the driver is single-threaded so no
  window runs between the identity restore and its window.
- **`cur_` pinning.** `use_main()` on every solo hook (`window.cpp:2849, 2893, 2901, 2955, 2989, 2996`) and
  restored on success AND error paths inside `run_slot_rows` (`window.cpp:838-842`); the batch trio calls the
  member functions directly, not the pinning hooks.
- **Locks/threads/stdout.** No new locks; the wait block's `in_mu` guard closes before `pump/batch_step`
  (`generate.cpp:20363-20370`); all protocol lines (`BT/BDONE/BADM/ERR`) are printed with `fflush` on the single
  driver thread; the refusal line goes to stderr.  No `std::_Exit` on any new path (the pre-existing stuck-GPU
  `_Exit` in `batch_step` is untouched and needs a CUDA error string to fire).
- **Scope refusals said, never silent:** `--batch-mtp` (`generate.cpp:6040-6049`), the 4-slot clamp
  (`6052-6061`), maya-metal `--parallel` (`saguaro.py:5209-5218`), picture/YaRN (`generate.cpp:24956-24961`,
  but see F1).  `slot_admit_off` needs no Metal arm because its `piped` requirement already refuses Mac
  (`batch_read.hpp:99`: no stages on one GPU).
- **No paths outside the repo, no secrets** in the diff.

## What I ran here (one at a time, per the brief)

- `engines/qfn/tests/program/batch_gate_test.cpp` — the only test the diff changes — built standalone
  (`g++ -std=c++17 -I engines/qfn/include ... scratch/batch_gate_test`) and run: **16 checks OK**, matching the
  report.  `batch_read_test.cpp` (shared rule, unchanged): ok.
- `python3 -m py_compile saguaro.py` (venv python): OK; the `is_qfn_config` gate at `saguaro.py:5209` admits
  qfn-Metal and still refuses maya-metal; the server side needs no change (`server.py:4069-4093` passes
  `--batch N`, and the engine clamps >4 with its own line).
- The plan's full `tools/qfn/build.sh` CUDA build + ctest is **not reproducible in this worktree**: build.sh
  requires the pinned `third_party/llama.cpp` checkout (`tools/qfn/build.sh:10-12`), which is absent here, and
  the checkout this tree's `scratch/b-mp4` was built from lives outside the allowed paths.  The coder's own
  artifacts are in `scratch/` (`b-mp4.cmake.log`, `b-mp4.build.log`, `ctest*.out`); note they were built from
  base `6118d904e` and the surviving `ctest.out` failure list (4 entries incl. `prefill_mmq_scatter_test`) does
  not match the report's 8-failure list — the "failures link none of the changed files" claim is plausible but
  was not reproducible here either.

## For Ken's Mac run, additionally to the METAL.md steps

1. `--parallel 2` + a picture request WHILE the two text chats run (the F1 path): expect the answer to stop at
   its first token today.
2. `--parallel 2 --mtp ... --spec 2` and alternate a solo (refused) conversation with slot decoding (F3): watch
   for a solo conversation drifting into garbage after a slot has stepped between its turns.
3. Any RAM-pressure park (`ram_reclaim` says a slot "gives its pinned RAM") while a solo conversation is
   between turns (F2): the solo conversation's next turn should be wrong if the analysis holds.
