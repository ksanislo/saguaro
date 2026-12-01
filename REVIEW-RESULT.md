# Code review (round 3) — MP4 (Metal P1+P2 + round-2 fixes F-A..F-D): the QFN window answers several conversations at once

Reviewed `git diff 6118d904e..HEAD` (P1+P2 `50f5943b8`, the lift `31d0bf9ec`, round-1 fixes `ed4ea8e37..f7b8b1a7e`,
round-2 review `4c3b189e2`, round-2 fixes `15a61870d`, `b0c4c2b8d`, `990d82a61`, `eeac70f0d`) against
PLAN-mp4-metal-parallel-p1p2.md, REPORT-mp4-metal-parallel-p1p2.md and ref/REPORT-mp1-metal-parallel-audit.md.
Both round-2 compile findings are fixed and re-verified on this host (their before-commits reproduce each error,
HEAD is clean, both views, no scratch prologue).  The Metal-view reading round 2 could not do on `window.cpp`
found one crash-level hole the prior rounds missed.

## Verdict: FIX-FIRST

One Metal-side runtime bug ends Ken's two-chat test at its first batch step: the PLE block `run()` now reads
from the conversation's session, but a batch slot's session is never given the PLE table (`window.cpp:1330`
dereferences `cur_->ss->ple.table` — null for every slot session).  One small wiring fix in `Window::init_slots`
closes it.  Everything else — both round-2 fixes, the round-1 fixes, the off-Metal chain, the protocol, the
routing — checks out and merges.

---

## Findings (severity order)

### F-1 (high, Metal runtime) — the batch slot's PLE read runs on a session that has no PLE: null-table crash

- `engines/qfn/metal/src/engine/window.cpp:1320-1331` — MP4 P1 changed `run()`'s PLE block from `*ss_` (the
  window's, always-wired session) to `*cur_->ss` ("the conversation's own n-gram window").  The block reads
  THREE things from that session: `ple_prev` (per conversation — correct), and `ple.consts`
  (`window.cpp:1326`) plus `ple.table->gather_batch` (`window.cpp:1330`).  But `ple.table`/`ple.consts` are
  **not per-conversation state and are never wired into a slot's session**:
  - the only wiring in the engine is `generate.cpp:4786-4788` (`ss.ple.consts = ...; ss.ple.table = &ple_table;`)
    — the MAIN session, before the window comes up;
  - the slot sessions are made at `generate.cpp:6116-6137` (`make_unique` + `session_init` + `session_zero`) —
    `session_init` carves `ple_hist` (session.cpp:121,168) but never touches the `PleRun`; a slot session's
    `ple.table` stays its default `nullptr` (layer.hpp:768, and `ready()`'s first term, layer.hpp:785);
  - the three places that DO wire a slot's ple (`s0.ple = ss.ple`, `generate.cpp:18062`, `18906`, `23121`) sit
    on the slot-admit read paths (SAGUARO_SLOT_ADMIT — P4, off on the Mac) and PFMULTI (env-off by default):
    MP4 v1's old-school admission never runs them.
  So with PLE on — which it is for this model: `ple_on_ = ss.ple.ready() && f_.find("blk.1.ple_key.weight")`
  (`window.cpp:696`), and the solo window logs "PLE on" — every slot row of every batch step calls
  `ngram_rows(..., consts = zeroed ...)` and then `nullptr->gather_batch(...)`: undefined behaviour, in practice
  SIGSEGV on the Mac's first `run_slot_rows` row.  The engine dies mid-first-step, the server sees the exit and
  restarts it, the next two chats do the same — the B8 crash-loop symptom reborn one layer deeper.  Off Metal
  nothing moves: CUDA's batch staging deliberately reads the **stage** session's table/consts for ALL rows
  (`verify.cpp:4251-4262`: `ngram_rows(..., ss_->ple.consts, ...)` + `ss_->ple.table->gather_batch`, taking only
  `sx.ple_prev` from each slot), and CUDA's window gates on `ss.ple.ready()` (`verify.cpp:1201`).  Solo Mac is
  safe because `cur_ == conv 0` whose `ss` IS the wired main session.
- Why the earlier rounds missed it: the fix round's tool (the metal_compat host compile) covers the four shared
  files, but `window.cpp` cannot be compiled here and `window.cpp:1330` is a *runtime* null, not a syntax
  error; and the REPORT's own words ("the PLE n-gram reads/writes the conversation's own session `ple_prev`",
  REPORT:38-39) describe the intended move, while the code also took the table and consts with it.
- Fix (small, in the Metal-only file): in `Window::init_slots`, beside the registration it already does
  (`window.cpp:822-824`), give the slot's session the window's shared PLE read side, mirroring
  `generate.cpp:18062`'s pattern, e.g.
  `if (ss_ != nullptr && ss_->ple.ready()) { x->ple.table = ss_->ple.table; x->ple.consts = ss_->ple.consts; }`
  — `run()`'s block needs only those two from the session (its gather lands in the window's own `emb_`);
  hist/scratch/emb are never read through the session by the Metal window.  (The equivalent alternative: keep
  `ple_prev` from `cur_->ss` in `run()` but take table/consts from `ss_`, as CUDA's staging does.)  Ken's
  two-curl check is then also the regression test for this finding: a segfault at the first `BT 1` says it is
  not in.

### F-2 (low, latent, Metal) — `last_rows_` is never written by the Metal batch step, so `commit_slots` maps keeps off stale zeros

- `engines/qfn/src/core/verify.cpp:4333-4347` — the Metal branch sets `last_batch_`/`last_t_` but not
  `last_rows_`; CUDA's path fills it at `verify.cpp:4285`.  With `--batch-mtp` off (always, on the Mac),
  `batch_step` commits through `Verifier::commit_slots` (`generate.cpp:15565`), which computes
  `keep[last_rows_[t]]` — over the array's init-zeros (`verify.hpp:441`, `= {}`): every row counts into slot 0.
  Harmless TODAY because the Metal branch of `commit_slot_prefixes` (`verify.cpp:4472-4475`) ignores `keep`
  entirely; it is a trap for the next edit there (and `--trace`/the 20 s watchdog's `bwindow_note` would name
  the wrong slots, `verify.cpp:542`).  One line in the Metal branch — `for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];`
  — makes the bookkeeping true before anyone relies on it.

### Nits (said, not required)

- `engines/qfn/metal/include/metal_compat/cuda_runtime.h:67-77` — the new `cudaGetErrorName` mirrors
  `error_string` exactly (runtime.cpp:345-355), including the gap: a `704` error (the shim's own
  `cudaErrorPeerAccessAlreadyEnabled` alias, line 32) prints `cudaErrorUnknown`.  Cosmetic — the sticky-error
  line only prints for context-killing codes, and 704 is neither sticky nor reachable on one GPU.  Fine to leave.
- `F-2`-adjacent, `verify.cpp:4339`: `last_pos_b_` likewise stays stale on Metal (same trace-only readers).
  Covered by the same one-line habit if F-2 is taken.
- The report's risk 4 stands as said: a slot conversation that later crosses the YaRN threshold meets the
  re-rotation stubs (`slot_yarn` in `batch_step`, `generate.cpp:15444`) — MP4-neutral (solo hits the same
  stub past the threshold), and the refused admission of an already-rotated conversation keeps the common case
  clean; a Mac batch run at 262K+ remains untested territory.

## The round-2 fixes, checked against their findings

- **F-A (the `tokens` redeclaration)** — `conversation_state.cpp:293-299`: the arm's three lines now sit in
  braces of their own; the review's compile reproduces the error word-for-word on `4c3b189e2`'s file
  (`redeclaration of 'const size_t tokens'`) and HEAD's file is **clean** in the Metal view AND the CUDA view
  (g++ `-fsyntax-only`, this host).  The Metal path computes the same two `ple_prev` entries; CUDA's view
  preprocesses the arm away.
- **F-B (the shim's `cudaGetErrorName`)** — `cuda_runtime.h:65-77`: a switch over exactly the six
  `strata::gpu::Error` enumerators (runtime.hpp:24-25 — no duplicates, full coverage, default after), each
  returning the name of the constant it aliases above it.  Control: `generate.cpp` built against the
  pre-`b0c4c2b8d` shim fails with exactly the two `cudaGetErrorName` misses (device_error.hpp:60,63); HEAD is
  clean.  The real consumer compiles and runs both ways now: `device_error_test` passes in the CUDA view AND
  in the Metal view through the shim.  HIP keeps its `hipGetErrorName` mapping (strata_hip.h:81).
- **F-C** — the METAL.md note (docs/METAL.md, last section) matches `server.py:2700-2712`'s actual behaviour
  (release the control lines, `slot_cv` 1 s polls until every slot drains, then `to_solo`); no code change,
  no re-extract needed.
- **F-D** — left as the round agreed (dead `ple_cpu`/`last_norm_` is the base's; deleting from the
  uncompilable file is the worst risk-per-byte available).

## Checked and found consistent (the brief's checklist, re-derived for this diff)

- **Off Metal unchanged.**  Every hunk in `verify.cpp` (93-97, 3839-3845, 4333-4347, 4472-4475),
  `conversation_state.cpp`, `session.cpp` and `generate.cpp` sits inside `#if defined(SAGUARO_GPU_METAL)` or
  is `on_mac`/`mac_batch`-gated; the picture-wait block's conjunct reorder and the
  `slot_admit ? pump(true) : batch_step()` fold back to the old code with `mac_batch=false`
  (`generate.cpp:20354-20371`); the BADM line's extra `%s` prints empty (`generate.cpp:25113-25114`, and
  `adm_ram`/`mac_solo` are mutually exclusive by construction — `mac_solo` fires only while `cont` is still
  true, `adm_ram` only after `cont && !copy_to_slot`); `batch_gate.hpp` keeps the shared reasons before
  `if (metal) return nullptr`; `saguaro.py:5209-5216` keeps `--parallel` for CUDA and qfn-Metal and refuses it
  only for maya-metal.  CUDA-view syntax compiles of all four shared files: clean.
- **Generated file.**  `serve/qfn_engine.py` changed only through `engines/qfn/serve/server.py` + the
  extractor; re-running `tools/saguaro/extract_qfn_engine.py` here leaves it byte-identical.
- **Hooks/signatures.**  `window_init_slots`/`window_run_slot_rows`/`window_checkpoint_copy`/`window_reset_ss`
  and the changed `window_checkpoint_save/restore` match across every declaration
  (`verify.cpp:95-97`, `conversation_state.cpp:203-209`, `session.cpp:380`) and call site — grep, and the
  Metal-view compiles.
- **State routing.**  `conv_of`/`qsa_owner_` resolve exactly the states `owned(ss, j)` hands out
  (`conversation_state.cpp:72` indexes `qsa_states[qsa_ord0 + j]`, which is what `register_owner` keys,
  `window.cpp:746-748`); slot sessions are carved like the stage's (`verify.cpp:3831-3837`) so every set is
  cut at the same MAXC (`window.cpp:576` vs `window.cpp:717` — same formula) and F4's pooled-row bound holds
  by construction; `conv_`/`slot_ss_` stay parallel; `conv_of_slot_` maps every slot after a successful
  `init_slots`; the gate clamps to 4 slots + the main leg ≤ the `MAX_CONV = 8` the wcache key carries
  (`window.cpp:58, 796-798`).
- **Per-conversation encode.**  `wcache_` keyed `* MAX_CONV + idx`; `cur_` is written only by `use_main`,
  `init` and `run_slot_rows`, which restores it on the success and both error paths (`window.cpp:856-860`);
  every solo entry pins conv 0 (`window_run`, `window_commit`, `window_copy_logits`, `prompt_run_rows`,
  `mtp_prefill`, `mtp_draft`) — and `prompt_run` (the vision read) delegates to `prompt_run_rows`, so it is
  pinned too; `qowner_` reproduces `qdirty_` exactly for one conversation and fixes the crossed case.
- **The F3 invariant re-derived.**  All six `fold()` call sites (`run` 1381, `prompt_chunk` 2497, `pc_chunk`
  prompt_chain.inc:136, `checkpoint_save` 1739, `copy_running` 775, `run_slot_rows` 845) land the pending fold
  before their path writes the shared `qkvL_/alL_/beL_/zL_/ydump_`; only slot windows (only ever inside
  `run_slot_rows`) and the prompt paths write that scratch between a commit and a fold; a slot can never pend
  (T=1 → `commit(1)` never defers); `Window::prompt` reaches the flush through `pc_chunk`.  Clean.
- **Protocol/locks/threads/stdout.**  `BGEN/BQ/BRP/BRA/BT/BDONE/BSTOP`, `batch_step`, priorities and
  `pick_slot` untouched; `nonfinite_in` reads the never-set `nf_mask_` → never fires on Metal (same as solo);
  no new locks anywhere; the server's solo lane's `slot_cv` blocks run in sequence, never nested, and its
  engine-side sibling closes `in_mu` before stepping; all protocol lines stay on the driver thread; refusal
  lines go to stderr; `verify_err_stuck_gpu` matches none of the window's error strings, so no new path
  reaches `_Exit` (verify.cpp:522-530).
- **Tests exercise the change.**  `batch_gate_test`'s Mac block now asserts the LIFTED rule (2/4/8 stay on,
  the two shared reasons hold, `mac_slot_cap == 4`) — it would fail against MP2's gate; the 10 shared checks
  carry over verbatim (6 + 10 = the 16 the binary reports).
- **No paths outside the repo, no secrets** in the added lines (grep; the only hit is a prior round's own
  sentence about that grep).

## What I ran here (one at a time, per the plan)

- `g++ engines/qfn/tests/program/batch_gate_test.cpp` → **16 checks OK**; `batch_read_test` → **ok**;
  `batch_rows_test` → **ok**; `engines/qfn/metal/tests/arena_budget_test.cpp` → **all passed**.
- `engines/qfn/tests/core/device_error_test.cpp` (the F-B consumer): CUDA view → **ok**; Metal view through
  `metal_compat` → **ok**.
- Syntax-only compiles of the four changed shared files in BOTH views, no scratch prologue: CUDA (real
  `cuda_runtime.h`, `-DSTRATA_VERSION` as CMake sets it) and Metal (`-DSAGUARO_GPU_METAL=1`, shim first) —
  all clean; controls: `4c3b189e2`'s `conversation_state.cpp` fails F-A's error, `generate.cpp` against the
  pre-`b0c4c2b8d` shim fails F-B's name.
- `py_compile` of `engines/qfn/serve/server.py` + `serve/qfn_engine.py`: OK; re-running
  `tools/saguaro/extract_qfn_engine.py` leaves `serve/qfn_engine.py` byte-identical; worktree left clean.
- Still not reproducible here (unchanged from rounds 1-2): the full `tools/qfn/build.sh` CUDA build (no
  `third_party/llama.cpp` pin in this worktree), `window.cpp`/`prompt_chain.inc` (no Metal-C++ headers —
  F-1 is therefore a reading finding, not a compile one), and `test_parallel.py` (`serve.turbo_live` absent,
  pre-existing at the base), so the solo-lane script stays unread-and-unrun here.

## For Ken's Mac run

1. Fix F-1 **before** the two-chat check (the init_slots wiring, or the run()-side variant) — otherwise the
   engine segfaults at the first slot row, and add F-2's one line while there if touched.
2. Then METAL.md's steps as written (`--parallel 2`, the two curls, the four log lines, `--bench`'s 2-chat
   row, `--parallel 1` fallback), plus the carried checks: a picture request beside two busy chats (refusal
   line, patient drain, the answer IN FULL on the solo lane), `--spec` drafting beside slots (fold flush),
   and a RAM-pressure park (the slot zeroes its own set).
