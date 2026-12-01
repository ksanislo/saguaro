# Code review (round 2) — MP4 (Metal, P1+P2 + review-fixes F1..F6): the QFN window answers several conversations at once

Reviewed `git diff 6118d904e..HEAD` (P1+P2 `50f5943b8`, the lift `31d0bf9ec`, round 1 `081b86715`, fixes
`ed4ea8e37..f7b8b1a7e`, FIX-REPORT `176538227`) against PLAN-mp4-metal-parallel-p1p2.md,
REPORT-mp4-metal-parallel-p1p2.md and ref/REPORT-mp1-metal-parallel-audit.md.  Metal files cannot run their
Metal-C++ here, but the shared host files DO compile against `metal_compat` on this Linux host — this round
syntax-compiled every touched shared file in BOTH views, which is what caught the finding below.

## Verdict: FIX-FIRST

One compile error the diff introduces stops Ken's Mac build at its first `cmake --build`, in a file this diff
touches: `conversation_state.cpp`.  It is a one-line fix.  Everything else — the five round-1 fixes, the off-Metal
chain, the protocol, the routing — checks out and merges.

---

## Findings (severity order)

### F-A (high, Metal build) — `conversation_state.cpp` does not compile with SAGUARO_GPU_METAL: `tokens` declared twice

- `engines/qfn/src/core/conversation_state.cpp:288-297` — the new Metal arm of `conversation_checkpoint_copy`
  declares `const size_t tokens = ids.size();` (line 293) inside the `#if defined(SAGUARO_GPU_METAL)` block, which
  opens no scope; the shared tail of the same function declares `const size_t tokens = ids.size();` again at
  line 318.  On CUDA the preprocessor removes the first; on Metal **both survive in one function scope**:
  `error: redeclaration of 'const size_t tokens'` (g++ `-std=c++20 -DSAGUARO_GPU_METAL=1 -I
  engines/qfn/metal/include/metal_compat …` syntax-only, this host, see "What I ran").  It is a plain scoping
  rule — Apple clang errors identically — so the Mac build dies here, at the *first* MP4-touched file
  `strata_metal_host` compiles.
- Introduced by this diff: the same compile of `6118d904e`'s `conversation_state.cpp` is **clean** in the Metal
  view (control run), and HEAD's file is clean in the **CUDA** view (both verified).  Round 1's "hooks/signatures
  match at every call site" was right; the FIX round found the right tool — the metal_compat host compile — and
  ran it on `session.cpp` and `generate.cpp`, but not on this third changed host file.
- Fix (one line): keep the Metal arm's declaration inside the block's own braces
  (`{ const size_t tokens = …; }`) or name it `copy_tokens`.  Nothing else in the function reads the first one.

### F-B (not this diff, but Ken's build meets it first) — the metal_compat shim has no `cudaGetErrorName`

- `engines/qfn/include/strata/core/device_error.hpp:60,63` (the P125z2 sticky-error line) calls
  `cudaGetErrorName(e)`; `engines/qfn/metal/include/metal_compat/cuda_runtime.h` provides only
  `cudaGetErrorString` (its `:64`).  The host-side syntax compile of **`6118d904e`'s own** `generate.cpp` fails
  with exactly this error — it is pre-existing at the base, NOT a product of this diff (B9 biting again: the shim
  is deliberately "a host file that uses another name fails to compile on Metal, which is the point").  With that
  one name stubbed in a scratch prologue, HEAD's `generate.cpp` compiles clean in the Metal view.  Ken's first
  Mac build hits this at `generate.cpp` (target `strata`) — but F-A kills `strata_metal_host` before it, so fix
  both, or the Mac test of MP4 cannot start.  Suggested together with F-A: one
  `inline const char* cudaGetErrorName(cudaError_t)` beside the shim's `cudaGetErrorString`.

### F-C (low, behaviour note) — the refused conversation's solo lane can wait a long time under continuous load

- `engines/qfn/serve/server.py:2709-2711`: on `BADM <b> 0 solo` the request releases the control lines and waits
  (`slot_cv`, 1 s polls) for every slot to drain before re-requesting solo; with another request admitted the
  moment one frees, the drain can re-arm — the refusal dance repeats, each cycle advancing one token (the
  engine-side serial wait at `generate.cpp:20357-20371` is the same shape).  It terminates whenever the chats
  quiet, cancels escape it, the engine stays consistent, and FIX-REPORT says so ("always terminates when the
  chats quiet").  Noted so the Mac test does not read a patient picture request as a hang.

### F-D (nit) — per-conversation dead state

- `engines/qfn/metal/src/engine/window.cpp:129, 1261-1304`: `ConvState::last_norm_` is only written by `ple_cpu`,
  which nothing calls (dead in the base too — the GPU PLE path commits from the shared `normW_`).  The move into
  `ConvState` is consistent; it just carries the dead weight per set (~0.8 MB each, host RAM).  Fine to leave.

---

## The six round-1 fixes, checked against their findings

- **F1 (BADM `solo` flavour)** — engine: `generate.cpp:24952-24967` sets `mac_solo` only where `cont` was true
  and before `persist_slot`/`copy_to_slot` (both run only `if (cont)`, `generate.cpp:24970-24977`) — so the slot
  really holds nothing of the refused conversation; `adm_ram` and `mac_solo` are mutually exclusive, so the tag
  can never collide.  The line is `BADM %d %d%s%s` — off Metal the extra `%s` prints empty (byte-identical).
  Server: `server.py:2685-2713` mirrors the `ram` lane (free the slot, carry figures, hand the control lines
  back, drain, `to_solo`), the BADM parse (`server.py:2685` reads `_ctl_result[2:3]`, set at `:2068`) and the
  other BADM consumers (`:2810` reads only field 2) are unaffected; `finish == "length"` never raises
  (`raise_bad_finish`, `server.py:485-492`), so the refusal reaches the new branch instead of ending the reply.
  `serve/qfn_engine.py` re-extracted: re-running `tools/saguaro/extract_qfn_engine.py` here leaves it
  byte-identical (153 definitions; the `[strata]`→`[saguaro]` tag in the copy is the extractor's own line 71).
- **F2 (`session_zero` per session)** — `session.cpp:385-392` routes the Metal arm through
  `window_reset_ss(&s)`; `window.cpp:1773-1777`: main session → `reset()` (drafter tails ride along),
  registered slot → its own `reset_conv`, unregistered → nothing (the startup zeros before `init_slots` become
  no-ops: the sets do not exist yet, and a slot's first conversation is written whole).  `session.cpp` compiles
  clean in both views here.  The comment at `window.cpp:1760` now describes a path that exists.
- **F3 (pending fold vs the shared scratch)** — `window.cpp:841-848`: `run_slot_rows` lands conv 0's fold with
  `checkpoint_save`'s flush and parity before its first row.  Verified at every scratch writer: all six `fold()`
  call sites (`run` 1379, `prompt_chunk` 2497, `pc_chunk` prompt_chain.inc:137, `checkpoint_save` 1739,
  `copy_running` 775, `run_slot_rows` 845) flush the pending fold before that path writes `qkvL_/alL_/beL_/zL_`,
  and the three `batch_step` call sites (`generate.cpp:20288, 20370, 22861`) all enter through the flushed
  `run_slot_rows`; a slot can never pend (T=1 → `commit(1)` never defers, `window.cpp:1820-1844`), so one flush
  covers both triggers round 1 named, with no drafting refusal.
- **F4 (pooled-row bound)** — `ConvState::max_rows_` set once in `new_conv` (`window.cpp:718`); `copy_running`
  bounds the write by the target's own (`window.cpp:793-794`).
- **F5 (one constant)** — `MAX_CONV = 8` (`window.cpp:58`) is both the wcache key's last factor
  (`window.cpp:1341-1342`, collision-free: idx < cap enforced at `window.cpp:807`) and the `init_slots` cap.
- **F6 (wording)** — REPORT:81-83 now says what the diff did; counted both blocks against `6118d904e` and HEAD:
  6 Mac + 10 shared = 16, matching the test's own output.

## Checked and found consistent (the brief's checklist)

- **Off Metal unchanged.**  Every hunk in `verify.cpp` (3839-3845, 4333-4347, 4472-4475),
  `conversation_state.cpp`, `session.cpp` (F2) and `generate.cpp` sits inside `#if defined(SAGUARO_GPU_METAL)`;
  the gate's new arms are `on_mac`-gated (`generate.cpp:6040-6056`, the `--batch-mtp` arm clamps too so the
  `else if` cannot be eaten); the picture-wait block's conjunct reorder and
  `slot_admit ? pump(true) : batch_step()` fold back to the old code exactly (`mac_batch = false`);
  `batch_gate.hpp:26-33` keeps the shared reasons before `if (metal) return nullptr` and `mac_slot_cap` is the
  caller's clamp; the BADM line gains only an empty tag; `saguaro.py:5209-5218` gates on
  `backend == "metal" && !is_qfn_config`.  CUDA-view syntax compiles of all four shared files: clean.
- **Generated file.**  `serve/qfn_engine.py` changed only through `engines/qfn/serve/server.py` + the extractor,
  and is byte-identical when re-extracted here.
- **Hooks/signatures.**  `window_init_slots`, `window_run_slot_rows`, `window_checkpoint_copy`,
  `window_reset_ss` and the changed `window_checkpoint_save/restore` match across declaration
  (`verify.cpp:93-97`, `conversation_state.cpp:201-209`, `session.cpp:379`), definition
  (`window.cpp:2881-2911, 2898-2901`) and every call site — verified by grep and by the Metal-view compiles.
- **State routing.**  `conv_of`/`qsa_owner_` (`window.cpp:182-201, 745-749`): `register_owner` at `init` and per
  slot at `init_slots`; `Verifier::init_slots` insists a slot's session is carved like the stage's
  (`verify.cpp:3832-3838`), so every set shares the window's MAXC (F4's "alike" holds by construction);
  `kv_pools`, checkpoints and the direct copy answer for any registered session; `conv_` is append-only
  `unique_ptr`s so the map's pointers stay valid.  `conv_of_slot_` maps every slot to a set ≥ 1 after a
  successful `init_slots` (`window.cpp:811-826`); a row naming an unmapped slot is a said error, not a crash
  (`window.cpp:849-853`).
- **Per-conversation encode.**  `wcache_` keyed per conv (F5); `layer()` binds every state buffer off `cur_`
  (`window.cpp:1028-1033, 1057-1059, 1089-1090`); `qowner_` (`window.cpp:1333-1339`) restores the identity list
  whenever any selection was written last — the one-sided stale case; PLE reads `cur_->ss.ple_prev` and commit
  advances its own session's; `use_main()` pins every solo hook (`window.cpp:2877, 2938, 2944, 2990, 3024,
  3030`) and `run_slot_rows` returns `cur_` to conv 0 on both the success and the error paths
  (`window.cpp:856-860`).
- **Protocol bookkeeping.**  The Metal `run_slot_rows` branch sets `last_batch_`/`last_t_` only on success,
  `commit_slot_prefixes` keeps its guard and ignores `keep` (each row committed itself), `slots_`/`slot_sp_`
  filled for the (greedy) picks; `BGEN/BQ/BRP/BRA/BT/BDONE/BSTOP`, `batch_step`, priorities and `pick_slot`
  untouched.
- **Locks/threads/stdout.**  No new locks; the wait block's `in_mu` guard closes before `pump`/`batch_step`
  (`generate.cpp:20366-20370`); all protocol lines print on the single driver thread with `fflush`; the refusal
  line goes to stderr; no `_Exit` on any new path (F-A's compile error is the only new way to stop — and it
  stops the BUILD, which is the honest version of it).
- **No paths outside the repo, no secrets** in the diff (grep over the added lines: one match, the previous
  review's own sentence).

## What I ran here (one at a time, per the plan)

- `g++ -std=c++17 engines/qfn/tests/program/batch_gate_test.cpp` → **16 checks OK**; `batch_read_test` → **ok**;
  `batch_rows_test` → **ok**; `engines/qfn/metal/tests/arena_budget_test.cpp` (GPU-free, the P2 memory math) →
  **all passed**.
- `py_compile` of `engines/qfn/serve/server.py` + `serve/qfn_engine.py`: OK; `tools/saguaro/extract_qfn_engine.py`
  re-run afterwards leaves `serve/qfn_engine.py` byte-identical.
- Syntax-only compiles of the four changed shared files, **CUDA view** (nvcc tree headers): all clean.  Same in
  the **Metal host view** through `metal_compat`: `session.cpp` clean, `verify.cpp` clean, `generate.cpp` clean
  once the pre-existing `cudaGetErrorName` gap (F-B) is stubbed in a scratch prologue,
  `conversation_state.cpp` **fails** — finding F-A.  Controls: base's `conversation_state.cpp` clean (F-A is
  this diff's), base's `generate.cpp` fails the same way (F-B is not this diff's).
- The plan's full `tools/qfn/build.sh` CUDA build + ctest is **not reproducible in this worktree** (the pinned
  `third_party/llama.cpp` is absent, `tools/qfn/build.sh:10-12`; same conclusion as round 1 and the coder's
  own logs, which came from an out-of-tree checkout).  `engines/qfn/serve/test_parallel.py` cannot import here
  either (`engines/qfn/serve/server.py:85` `from serve import turbo_live` — absent in this tree, pre-existing at
  the base); the server-side `solo` flavour was therefore verified by reading, and the scripted BADM tests it
  would have driven are on the "could not run" list.
- `window.cpp`/`prompt_chain.inc` themselves remain uncompiled here (no Metal-C++ headers, as both prior reports
  said) — every hunk re-read; the F2/F3/F4/F5 additions mirror patterns the file already builds on.

## For Ken's Mac run

1. Fix F-A (and add the one-line F-B shim name) **before** `./saguaro.sh --setup`, or the build stops early.
2. Then the METAL.md steps as written (`--parallel 2`, the two `curl`s, the four log lines, `--bench`'s 2-chat
   row, `--parallel 1` fallback), plus the three carried checks: a picture request while both chats run (refusal
   line, drain, then the answer **in full** on the solo lane — `BADM <b> 0 solo`); `--mtp/--spec` drafting beside
   slots (no drift: conv 0's fold flushes before every batch step); a RAM-pressure park (the slot zeroes its own
   set now).
