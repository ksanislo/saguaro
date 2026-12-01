# Code review (round 4) — MERGE-WITH-NITS: MP4 (Metal P1+P2 + round-1/2/3 fixes) — the QFN window answers several conversations at once

**Verdict: MERGE-WITH-NITS.** All three round-3 findings are fixed and verified by every means this host
has (reading, both-view compiles, the shim driver, the CPU tests), the whole `6118d904e..HEAD` diff re-derives
clean against the plan, and nothing crash-level remains. What is left is two said-nits and the standing list
of Metal lines only a Mac can compile.

Reviewed `git diff 6118d904e299796bc24d35aa9bc3afc25bee4084..HEAD` (P1+P2 `50f5943b8`, the lift `31d0bf9ec`,
round-1 fixes `ed4ea8e37..f7b8b1a7e`, round-2 fixes `15a61870d`, `b0c4c2b8d`, `990d82a61`, round-3 fixes
`f11058d16`, `245e76539`, `455e47a5a`, plus the reports/reviews between) against
PLAN-mp4-metal-parallel-p1p2.md, REPORT-mp4-metal-parallel-p1p2.md, FIX-REPORT.md and
ref/REPORT-mp1-metal-parallel-audit.md.

## Findings (severity order — nits; said, not required)

### N1 (low, robustness, server) — the `solo` drain has no orphan reaper

- `engines/qfn/serve/server.py:2709-2711` (and its twin `serve/qfn_engine.py:2265-2266`) — the no-slot
  refusal's drain waits `while any(self.slot_busy)` at a 1 s poll. The admission-wait loop calls
  `_reap_orphan_slots()` each iteration (`server.py:2540`) because busy-with-no-owner is a state the reaper
  was written for (`server.py:2265-2269`, the #1994 family); this loop does not. A refused request would idle
  until another request reaps, until the engine restart replaces the array (`restart()` re-runs `__init__`,
  `server.py:1681-1703` + `1380`), or until the client cancels (the wait is cancellable and `alone` re-checks
  each second). Ken's check cannot hit it (no orphans in a clean two-chat run); adding the reap line means
  server.py + a re-extract, so it rides the next change there. `serve/qfn_engine.py` itself stayed
  generator-clean (see below).

### N2 (info, Metal) — `init_slots`' repeat-init skip trusts session identity

- `engines/qfn/metal/src/engine/window.cpp:815` — a slot whose `conv_of_slot_` entry is already set is
  skipped, so a hypothetical repeat `init_slots` with *different* session objects for the same slot ids would
  keep the old `ConvState::ss` and skip F-1's wiring for it. The call site is once per stage at startup
  (`generate.cpp:10822-10837`), never re-run, so the trust holds; the FIX-REPORT says the skip out loud. Said.

### N3 (info, said) — the greedy Mac pick is base behaviour, and the batch arm matches it

- `engines/qfn/metal/src/engine/window.cpp:1440-1446` (the head is `argmax_part`/`argmax_final`),
  `engines/qfn/src/core/verify.cpp:3149-3152` (`Verifier::run`'s Metal arm passes no sampler) — solo Mac has
  always answered with the window's own argmax, so REPORT:61-63 ("the window has always sampled by its own
  argmax", `slot_sp_` read by nothing on Metal) is accurate and the batch path adds no new gap. No action.

## The round-3 fixes, checked against their findings

- **F-1 (the null PLE table)** — `window.cpp:834`: `x->ple.table = ss_->ple.table; x->ple.consts =
  ss_->ple.consts;` sits beside the registration in `Window::init_slots`. Re-derived the whole chain:
  `run()`'s block reads exactly three session things (`window.cpp:1331-1339`: `ple_prev` per conversation,
  `ple.consts`, `ple.table->gather_batch` landing in the window's own `emb_`); a slot session is born at
  `generate.cpp:6116-6137` (`session_init` never touches the `PleRun`), the only base wiring is the main
  session's (`generate.cpp:4786-4788`), and by `vk.init_slots` (`generate.cpp:10828`) the window is up and
  `ss_->ple` is wired (`gs.ver.init` at `generate.cpp:10685` runs first, and `Window::init`'s own PLE term
  `window.cpp:696` is the gate's). Repeat inits keep the wiring with the session. The regression test stays
  Ken's two-curl check: a segfault at the first `BT 1` says it is not in the built binary.
- **F-2 (the stale batch bookkeeping)** — `engines/qfn/src/core/verify.cpp:4348`: the Metal arm now writes
  `last_rows_[t] = rows[t]; last_pos_b_[t] = pos[t]` beside `last_batch_`/`last_t_`. Matches CUDA's staging
  word-for-word (`verify.cpp:4285,4288` — CUDA's own line also writes `last_tokens_`, whose batch reader
  `verify.cpp:4532` sits past the Metal return at `verify.cpp:4478-4481`, so leaving it is right).
  Semantics re-derived: `rows[t]` is the slot id (`generate.cpp:15457` sets it per active slot;
  `verify.cpp:4471` counts `keep[last_rows_[t]]`, `verify.cpp:4529` indexes `slots_` with it), `S ≤ 8 =
  last_rows_`/`last_pos_b_`' extent (`verify.hpp:441,498`; `kVerifyMaxT = 8`) and the Mac gate clamps to 4.
  With this, `commit_slots`' `keep[]` (`verify.cpp:4469-4473`, the path `--batch-mtp`-off Mac always takes,
  `generate.cpp:15565`), `note_never_rang` and the watchdog's `bwindow_note` (`verify.cpp:542`) name the
  true slots.
- **The shim nit (704's name)** — `engines/qfn/metal/include/metal_compat/cuda_runtime.h:67-78`: the switch
  now covers all seven `strata::gpu::Error` aliases plus the unknown default. Re-run here: a driver over
  every alias plus 999 prints `704 -> cudaErrorPeerAccessAlreadyEnabled` and every other name as before
  (`scratch/r4/name704.cpp`); `device_error_test` — the name's real consumer — passes in the Metal view
  through the shim AND in the CUDA view (which never sees the shim: `metal_compat` is only on the Metal
  target's include path, `engines/qfn/metal/CMakeLists.txt:59`).

## The brief's checklist, re-derived for this diff

- **Off Metal unchanged.** Every hunk in `verify.cpp` (93-97, 3839-3845, 4333-4353, 4478-4481),
  `conversation_state.cpp` (200-210, 214-219, 251-256, 285-300), `session.cpp` (376-395) and `generate.cpp`
  (4569-4581, 6027-6056, 20357-20372, 24952-24968, 25113) sits inside `#if defined(SAGUARO_GPU_METAL)` or is
  `on_mac`/`mac_batch`-gated. The gate chain off Metal keeps the base expressions in the base order
  (`batch_gate.hpp:17-25`: `batch==0 → !serve → <2 → [metal] → split_same`; the metal arm moved below the
  shared reasons and cannot fire off Metal); the two clamp arms are `on_mac`-only; the BADM line's two extra
  `%s` print empty off Metal (`generate.cpp:25113` — byte-identical bytes on CUDA, and `adm_ram`/`mac_solo`
  are exclusive by construction); the picture-wait block's conjunct fold and `slot_admit ? pump : batch_step`
  both collapse to the base code with `mac_batch=false`; `saguaro.py:5209-5217` keeps `--parallel` for CUDA
  exactly as before and refuses it only for maya-metal (its own warning line, `is_qfn_config` at
  `saguaro.py:2197`). CUDA-view syntax compiles of all four shared files: clean.
- **Byte-identical paths / the generated file.** Re-running `tools/saguaro/extract_qfn_engine.py` leaves
  `serve/qfn_engine.py` **byte-identical** (153 definitions; its `[saguaro]` prefix on the new line is the
  extractor's own `[strata] → [saguaro]` rewrite, `extract_qfn_engine.py:71`) and the worktree stayed clean.
  The engine never hand-edits the generated file.
- **Locks, threads, stdout.** No new engine mutex; the wait block's `in_mu` block around `adm_lines()` is the
  base shape with `batch_step()` outside its scope (`generate.cpp:20366-20370`), and `pipe_drain()` is a
  no-op when nothing is piped (`generate.cpp:16660-16664`). The server's solo branch uses two *separate*
  `with self.slot_cv:` sections (never nested) and releases `ctl` before the drain (`server.py:2699-2711`);
  `slot_cv` is a `threading.Condition` anyway. All protocol lines (`BADM`, `BT`, `BDONE`) are single
  `printf`+flush on the driver thread; the refusal lines go to stderr. `slot_admit` cannot turn on on the Mac
  (needs the pipelined groups of a layer split, `batch_read.hpp:97-103`), so the `pump()` branch is dead
  there and the server's `queued` path never sees a Metal engine.
- **State routing.** `conv_`/`slot_ss_` stay parallel (`window.cpp:629-633` init, `822-825` slots);
  `conv_of` (197), `use_main` (203), `reset_ss` (1782: main through `reset()` with the drafter's tails, a
  slot through its own `reset_conv`, an unregistered session through nothing). `qsa_owner_` keys exactly the
  addresses `owned()` hands out (`conversation_state.cpp:72` = `qsa_states + qsa_ord0 + j` ↔
  `window.cpp:745-749`), and slot sessions are checked equal in `qsa_ord0/max_cells` (`verify.cpp:3832-3838`),
  so `kv_pools` keeps base index semantics and the file tier / snapshots read the right conversation.
  `wcache_` keys are unique (shape part ≤ 1295, `* MAX_CONV + idx`, `window.cpp:58,1350-1351`); the lists are
  encoded while `cur_` points at their conv. `qowner_` (314, 1343-1348) reproduces `qdirty_` for one
  conversation and fixes the crossed one. `new_conv` (714) is init's allocation list verbatim (same MAXC/MB
  formula, `window.cpp:576` vs `717`; `A` is a plain `cx_->alloc` alias at `578`).
- **The F3 invariant, re-walked at all six fold sites.** `run` (1388), `prompt_chunk` (2503-2508), `pc_chunk`
  (prompt_chain.inc:136-139), `checkpoint_save` (1745-1751), `copy_running` (772-778) and `run_slot_rows`
  (850-857) all land a pending fold before their path can touch the shared `qkvL_/alL_/beL_/zL_/ydump_`;
  those buffers are written only by decode-window dispatches (`window.cpp:1026-1038`; the prompt uses its own
  `p.qkv`), a slot can never pend (T=1 → `commit(1)` skips the fold branch), and every solo entry pins conv 0
  (`window_run` 2886, `window_commit`, `window_copy_logits`, `prompt_run_rows` 2999, `mtp_prefill`,
  `mtp_draft`). The drafter keeps its own window-global buffers (`1933-1935`) — the B7/`--batch-mtp` refusal
  stands on that, with `--spec` beside slots now covered by the `run_slot_rows` flush.
- **Protocol/termination.** `BGEN/BQ/BRP/BRA/BT/BDONE/BSTOP`, `batch_step`, priorities and `pick_slot` are
  untouched; `nonfinite_in` reads the never-set `nf_mask_` → never fires on Metal;
  `verify_err_stuck_gpu` (`verify.cpp:522-530`) matches only `"did not finish within 5 s"`, which no
  `metal window:` string contains — no new path reaches `_Exit`; refusals are printed lines
  (`generate.cpp:24962-24966`, `20363`, the gate/clamp lines), never stubs.
- **Pictures/YaRN.** A picture *read* cannot interleave with slot windows: the serial-wait block covers
  `GENI`/`BGENI` too and steps the slots until they drain (`generate.cpp:20357-20372`); an admitted
  picture/YaRN conversation rides `BADM <slot> 0 solo` (`24952-24967`, `25113`) and the server answers it IN
  FULL on the solo lane after the drain (`server.py:2685-2713`) — the release/carry/prompt/`to_solo` shape
  mirrors the base `ram` flavour (`server.py:2665-2684`), cancel escapes at branch start and inside the wait,
  an engine restart ends the wait with its replaced busy-array, and the repeated refusal dance under
  continuous load is the behaviour the METAL.md note documents.
- **Tests exercise the change.** `batch_gate_test`'s Mac block asserts the LIFTED rule (2/4/8 stay on, the two
  shared reasons hold, `mac_slot_cap == 4`; `tests/program/batch_gate_test.cpp:21-34`) — it would fail
  against MP2's gate — and it is registered in ctest (`engines/qfn/CMakeLists.txt:360-362`). `window.cpp`
  itself cannot be compiled or run here (no Metal-C++ headers): Ken's two-curl check remains its compile-and-
  runtime regression test, standing from rounds 1-3.
- **No paths outside the repo, no secrets** in the added lines (grep; the only hit is a prior round's own
  sentence about that grep).

## What I ran here (one at a time, all CPU-only — no GPU was touched, per the brief)

- `engines/qfn/tests/program/batch_gate_test.cpp` → **16 checks OK**;
  `engines/qfn/tests/program/batch_read_test.cpp` → **ok**;
  `engines/qfn/tests/core/batch_rows_test.cpp` → **ok**;
  `engines/qfn/metal/tests/arena_budget_test.cpp` → **all passed**.
- `engines/qfn/tests/core/device_error_test.cpp`: CUDA view **ok**, Metal view through `metal_compat` **ok**.
- The shim-name driver over every alias (`scratch/r4/name704.cpp`): seven names correct, 704 →
  `cudaErrorPeerAccessAlreadyEnabled`, unknown → `cudaErrorUnknown`.
- `g++ -std=c++20 -fsyntax-only` of the four shared files in BOTH views (Metal through
  `metal_compat` with `-DSAGUARO_GPU_METAL=1 -DSTRATA_VERSION`; CUDA against the real
  `cuda_runtime.h` from `/usr/local/cuda-13.1`): `session.cpp`, `verify.cpp`, `conversation_state.cpp`,
  `generate.cpp` all clean — no scratch prologue.
- `py_compile` of `engines/qfn/serve/server.py`, `serve/qfn_engine.py`, `saguaro.py`: OK; the extractor
  re-run left `serve/qfn_engine.py` byte-identical; worktree left clean. Binaries/logs under `scratch/r4/`.
- Still not reproducible here (unchanged from rounds 1-3): the full `tools/qfn/build.sh` CUDA build — no
  `third_party/llama.cpp` checkout in this worktree (the script's own guard, `tools/qfn/build.sh:11-12`) —
  and `engines/qfn/serve/test_parallel.py` (`serve.turbo_live` absent at the base).
  `window.cpp`/`prompt_chain.inc` stay on the list only a Mac can retire.

## Left to Ken's Mac run / the manager (GPU — not runnable here)

1. **The F-1 regression test: the two-chat check** (`docs/METAL.md`'s section): rebuild, `--parallel 2`, the
   two curl streams, the four log lines (`batch_slots=2`, the state-sets line, `BADM <b> 1`, alternating
   `BT 0`/`BT 1`), `--bench`'s 2-chat row, the `--parallel 1` fallback. The first `BT 1` is `window.cpp`'s
   first compile-and-runtime check at once.
2. `--spec` drafting beside the two slots (F3's flush; F-1's PLE block runs on every slot row).
3. A picture request beside two busy chats: the refusal line, the patient drain, the answer IN FULL solo.
4. A RAM-pressure park: the slot zeroes its own set (round-1 F2 routing).
5. A slot conversation crossing the YaRN threshold at 262K+ (carried, MP4-neutral, untested territory).
6. The full `tools/qfn/build.sh` CUDA build + ctest on a host that HAS the `llama.cpp` pin, and
   `test_parallel.py` — neither exists in this worktree.
