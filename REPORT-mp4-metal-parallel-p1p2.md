# MP4 (P1+P2) report — QFN on Metal answers several conversations at once

Plan: `PLAN-mp4-metal-parallel-p1p2.md` (Ken 11-30: "go ahead with steps 1 and 2, i'll test on the mac").
Audit: `ref/REPORT-mp1-metal-parallel-audit.md` (B1..B9, phases P1..P5).  Builds on dev after MP2 (the Metal
`--batch` refusal), which this phase lifts for the slot counts it supports.
Two commits: **P1+P2 code** (the window's state sets and the batch trio's Metal branches — the refusal still
stands at that commit, so the Mac behavior there is exactly MP2's) and **the lift** (the gate, the Mac
serializations, the test and the setup).

## What landed

### P1 — slot the Window (state only, no new MSL kernels) — commit 1

`engines/qfn/metal/src/engine/window.cpp`:

- **`struct ConvState`** (before the class, ~112): `gst_`, `ghist_[2]`, `kq_/vq_/ksc_/vsc_/tail_/dead_/pooled_`,
  `pleHist_`, `hp_`, `pend_fold_`, `last_head_`, `last_T_`, `last_tokens_`, `ple_hist_`, `last_norm_` — every
  per-conversation member the audit's B2 names — plus `idx` and `ss`, the session it answers for (its
  `ple_prev` is that conversation's PLE n-gram window, read in `run()`, advanced in `commit()`).
- **`Window` owns `std::vector<std::unique_ptr<ConvState>> conv_`**; `cur_` is the set the window being encoded
  runs on.  Slot 0 is cut in `init()` exactly where the old members were allocated (`new_conv(max_cells)` keeps
  init's `MAXC` round and the same `alloc`/`alloc_lazy` lines); `init_slots()` cuts one more per batch slot with
  the same lazy-K/V scheme sized by *that slot's session* `max_cells` (the engine checked it equals the stage's).
  State moves by **pointer binding**: `wcache_` keys the encoded window lists per conv as well as by
  (T, head, hp, fold, sel, mrope), so each conversation has its own dispatch lists bound to its own buffers —
  no memcpy swaps, the audit's B5 note honoured at this level (P3's one-window-with-S-rows stays future work).
- Every solo entry point pins `cur_` back to conv 0 (`use_main()` at `window_run`, `window_commit`,
  `window_copy_logits`, `prompt_run_rows`, `mtp_prefill`, `mtp_draft`), and `run_slot_rows` restores it when a
  step ends, so the prompt path keeps "one slot at a time" (slot 0) until P4, as the plan requires.
- `qdirty_` became **`qowner_`** (which conversation's selection `qids_` — shared scratch — holds): a
  short-context window restores the identity cell list whenever *any* conversation selected last, which two
  interleaved conversations now make possible.
- **`fold()` takes its `ConvState&`**; `reset()` resets the main set (+ the drafter's `mtail_/mdead_`, window-global);
  `checkpoint_save/restore` take the session and route to its set through `conv_of()`; `checkpoint_sizes` reads
  conv 0 (every set is carved alike); `vram_parts` sums all sets; `kv_pools` resolves the QSA state through a
  **`qsa_owner_` map** (a registered session's states → (its conv, layer ordinal), filled at `init` and
  `init_slots`) so the file tier, the snapshots and the slot copies read the RIGHT conversation's buffers —
  `conversation_snapshot.cpp`'s Metal `pools()/layout()/valid()` were already window-backed and needed no change.
- `Verifier::init_slots` (verify.cpp ~3833) has a Metal branch: keep `slots_`/`slot_sp_`, then
  `window_init_slots(metal_, slots, err)`; the batch staging (`mapped`, `arena_b_`) is CUDA's and is skipped.
- Checkpoint routing on the shared side: `conversation_checkpoint_save/restore` (conversation_state.cpp) pass
  `&ss` into the Metal hooks instead of `(void) ss`; `conversation_checkpoint_copy` (the
  `SAGUARO_SLOT_COPY_DIRECT` route) gets a Metal branch calling `window_checkpoint_copy` — it must not touch the
  session's own state buffers (on the streamed Mac they were given back by `purge_device_allocations`): the hook
  moves recurrence + committed history at its parity + PLE history + tails/dead + the pooled row the next token
  fills, and `to.ple_prev` follows the ids.  The default admission copy (`copy_to_slot`/`copy_from_slot`, env
  unset) needs nothing new: it is save+restore + `conversation_kv_save/restore`, and all of it now routes per
  conversation.

### P2 — interleaved single-token steps — commit 1 (code), commit 2 (the Mac path taken)

- **`Window::run_slot_rows`**: per row — that slot's `ConvState` → `run(1, tok, pos, head=true)` → the window's
  own head pick into `out[]` → `commit(1)`.  All inside one `batch_step`; `--batch-mtp` is off on Metal so a
  slot's row count is always one and the row is always kept.  On any failure `cur_` goes back to conv 0 and the
  error string names the cause (no stub, no `_Exit`).
- **`Verifier::run_slot_rows`** Metal branch: `window_run_slot_rows`, set `last_batch_`/`last_t_` for the
  protocol, `progress_at("decode")`.  **`commit_slot_prefixes`** Metal branch: the guard stands, then `return
  true` (the rows were committed per row).  `nonfinite_in` reads `nf_mask_`, which nothing sets on Metal →
  never fires (same as solo).  The server protocol, `batch_step`, priorities and `pick_slot` are untouched, as
  the audit says they can be.
- The Mac picks are greedy (the window has always sampled by its own argmax: `window_run(..., head_sampling_,
  ...)`), which is what P2's "sample with the window's own head pick" means; `slot_sp_` exists but nothing reads
  it on Metal.

### The lift + the scope v1 refusals — commit 2

- `include/strata/program/batch_gate.hpp`: the Mac arm no longer refuses `--batch` outright — `--serve` and
  `>= 2` stay, the layer-split reason cannot exist on one GPU, and a new `mac_slot_cap = 4` states the Mac's own
  cap.  `generate.cpp` (6016-6043): off Metal the chain is byte-identical (the two new arms are `on_mac`-gated);
  on Metal `--batch-mtp` is refused with one line ("the draft layer is window-global there; the N slots answer
  without drafting" — the audit's B7, P5) and `--batch > 4` is clamped with one line.
- Pictures: `picture_serial` is `true` on Metal (one shared M-RoPE table + one `mrope_` buffer: P5), and the
  serial-wait block that only ran with `slot_admit` runs on Metal too (`mac_batch = o.batch > 0`): a picture
  request waits for the decoding slots (stepping them), and `BADM 0` keeps a picture admission's answer on the
  main leg — the engine says which and keeps serving.  YaRN-re-rotated conversations (`ss.rope_level != 0`) are
  refused the slot the same way.  Off Metal none of this exists.
- `saguaro.py` (5209-5218): `--parallel` is kept in a **qfn** Metal config again (the other Metal engine,
  maya-metal/GLM, keeps MP2's refusal, now worded "this Metal build").
- `engines/qfn/tests/program/batch_gate_test.cpp`: the Mac arm of the test asserts the new rule — Metal
  `--serve --batch 2/4/8` stays on (8 is clamped by the caller, not switched off), the shared reasons hold,
  `mac_slot_cap == 4`; off Metal every shared check stands exactly as it was.  (The file now runs 16 checks: the
  Mac block is 6 checks where MP2's was a 16-entry loop, and the 10 shared ones carry over verbatim — the old 26
  was the *runtime* count, 16 Mac-loop + 10 shared.  The Mac block is the only one that changed.)
- `docs/METAL.md`: new last section "Qwen3.8-Flash-Next on Apple Silicon: two chats at once (MP4, 1.2.6)" —
  Ken's steps: rebuild (`./saguaro.sh --setup`), start (`./saguaro.sh --parallel 2`), the exact two-`curl`
  check, the log lines that prove both slots ran (`batch_slots=2`, "2 batch slots answer from their own state
  sets", `BADM <b> 1`, interleaved `BT 0`/`BT 1` to `BDONE`), the `--bench` 2-chat row, the fallback
  (`--parallel 1` / drop it), and the list of what still answers solo with the line each says.  (The header's
  stale "Qwen-3.8-Flash-Next is NVIDIA/AMD only" sentence, wrong since 1.2.5, was corrected in the same edit.)

## What was verified here (no Mac, per the plan)

- `tools/qfn/build.sh scratch/b-mp4` (nvcc 13.1, sm_75, tests ON): **OK**, and `ninja` all: 447/447 targets.
- `ctest -j1` (Tesla T4 host): **199/207 passed**.  The 8 failures (`gdn_rec_parity`, `pf_wmma_parity`,
  `resident_plan_parity`, `ple_parity`, `kv_window_parity`, `platform_memory_test`, `pool_tasks_test`,
  `pool_cores_test`) **do not link a single changed file** — `ninja` said "no work to do" for them with my diff
  stashed, and they fail the same way from the HEAD-built binaries (host-specific: T4/AVX-floor/NUMA).  The
  earlier `-j6` run's extra failures (incl. `conversation_snapshot_test`) were 16 GB GPU OOM churn, serial they
  pass.
- Targeted CPU tests, all OK: `batch_gate_test` (16 checks), `batch_rows_test`, `batch_read_test`,
  `batch_groups_test`, `batch_telemetry_test`, `conversation_{validation,snapshot,cache,file,transfer,
  memory,copy_streams,split_failure}_test`, `slot_{sizing,grid,persist,idle}_test`, `host_gate_test`.
- `python3 -m py_compile saguaro.py` OK.
- Off Metal the code is unchanged where it counts: the `#if defined(SAGUARO_GPU_METAL)` branches compile away;
  the `batch_gate` chain's CUDA arms are the old expressions in the same order; `verify.cpp`'s CUDA batch trio
  bodies are untouched below their branches.

## The Metal lines that could NOT be compiled here (plan item 2)

Everything in the two Metal files and every `#if defined(SAGUARO_GPU_METAL)` arm listed above.  Specifically:

- `engines/qfn/metal/src/engine/window.cpp`: the `ConvState` struct; `new_conv`, `register_owner`, `reset_conv`,
  `copy_running`, `init_slots`, `run_slot_rows`, `checkpoint_copy`; the rewritten `fold`, `checkpoint_save`,
  `checkpoint_restore`, `reset`, `checkpoint_sizes`, `commit`, `run` (key, `qowner_`, `cur_->ss` PLE block,
  `fold(*cur_, ...)`), `finish`, `layer`, `ple_cpu`, `kv_pools`, `vram_parts`, `copy_logits`, `mtp_encode`-adjacent
  bindings, `prompt_chunk`; the new free functions `window_init_slots`, `window_run_slot_rows`,
  `window_checkpoint_copy`, the changed `window_checkpoint_save/restore` signatures and the `use_main()` calls;
  the class's new members.
- `engines/qfn/metal/src/engine/prompt_chain.inc`: every `cur_->...` in `pc_chunk` and the `fold(*cur_, ...)` call.
- `engines/qfn/src/core/verify.cpp`: the `init_slots` Metal return, the `run_slot_rows` Metal branch, the
  `commit_slot_prefixes` Metal return, the two hook declarations.
- `engines/qfn/src/core/conversation_state.cpp`: the `save/restore` hook declarations with `ss`, the
  `conversation_checkpoint_copy` Metal branch, the `&ss` pass-throughs.
- `engines/qfn/src/program/generate.cpp`: the `on_mac && batch_mtp` / `on_mac && o.batch > mac_slot_cap` arms,
  the Metal `picture_serial`/`mac_batch` definitions, the `(slot_admit ? pump(true) : batch_step())` wait line,
  the Metal `BADM` picture/YaRN refusal.

They were written against this file's own patterns (every touched function kept its shape; the state edits are
renames through `cur_->`/a local `ConvState&`) and re-read hunk by hunk; `git stash`-controlled CUDA builds
prove the shared files compile and the shared tests still pass.  Nothing here has ever been compiled by a Metal
compiler — that is Ken's first step.

## Risks Ken's run should watch (said plainly)

1. **`wcache_` per-conv keys**: the lists were encoded while `cur_` pointed at their conv — if a cached list
   ever shows another conversation's tokens, a `SAGUARO_METAL_TRACE` window line names the position/token pair
   and the key math (`* 8 + idx`) is the first place to look.
2. **Two conversations crossing 2051 cells apart in length**: the `qowner_` identity restore is the new code
   path; a wrong answer only for the SHORTER conversation while both run points there.
3. **Slot copy cost**: the default admission route is save+restore through host memory (`conversation_kv_save`
   copies `upto × ~1 KB × 12 layers` twice) — for very long admissions `SAGUARO_SLOT_COPY_DIRECT=1` takes the
   direct memcpy route (now window-backed on Metal); neither was measured here.
4. **A slot conversation that later crosses the YaRN threshold**: `slot_yarn` can call `yarn_move` whose
   re-rotation kernels are stubs on Metal — this is MP4-neutral (solo hits the same stub past the threshold),
   but a Mac batch run at 262K+ contexts could meet it; the refused admission of an already-rotated
   conversation keeps the common case clean.
5. **Memory**: a second set is ~122 MB eager + 12.4 KiB/token lazy (audit §5).  The slot *sessions'* device
   carves are given back by `purge_device_allocations` exactly as the solo one's already are — on the streamed
   path only; a non-streamed Mac run keeps them resident (unchanged behavior, just ×slots now).

## Not done (by the plan)

P3 batched rows (one window, S rows), P4 reads beside the slots, P5 per-slot drafters/parking — the audit's
phases.  `--batch-mtp`, pictures and YaRN conversations answer solo (said); anything unsupported ends with a
printed line, never a stub `_Exit`.
