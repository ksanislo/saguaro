# Hunt report — 1.4.3 QFN (qfn-143)

Base: `saguaro/q1-merge-142d`, tip `f637beddfd`, diffed against `v1.4.2` in
`engines/qfn/` and `runtime/`. CPU only: no GPU, no engine start, no `nvidia-smi`.
First-hunt findings #1 (`pic_place`/`restore_pics`) and #2 (expert RAM relief
timeout) are not re-reported, per the plan; the code paths they touched were
re-read and are guarded as described in the merge job's record.

## Proved findings

### 1. A window shrink breaks restore of a parked conversation — FIXED `c5e479b300`

What a user sees: a chat parked in RAM whose window is shrunk (elastic window
give-back under card pressure, `give_window` down to
`window_floor = 2 * (min(chunk, chunk_max) + draft + 2)`, `app/model_host/host_main.cpp:969`)
cannot resume from its parked copy on the next turn. The host falls back to
reading the whole prompt anew every retry until the window regrows, so a
memory-pressured multi-chat session silently loses its resume fast path.

`runtime/conv/src/store.cpp`, `Store::fill_views`: when the window shrank below
the parked split, the kept-host-tier branch copied `n` cells into VRAM but only
`n - tail` could fit the smaller region, so it copied the wrong `tail` cells
and `make_resident` then failed with `conv: part kv is larger than its region`.
Window 32 passed only because the slide left 28 parked cells, still ≤ 32.

How to show it (probe, now a regression test): window 64, 1000 cells written,
`park()` (kept_split 972), `resize_window(16)`, `make_resident` → 0 before the
fix, all 1000 bytes restored after it. Regression test in
`runtime/conv/tests/store_test.cpp` ("window shrink: restore after the shrink");
probe `scratch/probe_window_shrink.cpp` passes at windows 16 and 8.

Fix: the kept-tier branch now slides the oldest parked bytes into the kept
host tier (`host_reserve` + `copy_cells`), advances `v.split` by `n - tail`,
copies only the last `tail = min(n, reg.cells)` cells to VRAM, and recounts
after the copy loop. New in 1.4.3 (window elasticity is new).

## Unproven (reading only — no failing CPU proof)

1. **Async fence holds dropped on early-return / unsynced paths** (GPU paths,
   not provable CPU-only). `PeerExperts::adapt` and
   `RemoteExpertOpt::adapt` (`engines/qfn/src/core/peer_experts.cpp`,
   `remote_expert_opt.cu`) drop `fill_holds` when `fill_slot` fails before any
   stream sync; `take_back_chunks` (`engines/qfn/src/program/evict_experts.cpp`)
   drops its refill hold when `plumbing_.synced` reports not-synced, though its
   own comment says the copies may not have landed. A give-way flipping source
   offsets in that window could discard under a pending DMA. Needs a card and
   an instrumented source to prove.
2. **ReaderFence thread-exit hazard** (`engines/qfn/include/saguaro_qfn/core/reader_fence.hpp`):
   an overflow `Mark` release dereferences the issuing thread's `ThreadState`
   after thread exit; a slot `Mark` held when its issuing thread exits retires
   the slot for reuse, so a later release clears a new owner's depth. All
   call sites found are function-local on one thread; no cross-thread holder
   was confirmed.
3. **`Store::move_record_window` uses `windowed(i)` with the old `cfg_.window_cells`**
   (`runtime/conv/src/store.cpp`) instead of the target window. Only
   boundary-crossing (`max_cells`) cases are suspected; no corruption was
   found on inspection.

## Checked and sound

- `ReaderFence` epoch/fence protocol on its own; `TurnBases`
  (`wrote`/`captured`/`settle`/`same_as`) and `SessionDir`
  `dropped_seq`/`gapped`/`whole_on_its_way` lock handling (270 checks in
  `turn_save_test`, run by direct CPU compile).
- Metal `kv_fit` trim ordering; `fl_take` persist widening and per-stage
  `window_kv_take`; batch admission `persist_slot` widening.
- Logprobs: `candidate_score`/`lp_row_for` history handling;
  `encode_cached` picture-cache dedup; `host_plan::make_room_table` walk
  (table is rank-sorted, so the `break` at rank 8 is safe); `slot_take_after_save`
  wait/unsaved paths; `ForesightSwap` `src_hold` release sites; `give_saved_copies`
  `dirty`/`save`/`fetch` guards; `Broker::note_slot` dedup; `unified_drain`
  `pressed_`/`share_ok`/`roomy`.
- Logprobs all-`-inf` row yielding `-nan` is **not** a bug:
  `runtime/sample/tests/sample_logprobs_test.cpp:235-240` pins NaN as matching
  the DS4 reference, and NaN logits are correctly excluded by the
  `> -INFINITY` guards (probe `scratch/probe_logprobs.cpp`). A fix attempt and
  test were reverted.

## Verification

- CPU build in `scratch/build`: `store_test`, `host_loop_test`,
  `sample_logprobs_test`, `evict_experts_test`, `kv_grow_test`,
  `mac_facts_test`, `unified_drain_test`, `broker_test`, `relief_fence_test`
  pass; `turn_bases_test` and `turn_save_test` built directly with g++ and
  pass. `host_place_test` builds but aborts at `glimmer_cases` (missing
  `tiny-glimmer.gguf` fixture) before `window_cases()` — pre-existing in this
  checkout, not caused by this hunt.
- CUDA (sm_75, nvcc 13.1, `SAGUARO_QFN_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`):
  all changed production objects compile clean — `remote_expert_opt.cu`,
  `expert_source.cpp`, `peer_experts.cpp`, `remote_experts.cpp`,
  `session_dir.cpp`, `layer.cpp`, `generate.cpp`, `prefill.cpp`,
  `evict_experts.cpp`. Only a pre-existing partial-override warning.
- HIP: the fix touches only `runtime/conv/src/store.cpp` (host-only, no HIP
  part), so no HIP check applies to it. Branch HIP files were not re-run here;
  the merge-142d job reported HIP `-fsyntax-only` clean on its 9 changed
  production files.

## Owed on a card / other hosts (not run here)

- `host_place_test` `window_cases` (needs the glimmer fixture) and the full
  `saguaro-qfn` CUDA/HIP link.
- Metal `kv_grow_test` on a Mac; `evict_experts_test` take-back refill fence
  behaviour under real DMA.
- Proof or dismissal of unproven items 1–2 above, and any runtime check of
  the window-shrink fix under real card pressure.
