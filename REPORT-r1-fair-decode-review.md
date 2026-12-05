# Report — review of q36 "decode twins beside a read" (r1, fair-decode)

Reviewer: unattended coder. Worktree clean at detached HEAD `e9d3b25a2` (merge of
`saguaro/mac-q36-fair-decode` + `saguaro/dev`). No code changed, no GPU touched, no build run.

## What was reviewed

- `162cbce39` — q36: decode twins beside a prompt read. `engines/qfn/src/qwen35/q36_engine.cu`
  (+279/−55), `docs/SETTINGS.md`. A per-GPU "twin" engine (decode-sized buffers, own spill slots and
  page tables, high-priority CUDA streams) runs the decoding slots' pipelined windows on its own
  thread while a batched prompt read fills the cards. Gated by `SAGUARO_Q36_READ_BESIDE` /
  `_BESIDE_LANES` / `_BESIDE_GRAPHS`; created only for `serve_mode && moe_split && q4 && !hybrid &&
  n_sess > 1` with a ~1 GiB-free-VRAM heuristic (`q36_engine.cu:9181-9245`).
- `61ce84094` — readpipe_check beside arms. `tools/qwen4/readpipe_check.py`,
  `tools/qwen4/test_qwen4_tools.py`: `BESIDE_ARMS` = old / between / beside / beside-eager,
  `steady_rate` + `first_diff` helpers, `old` arm pinned to `SAGUARO_Q36_READ_BESIDE=0`.

Full analysis, findings with file:line and failing sequences, and the verified-safe list are in
`REVIEW-RESULT.md` (git-excluded by design).

## Verdict

**MERGE-WITH-NITS.** No correctness bug found: sessions read vs decoded are disjoint, the lock
protocol has no deadlock path, spill page tables/stamps and VMM growth are per-engine safe, the host
K/V copy is dual-written and always current, MTP seeds are ordered by `sync_streams`, and shutdown
joins the beside thread before `_Exit`. Five nits, two worth a follow-up:

1. [Medium] `kBesideAhead = 4096` (`q36_engine.cu:7635`): a slot producing more than ~4096+2·kVerify
   tokens during a long read (100K–250K, the feature's stated target) runs out of backed cells and
   stalls silently mid-read until the read ends. By design, no corruption, but it defeats "fair
   decode" exactly when reads are longest — suggest surfacing it or scaling the pre-grow.
2. [Low] Slots finishing during a read push `pending_saves` but `flush_saves` only runs from the
   serve thread's `window()`; if `n_active` hits 0 the saves wait for the next request — a wider
   `--session-dir` durability window than the pre-change path.
3. [Low] `readpipe_check.py:129-134` `first_diff` compares only the common prefix; a length mismatch
   between arms is not explicitly flagged.
4. [Info] Twin aliases `sess[0]`'s `conv/S/kv/kpool/ple_hist/hlast` "for shape"
   (`q36_engine.cu:3386-3388`); unused today, fragile for any future session-touching path on a twin.
5. [Info] Twin init can `std::exit(1)` (via `CK`) on a card that passes the ~1 GiB heuristic; an
   optional feature should skip gracefully instead.

## Tests run

- `cd tools/qwen4 && /opt/llm/saguaro/.venv/bin/python -m unittest test_qwen4_tools -v` →
  **12/12 OK** in 0.417 s (CPU only), including the 4 new `ReadpipeBeside` tests
  (test_arms, test_first_diff, test_old_baseline_shape,
  test_waits_for_warm_slots_and_a_full_window).
- No engine build: the change is LIVE on hardware (compile- and run-proven); a from-scratch CMake
  build was not attempted per the no-GPU/no-heavy-build constraint.
- No GPU tests run (none possible here).

## Open questions for the author

- Is the `kBesideAhead` stall acceptable for v1 (the `can_run` comment suggests it is deliberate), or
  should long reads scale the pre-grow?
- Should `flush_saves()` be called at `beside_stop` / end of `process()` to close the save-deferral
  window (finding 2)?
- For finding 4, prefer a loud guard or null pointers over the `sess[0]` alias?

## GPU tests left for the manager

- `tools/qwen4/readpipe_check.py --only beside` (needs a model + 4 T4s; default
  `--extra "--split-gpus 4 --mtp 3 --kv-resident 32768"`, `--answer 8000`): the beside-vs-old token
  comparison and the during-read rate report — this is what would empirically show findings 1 and 3.
- Full `readpipe_check.py` suite (`--only exact,speed,beside`) on the 4-T4 box.
- A long-read stress pass (≥250K-token read with `--answer` large enough to exceed
  `kBesideAhead + 2*kVerify` tokens) to reproduce finding 1, and BSTOP/BYIELD during a read to
  exercise the shutdown/deferral paths (findings 1–2).
- `kv_check` spill tests with the twin active (spill resolve path `q36_engine.cu:3900-3940`).