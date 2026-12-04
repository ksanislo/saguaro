# Q5 - pictures in a Qwen4 split's MTP prompt pass - REPORT

Branch saguaro/q1-q5-split-pictures, base dev (aef295ff3). Per the plan: nothing here touched a GPU (no engine
run, no card test, no nvidia-smi); the build check compiled the CUDA sources with nvcc, the CPU logic test and
the two source checks ran on the host, and the card test is listed for the manager at the end.

## What was wrong

On a `--split-gpus N` Qwen4 config with `--mtp` and a picture request (`GENI` / `--vision`), the last card's
MTP prompt pass - the one that writes the MTP block's K/V for the prompt's cells, seeding every later draft -
did not take the picture rows:

- **Embeddings.** `forward_mtp` applies the picture rows with `if (map_on) k_put_rows(...)`
  (engines/qfn/src/qwen35/q36_engine.cu, the q4 branch). `map_on` is the *first* engine's flag: `chunk_pictures`
  set it there per prompt chunk, and `part_begin` clears every part's at each forward (q36_engine.cu:2462), with
  nothing ever setting it on a part. On the split, `process`'s q4 MTP branch called `M.mtp_prompt(...)` on the
  block's engine with `M.map_on` false, so the block's embedding pass embedded the prompt's `<|image_pad|>`
  cells as their plain token rows instead of the encoder's rows.
- **Rows and map.** Even with the flag, the block's engine had nothing to read: `set_images` copied the picture
  rows to the first GPU's `d_img` only, and the cell -> row map was staged per chunk into the first engine's
  `d_map` only (`h_map` -> `d_map`, chunk-local indices).
- **Positions were already right** (noted so the manager does not look for them): the prompt's forward hands
  every part `mtab_now` pointing at its own `d_mtab` (q36_engine.cu:4147), and `set_images` copied the same M-RoPE
  table to every GPU, so the block's rotary positions matched one card's.
- **The seeds were already right**: the MTP block's seeds are the trunk's residual rows (`x` on the block's
  engine, handed along the split), and the trunk's `embed()` put the picture rows into the residual on the first
  GPU before the hand-off - so only the block's own embedding pass was wrong.

The effect: the MTP block's K/V for a picture prompt's cells was written from the wrong embeddings, so drafts
after a picture prompt attended to a stale/misplaced block state and their accept rate collapsed (the plan's
"skip or mis-place"). The greedy text itself is decided by the verify windows, so answers stayed correct - the
damage was drafting.

A second, adjacent hole found while fixing it: `spec_step` (and the CLI's `--mtp` loop) call `M.forward_mtp`
directly on the block's engine, and the block engine's `mtab_now` - set by the prompt's last forward - was
never cleared after the prompt on a split (only the first engine's is, at the chunk's end). The first
speculative step after a picture prompt would have rotated the drafts at `d_mtab` cells past the prompt
(unwritten memory) instead of `cell + delta`. Fixed in the same pass (second commit).

## What changed

Two commits:

1. `bedb7e90d` - **the split's MTP prompt pass takes the picture rows exactly as one card does (same positions,
   same embeddings).** The cell -> row map becomes one table over the whole context, built by the new
   `q4ref::picture_map` (include/strata/qwen35/q4_ref.hpp:201 - the prompt's `cell_row`, `-1` after):
   - `set_images` builds it once per request and copies it to *every* engine's `d_map` (now `[ctx]`, was
     `[tmax]`), and - when the split has the MTP block - copies the picture rows to the block engine's `d_img`
     too (allocated there on first need, `img_cap` per engine);
   - every `k_put_rows` call site reads the table at the chunk's first cell (`d_map + p0`) instead of a
     chunk-local copy - the first engine's `embed()`, both `forward_mtp` branches (q4 and the qwen35 path), so
     one card's behaviour is unchanged row for row (`table[c0 + j] == img_map[c0 + j]`, `-1` skips, as the old
     `h_map` did);
   - `process`'s q4 MTP branch hands the block engine the chunk's `map_on` for the pass;
   - `chunk_pictures` no longer stages or copies anything per chunk (the per-chunk `h_map` pinned buffer and its
     H2D are gone - the table is written once per request, while the engines are idle, which also removes the
     pinned-buffer reuse race a per-chunk copy to another GPU's stream would have had);
   - `clear_images` clears the parts' `map_on` too.
2. `fa2f5af0b` - **the prompt pass ends the block engine's table with the pass.** The q4 MTP branch clears
   `M.mtab_now` (and `M.map_on`) after `M.mtp_prompt`, as one card clears its own flags at the chunk's end: a
   later draft's positions are `cell + delta`. (Kernels already hold the table pointers as arguments, so
   clearing the host members after the enqueue changes nothing already enqueued.)

No serve-side file changed: `serve/qfn_engine.py` (generated from engines/qfn/serve/server.py) is untouched and
needed no re-extraction; `engines/qfn/serve/server.py` was not modified.

## Files

- engines/qfn/src/qwen35/q36_engine.cu - the fix (members, `init`'s `d_map` sizing, `set_images`,
  `clear_images`, `chunk_pictures`, the four `k_put_rows` call sites, `process`'s q4 MTP branch).
- engines/qfn/include/strata/qwen35/q4_ref.hpp - `picture_map` (the table's one construction, shared by the
  engine and the test).
- engines/qfn/tests/core/qwen4_runtime_test.cpp - three checks pinning the table's semantics (the prompt's
  cells over the context with `-1` after; a chunk's window `table + c0` == the rows its cells take; a context
  shorter than the prompt keeps the prompt's first cells).

## Tests run and their results

Run one at a time, CPU only, on `/opt/llm/saguaro/.venv/bin/python` / the host toolchain; logs under scratch/:

- **qwen4_runtime_test** (the plan's CPU-logic module; built in the nvcc build dir below, run
  `scratch/build-q5/qwen4_runtime_test`): **ALL PASSED** (exit 0) - every pre-existing check plus the three new
  `picture_map` checks (scratch/qwen4_runtime_test.log).
- **nvcc build check, new build dir** `scratch/build-q5` (CMake + Ninja, CUDA 13.1 nvcc at
  /usr/local/cuda-13.1, `CMAKE_CUDA_ARCHITECTURES=75`, `-DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_BUILD_TESTS=ON`,
  ggml from the pinned llama.cpp 3cf03257f fetched shallow into `scratch/llamacpp`):
  `ninja strata_qwen35 qwen4_runtime_test` **exit 0** (scratch/build-q5.build.log; the follow-up commit
  rebuilt incrementally, scratch/build-q5.build2.log). `libstrata_qwen35.a` - the library holding
  q36_engine.cu - compiled clean; the only warnings in q36_engine.cu are the five pre-existing ones (lines 337,
  371, 2250, 3375, 3806 - none in the touched regions).
- **tools/check_hip_compat.py** `.`: **exit 0** - "every CUDA name and header the HIP build compiles has a
  mapping, no inline PTX, and no void* arithmetic" (scratch/hip_compat.log; re-run after the second commit).
- **tools/check_pre75.py** `.`: **exit 0** - 168 CUDA sources of the Pascal-tier engines, every sm_70+
  intrinsic guarded (scratch/pre75.log; re-run after the second commit).

The engine binary itself (`strata` / `strata-q36`) was not linked or run - no GPU, and the plan's build check is
the compilation of the touched sources, which `strata_qwen35` covers.

## Card tests left for the manager (GPU)

1. **The plan's card test - vision_smoke on `--split-gpus 2 --mtp 3`:** a Qwen4-35B-A3B config (the setup's
   shape for a runtime-path Qwen4 with pictures) whose engine args carry `--vision`, `--split-gpus 2` and
   `--mtp 3` (plus the `--mtp` folder or `--mtp-gguf`), then `tools/qwen4/vision_smoke.py --config <cfg>`:
   every item PASS (digits, shape, describe, followup, text). Then the same run on one card (the config without
   `--split-gpus`, or `--split-gpus 1`): **the same answers** (the smoke items, and ideally the same tokens -
   near-tie aware as split_check.py's rule). And **drafts accepted > 0**: the engine's per-request line
   "drafts accepted N of M" (q36_engine.cu's request() DONE report; the server's log carries it) with N > 0 on
   the picture request - before the fix the picture prompt's MTP state was wrong and the accepts collapsed.
   Build first with `tools/qfn/build.sh <new dir>` (or the manager's usual build) on the card box.
2. Optional sanity, text-only, that the fix changed nothing for plain splits: `tools/qwen4/split_check.py
   --model <shard1> --mtp 3` (greedy/drafts on 1 vs 2 vs 4 cards, near-tie aware) and
   `tools/qwen4/mtp_check.py --model <shard1> --mtp 3`.
3. Optional, the batch path (same `process` code, not covered by 1): a `--batch N` Qwen4 picture request
   (BGENI) on a MoE split with `--mtp`, drafts accepted reported.

## Open questions

1. **llama.cpp's own MTP + mtmd embeddings were not cross-checked.** The plan's spec is "exactly as one card
   does", and the one-card path (the `k_put_rows` in `forward_mtp`'s q4 branch, comment "a picture prompt's
   chunk: its rows") is what the fix mirrors. ref/upstream-llama.cpp carries no graph_mtp source (it is the
   GLM/delta-net reference set), so whether upstream's MTP block reads the mtmd embeddings at picture cells was
   not verifiable here. If upstream turns out not to, both the one-card and the split paths would want the same
   change - but that is a separate question from this plan.
2. **`SAGUARO_Q36_MTP_NO_PROMPT=1`** (the hang-bisection switch that skips the MTP prompt pass) leaves the
   block engine's `mtab_now` set after a picture prompt's forwards - the stale-table hole of the second commit
   survives in that debug mode (it degrades drafts by design, per its own comment). Clearing the parts' flags
   at every chunk's end (not just in the q4 MTP branch) would close it; left out to keep the change inside the
   prompt pass.
3. **The block engine's `d_img` VRAM is not counted** in `vram().take(...)` - as the first engine's `d_img`
   never was (pre-existing accounting). On a tight card the picture rows now exist on two GPUs; a picture of
   n rows costs n * n_embd * 4 bytes more on the last card.
4. **`process`'s single-cell path (n == 1) runs no MTP prompt pass at all** (pre-existing): a one-token prompt
   seeds no MTP K/V. A one-token prompt cannot carry a picture (picture_layout refuses a prompt ending in an
   image, and a lone `<|image_pad|>` is refused), so this never meets pictures - noted for completeness.
5. **The card test (item 1 above) is the real proof** - the fix is verified here by construction (the table's
   semantics pinned on CPU, the sources compile) and by reading, not on a card.

## Scratch (gitignored)

scratch/build-q5 (the build dir + its logs), scratch/llamacpp (the pinned ggml fetch), scratch/*.log (the test
and check logs). Nothing was written outside the worktree; no path outside it was read, listed or written
(the CUDA toolkit binary /usr/local/cuda-13.1/bin/nvcc was executed, as the plan's build check requires).