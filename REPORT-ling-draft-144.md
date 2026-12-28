# REPORT-ling-draft-144 - Ling's MTP drafter on the model host (unit 4 of docs/design/LING-ON-HOST.md)

Base `saguaro/q1-int-144` (213d969906). CPU only: no card, no engine, no model start. `ref/RULES.md` binds.
`saguaro-ling` is unchanged and stays the default; nothing of its draft loop is called or wrapped.

## Done

| # | The plan's step | Where |
|---|---|---|
| 1 | the MTP block's K/V and its ring of hidden rows as two declared state parts | `models/ling/ling_spec.hpp`: `mtp_kv` (per cell, the lat rows then the k_pe rows, one run a cell) and `mtp_h` (fixed, `kMtpRing` rows of `n_embd` floats), both on the block's card - the last of the split, where the engine loads the block (`state_parts()`, `PartIndex::mtp_kv/mtp_h`). They are ordinary parts: the store grows, windows, parks, checkpoints, saves and loads them (`ling_spec_test.cpp`'s `store_round` now writes both and reads them back after a save/load). |
| 2 | `Step.width > 1` through `step_window` / `commit_window`, the KDA state right after a partly accepted window | `models/ling/ling_host.cu`: `decode()` runs the engine's `step_window()` per row and writes every cell's logits into the host's window; `keep()` binds each row's state again and calls `commit_window()`. `models/ling/ling_window.hpp` is the bookkeeping with no device (the cells a row keeps, when the KDA rolls back, where the drafter's catch-up starts). |
| 3 | a `ModelDrafter`; the widths, the sampling and the acceptance are the HOST's | `models/ling/ling_draft.hpp`: `LingDrafter` over the engine's `mtp_draft()`, one proposal per row with that row's state and book bound first. `sizes_alone()` and `width_by_cost()` are false - the host's `DraftWidth` weighs the width. A row that refuses gets no drafts and the answer goes on (`runtime/sched/src/host_loop.cpp:1906`: "the drafter refused this step ... decoding without drafts"); only a drafter that cannot run at all fails the call. |
| 4 | on by default where the model has the MTP block and the plan has room; off by the host's usual switch | `drafter_on()` (`ling_spec.hpp`): the pack carries the block, `ModelConfig::drafter`, and the head card has room for it - Glimmer's rule (`models/glimmer/register.cpp:22`). The host sets `cfg.drafter = true` either way and `--draft 0` offers none (`app/model_host/host_main.cpp:861`), so the host's `--draft` is the switch. The load line says which of the three it is. |

### How the other families do it (quoted, as ref/RULES.md asks)

- **QFN** (`models/qfn/qfn_draft.hpp:31-60`, `qfn_draft.cpp`): the drafter is a `spec::ModelDrafter` the model owns,
  the row's state bound by the caller's `hold` before `propose()`, and a failure in `prompt_rows()` / `window_ran()`
  leaves that chat without drafts while the chat and the others go on (`qfn_draft.hpp:44-46`). Ling's is the same
  shape with the engine's own `mtp_draft()` behind it.
- **Glimmer** (`models/glimmer/register.cpp:22`): `with_drafter = cfg.drafter && p.has_drafter`, and the refusal path
  clears `caps.drafts` and truncates the parts (`:26-28`). Ling's `drafter_on()` adds the room rule; the clearing is
  the same.
- **NemoChonk**: no MTP drafter of its own on the host (its drafts are the runtime's lookup / suffix), so nothing to
  port there.
- **saguaro-ling's own rule for the KDA state after a partly accepted window**, quoted as the plan asks:
  `src/ling/ling_model.cu:6411` `k::kda_conv_rollback(l.conv_bak, q_buf, k_buf, v_buf, n_accept, H, c.kda_head,
  c.d_conv, l.conv_state, gp.s)` when `n_accept < W`, and only then `:6413` `k::kda_commit_window(kc_buf, vc_buf,
  g1_buf, beta_buf, l.state, l.state_tmp, n_accept, W, H, c.kda_head, gp.s)`. The family calls that same pair through
  `commit_window()`; a window every draft of which held needs no rollback.
- The drafter's catch-up over the ring: `src/ling/ling_model.cu:6496` (`mtp_draft`'s `lo = max(mtp_done_, max(0,
  base_pos - kRing + 1))`), which `ling_window.hpp`'s `ring_catch_up()` states.

### The engine's seat (src/ling)

- `HostState` gains the block's `mtp_lat` / `mtp_k_pe` / `mtp_hring`; `host_bind()` points them
  (`ling_model.cu:2780`), the ring is no longer allocated by the engine under the host (`:1952`), and
  `host_mtp_swap()` (`ling_model.cu:2806`) hands one conversation's drafter bookkeeping - the positions its K/V
  stands at and its accepted tokens - over per call, as `conv_bind()` does for the trunk's.
- The block's experts are priced before the pool is split (`moe_blob()`, `ling_model.cu:990`) and the card's booked
  pool gives them up first (`Options::host_mtp_slots`, `:1789`), so the plan and the engine agree on what the card
  holds instead of the engine taking what is free now.
- `seam::refusal()` no longer refuses the drafter under the host (`ling_host_seam.hpp:17`); `tests/ling_unit_test.cpp`
  pins the new behaviour.

## Not done / known gaps

1. **No card has run any of it.** Every line above is compiled and reasoned, not measured. The greedy-parity claim
   (the plan's "same tokens with drafts on and off") is the host's verify rule plus the engine's rollback; only a
   card run settles it (below).
2. **The block's prompt catch-up allocates outside the plan while it reads.** `mtp_prefill_prompt()` takes
   `P x 2E x 4 + P x 2E x 2 + P x E x 4 + P x E x 4` bytes with `cudaMalloc` for the call and frees them at its end
   (`src/ling/ling_model.cu:6446-6449`). It is booked now (`mtp_read_bytes()`, 20 MiB at a 256 chunk, 160 MiB at
   2,048) but the allocation itself is still the engine's, not the plan's memory - a card that is exactly full during
   a read can still fail there. Moving it onto the plan's memory is a follow-up.
3. **The block's experts are not in `ModelSpec::experts`.** They are booked as cache slots on the head card
   (`DevicePlace::cache_slots += n_expert`), which is what the engine's pool split reads; the planner's expert-tier
   report does not name the block. Honest, but the load line is the only place that says how many stood.
4. **One conversation at a time in `propose()`.** The engine holds one bound state, so a step of R rows asks R times
   (bind, draft, unbind). Correct, not fast; unit 6's "one forward for several rows" is where that changes.
5. **`keep()` runs after the step, before any move.** Between `decode()` and `keep()` the state stands at
   `pos + width` while `meta` says so; the host calls `keep()` at once (`host_loop.cpp:2053`) and a park cannot take a
   row with a step under way, but nothing enforces that order in the interface.
6. **No switch of its own.** ref/RULES.md asks for every change behind a switch, OFF until measured; the plan asks
   for it on by default where the model has the block and the plan has room. The plan wins here, and the host's
   `--draft 0` is the off. A card that must not load the block at all needs `--draft 0` *and* the host to stop
   setting `cfg.drafter = true` (an open question below).

## New card memory booked in the plan (Ling-3.2-air: `n_embd` 4096, `kv_lora` 512, `n_rot` 64)

| What | Where | Size |
|---|---|---|
| `mtp_kv.<chat>` | the head card, per conversation, per cell | 1,152 B a position FP16 / 672 B INT8 - the same figure `families/ling.py:78` already publishes for the block |
| `mtp_h.<chat>` | the head card, per conversation, fixed | 4.0 MiB (256 rows x 4096 x 4) |
| the block's weights | the head card | 0.055 GiB (`families/ling.py:95` `MTP_DENSE_GIB`) + its rounding |
| the block's own buffers | the head card | 0.29 MiB (`mtp_work_bytes`) |
| the block's read catch-up | the head card, during a read | 20-160 MiB by the prompt chunk (`mtp_read_bytes`) |
| the block's experts | the head card's cache slots | 512 slots at `max(max_blob, the block's blob)` |

The trunk's own booking is untouched; the 1.25 GiB headroom `families/ling.py:98` quotes already absorbed "optional
MTP dense+KV", so a card that ran `saguaro-ling --mtp` has the room.

## Tests run (CPU only, one at a time)

| Module | Result |
|---|---|
| `models/ling/tests/ling_spec_test.cpp` | **178 checks, 0 failed** (direct `g++`, and under CMake in the CUDA build) |
| `models/ling/tests/ling_draft_test.cpp` (new) | **31 checks, 0 failed** |
| `tests/ling_unit_test.cpp` | **ALL PASSED** (its seam-refusal check now pins that the drafter is *not* refused) |

**The test that fails without the change, shown:** with `drafter_on()` forced to false (the change taken out),
`ling_spec_test` fails 8 checks - the two parts, their sizes and card, the booking's three figures, the note, and the
two-card case. With `LingDrafter::propose()` changed to fail the whole call when one row refuses (the change taken
out), `ling_draft_test` fails 2 - `st.ok` and the row that kept its drafts. Both restored, both green.

## HIP and CUDA

- **HIP**: `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` configured once (737 entries in
  `scratch/hip-syntax/configure/compile_commands.json`); its full sweep was stopped after the configure, as the
  brief says. `-fsyntax-only` through the database's own commands on the three changed files that have a HIP part:
  `models/ling/ling_host.cu`, `src/ling/ling_model.cu`, `models/ling/register.cpp` - all OK, no warning.
  **No HIP part**: `models/ling/ling_spec.hpp`, `ling_window.hpp`, `ling_draft.hpp` (headers, compiled inside
  `ling_host.cu`), `models/ling/tests/ling_spec_test.cpp`, `models/ling/tests/ling_draft_test.cpp`,
  `tests/ling_unit_test.cpp` (none is in the configure's database), `models/ling/CMakeLists.txt`.
- **CUDA**: configured `scratch/build-cuda` with `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=
  /usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON -DMAYA_GGML_DIR=
  /data/llm/toolchains/llama.cpp-3cf03257`; built only the targets the change touches, `ling_engine` and
  `ling_model`, `nice -n 10 ninja -j 6` - **rc 0**. Nothing was run on a GPU.

## The card runs left to the manager

Build (T4 first, sm_75; the pair and the P40 after):

```
cmake -S . -B scratch/build-t4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON
cmake --build scratch/build-t4 -j 6 --target saguaro-model
```

Then, with a Ling-3.2-air GGUF that carries blk.42 (`--pack <gguf>`), one T4 first:

1. `./scratch/build-t4/saguaro-model --pack <gguf> --family ling --devices 0 --draft 0 --describe` - the parts and
   the booking: `mtp_kv` / `mtp_h` in the state, `caps.drafts: ["mtp"]`, the head card's line carrying the block.
2. `... --draft 3 --plan` - the plan fits with the block's weights, buffers and 512 expert slots booked.
3. `... --draft 3 --serve` and a chat: the load line says "the MTP block drafts", the done line's "drafts accepted
   x of y" is not zero, and the answer's text is **byte for byte** the `--draft 0` answer to the same prompt and
   seed (greedy). This is the plan's "same tokens with drafts on and off".
4. The same chat with `--draft 3` sampled (`temperature 0.8`, one seed): one seed, one text, run twice.
5. Two chats at once (`--parallel 2 --draft 3`): both answers whole, neither's drafts leaking into the other.
6. A chat parked in mid-answer (`--session-dir`, kill, restart, continue): the drafts' K/V and the ring come back
   with it and the answer continues from the right position.
7. A chat past 262,144 positions (`--max-context 524288`): the block's rows turn to the YaRN level with the trunk's
   and the answer stays whole.
8. `--draft 0` after all of it: no drafts offered, and the block's memory is the only difference.

## Open questions

1. **Should `--draft 0` skip loading the block?** The host sets `cfg.drafter = true` unconditionally
   (`host_main.cpp:861`, DRAFT-3's "the parts are in the layout either way"), so a Ling config that never asks for
   drafts still loads a 512-expert block and books its slots. For Glimmer's DFlash heads that is cheap; for Ling it
   is 0.055 GiB of weights and 512 expert slots. Changing it is a host-wide decision (it would change Glimmer and
   Mistral too), so it is left to the manager.
2. **The width.** `LingDrafter` offers `kWindow - 1 = 3` drafts and lets the host's `DraftWidth` weigh them;
   `saguaro-ling`'s own auto rule (a floor, a cumulative cut, a streak) is deliberately not ported. If the card run
   shows the acceptance too low at width 3, the family's `max_drafts()` is where a measured ceiling goes.
3. **`mtp_prefill_prompt`'s `cudaMalloc`** (gap 2): booked, but still outside the plan's memory.