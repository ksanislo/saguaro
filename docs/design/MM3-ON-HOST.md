# MiniMax-M3.1-Flash (mm3) on the shared model host

State 2026-12-28: units 1 to 5 are written, not run on a card (see REPORT-mm3-host-143.md, REPORT-mm3-pictures-144.md and REPORT-mm3-dspark-144.md for what is proven). `saguaro-mm3` stays the default engine. The host's family is
`mm3` (`saguaro-model --family mm3 --pack <the pack folder>`: a pack is `mm3.txt` + `tensors.txt` beside the model's files, so
the family is named, not read from a GGUF header).

State 2026-12-28 (ports-server-144): the serve side is ported - a `saguaro-mm3` config runs on the model host with
`SAGUARO_MM3_HOST=1` (`serve/families/mm3.py`; the shared machinery is `serve/families/host_port.py`): every old setting
is translated to the host's own way or refused BY NAME (this file's open units are refused by name - tensor parallel,
drafters, BF16 K/V, the bench flags); a layout the host does not run yet falls back to `saguaro-mm3` with one log line.
`saguaro-mm3` stays the default (`DEFAULT_HOST` in `serve/families/mm3.py`, flipped after the card tests). Setup pairs
the MM3 build with a `saguaro-model` that carries the family (`HOST_FAMILY_TARGETS` in `saguaro.py`). No card has run
any of this.

## What today's files do, and who does it on the host

| Today | Lines | On the host |
|---|---|---|
| `mm3_main.cpp`: stdin protocol, queue, `--parallel` slots, stop / pause / wrap, sampling, DSpark verify, saved chats (`SlotStore`), parks, `INFO` / `VRAM` lines, profile file, `--calibrate-prefill`, `--ppl` | 3,157 | host (`runtime/sched`, `conv`, `serve`, `sample`), except: the two measuring modes (stay in `saguaro-mm3`); DSpark verify is the host's now (unit 5, below); the profile file is the family's (unit 3: loaded from and saved at `quiet()` to the settings' `profile` / `profile_out`) |
| `mm3_park.hpp`, `mm3_state_gate.hpp`, `mm3_slots.hpp`, `mm3_serve_wire.hpp`, `mm3_sample.hpp`, `mm3_cands.hpp`, `mm3_kv_host_growth.hpp`, `mm3_kv_relief.hpp` | 1,040 | host; they go when `saguaro-mm3` goes |
| `mm3_model.cu`: load, layer split, residency, pinned pool, promotions, CPU lane calls, the token / window / prompt paths, graphs, card pipeline; and K/V ring, elastic index keys, `state_save`, park jobs | 5,910 | family, through `Options::host_kv`; the second half of the list is the host's and is skipped in that mode |
| `mm3_kernels.cu`, `mm3_exl3.cu`, `mm3_gguf.cu`, `mm3_gv.cu`, `src/ds4/ds4_iq*` | 7,270 + ds4 | family, called as they are |
| `mm3_cpu*.cpp`, `mm3_lane_plan.hpp` | 790 | family (CPU lane) |
| `mm3_tp.cu` (tensor parallel, EXL3 packs, one chat) | 3,530 | unit 7 |
| `mm3_dspark.cu` | 761 | unit 5, written: the draft behind `ModelDrafter::propose`, its ring a state part bound per conversation (`models/mm3/mm3_runtime.cpp`); the layout and the draft's device bytes in `src/mm3/mm3_draft_ring.hpp`, read by both sides |
| `mm3_vision.cu` | 730 | unit 4, written: the tower behind the vision seat (`models/mm3/mm3_tower.cpp`), its facts without a GPU in `mm3_vision.hpp` |

## How it fits together

- `models/mm3/mm3_spec.hpp` reads the pack with the engine's own reader. The functions both sides count with are in headers
  without a GPU include: `mm3_sizes.hpp`, `mm3_kv_fmt.hpp`, `mm3_gguf_host.hpp`.
- State: five parts a card (`k`, `k_scale`, `v`, `v_scale`, `index`), one run a layer, INT8 K/V with rotated rows and BF16 index
  keys as today: 1,312 bytes a position a layer, 78,720 for the 60 layers. No fixed parts among these, so any K/V position can be
  rewound to (the DSpark ring, unit 5, is a fixed part of its own: recurrent, `rewind` 0).
- Placement: the engine's split rule (`split_layers`) over the cards' memory; the engine then loads exactly that split.
- Experts: a card's slots are the host's cache (`cache_slots`, a slot is the card's largest expert). Past them: pinned pool,
  CPU lane, then the files, as today. `give_way` / `take_back` move the coldest experts (needs CUDA's virtual memory; on AMD
  `give_way` answers 0). A card whose experts may be asked back runs no host-free layers and no graphs.
- Before each call `set_host_kv` seats the rows' memory in the engine's sequence slots; graphs are dropped when an address moved.
- Logits: the engine reads them to the host, so the window is host memory (`logits_dev` -1) and the host picks.

## The K/V window (unit 2)

- The runtime's store slides the window (as for Glimmer and NemoChonk): `[0, split)` in pinned RAM, `[split, ...)` on the card. The
  engine's own streaming keeps a ring plus a copy of everything in RAM; that ring is not used here.
- `KvHost::split` (ring 0) is the only new thing the kernels know: a key below `split` is read from the host rows. The card's
  pointers are given as position 0's, so writing and reading a card row is the same code as without a window.
- The four K/V parts are `Tier::both`. The index keys stay on the card (256 bytes a position a layer, 3.75 GiB for 262K over all
  cards): each token scores all of them.
- A prompt chunk first copies the host blocks it kept into gather slots (`kv_gather`, today's code): up to 2,048 blocks of 128
  positions, booked as `read_bytes`; blocks past the slots are read over PCIe. Without the wide read there are no slots. A token
  reads its blocks in place, as today.
- `split` and the pointers are part of what a captured graph holds, so a slide drops the graphs (once per half window).
- INT8 only; a BF16 cache with a window is refused by name.

Settings: the family's own (`ModelConfig::settings` - "chunk", "staging", "profile", "profile_out"; unit 3), the environment
where the config is silent (`SAGUARO_MM3_CHUNK` 1024, `SAGUARO_MM3_STAGING` 48, `SAGUARO_MM3_PROFILE` none, `SAGUARO_MM3_PROFILE_OUT`
never), as before.  The serve/ switch-over (unit 9) fills the config; until then the environment answers.

## Pictures (unit 4)

- The tower is the pack's own (no mmproj file): `describe()` serves the vision fact when the pack carries the tower's keys and a
  readable geometry (`src/mm3/mm3_vision.hpp`'s `vision_in_pack` / `vision_geometry` - the engine's `Vision` reads the same code,
  so the plan's loan and the tower's room cannot drift); `VisionSpec::in_pack` is the host's escape hatch (`picture_facts` keeps
  the fact without an mmproj).
- The loan: `vision_room_max` - the engine's carve for the largest picture (fixed part, two stage slots, the picture's scratch,
  cuBLAS's workspace, each piece 256-byte aligned), pinned by the family's test against a hand count.  Booked on the first card
  (`vision_loan_bytes`, D-031); the tower's `peak_bytes()` is the engine's own `room_bytes()`, and a drift says so, by name.
- `models/mm3/mm3_tower.cpp`'s `Mm3Tower` is the seat adapter: the request's IMG1 blob read by the family's own reader, each
  picture to the engine's `Vision::encode` (its room is the engine's lender's - the experts' staging slots - beside what the loop
  lent), one SVE1 record per picture.  `place()` is R1's order as this tower has it: the engine's card, no park, and **no CPU
  path** - a picture the room will not hold is refused, and that request alone ends.
- The read's pictures are seated as the engine's images at every prefill call (`ReadCtx::pictures` -> `Model::set_images`; the
  engine splices them at the image tokens' positions, intersected with each chunk), so interleaved reads carry the right rows.
- Known card-run check: the engine's lender (`lend_slots`) mutates the expert / staging slot table, and an encode can run while
  other rows decode - a forward starting during a lend can read slot memory being written (the old program was single-threaded).
  `SAGUARO_MM3_VISION_LEND=1` (the lender's room even when there is free memory) is the test switch for the card run.

## DSpark (unit 5)

- The switch (`draft_switch`, `mm3_spec.hpp`): `--draft` above 0 and the pack carries a DSpark draft this covers.  Off until a
  card measures it (ref/RULES.md).  One gate for the declaration and the load, so the plan and the engine agree.
- The ring is one fixed state part per conversation (`dspark_ring`: `bytes_per_cell` 0, `fixed_bytes` the ring, on the head card -
  the last stage), which `describe()` declares and the planner books `fixed_bytes` x rows with; the draft's own device bytes (its
  MXFP8 matrices and its taps buffer) are booked on the head card's work.  A pack without the draft serves text only, the note
  saying so.  The layout and the draft's bytes are in one CPU-safe header both sides read (`src/mm3/mm3_draft_ring.hpp`, as
  `hy4_state.hpp` does for Hy4's rings); the engine's `Draft` grows `external_ring`: it allocates no rows, and `bind_ring()`
  repoints every draft layer's K and V runs into one conversation's part.
- `models/mm3/mm3_runtime.cpp`'s `Mm3Drafter` is the seat: `propose()` runs each conversation's request on its own (the engine's
  `draft()` takes one at a time), binding that conversation's ring first and checking the part is the size and on the card the
  draft lives on.  A drafter error never ends an answer - one is said once to stderr, every request's count is zeroed, the step is
  made without drafts, and the drafter stays off until the next load (the engine's own context-feed failure, `draft_failed()`,
  turns it off the same way).
- Steps of width > 1 go row by row through `forward()` - its context feed is what keeps the ring fed, and `forward_rows`' batched
  path skips it - each row's W tokens at its position, its W logits at its window cell, the draft-then-verify-per-step flow the old
  program's DSpark loop runs (`mm3_main.cpp`'s rounds).  Without the drafter the step is width 1 and the batched path serves it as
  before.  `settle()` returns once the ring write behind a step is done, so the host may move, copy or free the ring without racing
  the card.
- Known card-run checks: the ring is recurrent (`rewind` 0), so a checkpoint or a saved chat rolled back past the reply start
  rebuilds the draft state rather than reading it - the ring's 64-token slack could serve a few positions back, left for a measured
  card.  And the draft's taps are written on the head card's stream: a tap layer off the head copies its output rows there
  (`copy_peer`), and the context feed is enqueued after an all-device sync, so `settle()` is the host's sync point before the ring
  moves - a card run with concurrent rows must check a step's bind / feed does not interleave with a neighbour's decode on the
  head's stream (the old program was single-threaded).

## What the host lacks for this model

1. (closed) **RAM for experts and for parked chats was promised twice**: `keep_bytes` was the whole `host_capacity` whatever the
   family pinned. Now `Placement::expert_ram_bytes` asks, the plan grants, `Model::expert_ram_held()` says what the family holds after `bind()`, and the store gets the rest (`chats_room`).
   The grant leaves room for the K/V host tier and for parking the chats the plan guarantees.
   NemoChonk reports its copies the same way.
2. (closed) **A family's own settings** (chunk, staging, profile): `ModelConfig::settings` is their place (a map the family names
   its keys in); mm3 reads "chunk", "staging", "profile" and "profile_out" from it, the environment where the config is silent.
   The serve/ switch-over (unit 9) fills them.
3. (closed) **`describe()` was not told whether the plan runs a window.** `ModelConfig::kv_window` says it: -1 while it is open (the
   gather slots below are booked for any context past 32K, 276 MiB a card at 262K), then the family is described again with the
   window settled, and without one the slots are neither booked nor allocated.
4. **Per-chat slots.** A lone chat's next step may land in another sequence slot after a neighbour leaves; harmless, but it
   drops the graphs.

## Units left, in order (each buildable alone)

2. **K/V window**: written, see below.
3. **Learned expert profile**: written (unit 3): load / save in the family (`quiet()` saves to the settings' `profile_out`,
   atomically, when routings moved), items 1 and 2 above in the host (item 2 closed by `ModelConfig::settings`).
4. **Pictures**: written (unit 4), see above: `Vision` behind `vision::Tower`, its room from the engine's lender; `set_images`
   from `ReadCtx::pictures`.  Not run on a card.
5. **DSpark**: written (unit 5), see above: its ring as a state part, `propose()` over `draft()`, steps of width > 1 row by row
   through `forward()`.  Not run on a card.
6. **Several stages at once**: `lanes()` / `begin()` / `finish()` over `pipe_tick`, and a read beside steps. ~800 lines.
7. **Tensor parallel** (`mm3_tp.cu`): needs its K/V shards as parts. ~2,000 lines.
8. **Logits on the head's card** with the device picker. ~150 lines.
9. The switch-over in `serve/` and `families/minimax.py` after the card gates; then the host's half of `src/mm3` is deleted.
