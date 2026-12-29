# Hy4-Flash on the shared model host

What today's engine (`src/hy4/`, target `maya-hy4`, program `saguaro-hy4`) does itself, who does it on
`saguaro-model` (`app/model_host`), what the host lacks for this model, and the units left.
The pattern is `docs/design/QFN-ON-HOST.md`: the family owns weights, kernels and the step; the host owns the queue,
the chats, the saves, the memory plan, the give-way, the picks and the stop.

Today's engine stays the default. The host path is off until it is measured on a card: `SAGUARO_HY4_HOST=1`.

State 2026-12-28 (ports-server-144): the serve side is ported - a `saguaro-hy4` config runs on the model host with
`SAGUARO_HY4_HOST=1` (the same name the family's own C++ gate reads, so the translated config carries it): every old
setting is translated to the host's own way or refused BY NAME (this file's open units are refused by name - several
cards, drafters, the K/V streaming path); a layout the host does not run yet falls back to `saguaro-hy4` with
one log line. `saguaro-hy4` stays the default (`DEFAULT_HOST` in `serve/families/hy4.py`, flipped after the card
tests). Setup pairs the Hy4 build with a `saguaro-model` that carries the family (`HOST_FAMILY_TARGETS` in
`saguaro.py`). No card has run any of this. Pictures are served now (unit 7, `hy4-pictures-144`, section 8): the
pack's own vision tower behind the host's `vision::Tower` seat, `--vision` the host's way, still off until a card
run measures it.

State 2026-12-28 (hy4-joined-144): the family's joined pass - a step's rows, several chats', in ONE window over the
conversations' memory each (the engine's `forward_rows`), a chat alone the same path at its full speed - is behind
`SAGUARO_HY4_HOST_JOIN=1` (off until measured on a card; unit 3's `SAGUARO_HY4_ROWS=1` enables the same pass). With
the drafter on, the rows run one after the other whichever switch is on: the engine's `forward_rows` refuses the
drafter's hring, so the joined pass cannot carry the drafts. `REPORT-hy4-joined-144.md`.

## 1. Who does what

| Today (`src/hy4/`) | On the host |
|---|---|
| `hy4_main.cpp`: stdin protocol, READY, requests one at a time | `runtime/serve` (wire 3) + `runtime/sched` |
| `hy4_main.cpp`: sampler, penalties, stops, think budget | `runtime/sample`, `host_loop.cpp` |
| `hy4_main.cpp`: saved conversations (`hy4_conv.hpp`, `state_save` / `state_load`, slots) | `runtime/conv` Store: parts as bytes |
| `hy4_snap.hpp`: restore points of the rings in pinned RAM | the Store's checkpoints (the fixed parts whole) |
| `hy4_elastic.hpp`: K/V reserved, backed as a chat writes | the Store's growth of the per-cell parts |
| `hy4_plan.hpp` + `plan()`: what fits, F16 / 8-bit rows, experts' share | the host's planner sizes the cards from the family's `Placement`; the engine's plan stays the check behind it |
| `kv_give_experts()`: experts give way to a growing chat | `Model::give_way` / `take_back` (unit 4) |
| `load_layer()`, `mat()`, `scratch()`: weights, buffers | the family (called, not copied) |
| `window()`, `attn_core()`, `experts...`: the step | the family (called, not copied) |
| `hy4_lane.cpp`: routed experts on the CPU | the family |
| `hy4_tp.cpp`, layer split, `HY4_PP` | the family (unit 5) |
| MTP block, DFly2 drafter | the family behind `spec::ModelDrafter` (unit 6) |
| `hy4_vision.cu` | the family behind `vision::Tower` (unit 7) |

## 2. The conversation's state

The engine holds one conversation in its layers (`Layer::kv / pooled / ivg`) and in `Impl::end / ring_lo / tokens`.
On the host the Store owns those bytes and a call points the layers at them (`Model::bind_state`).

| Part | Tier | Size | Layout |
|---|---|---|---|
| `latent` | vram, per position | row bytes x indexed layers | one run an indexed layer, a row a position: the normed `kv_cmpr`, then the rotated `k_pe` (`Geo::kv_row`), F16 or 8-bit (`kv_rb`) |
| `ix_pool` | vram, per position | `ix_dim` x 4 (2 with 8-bit rows) / `ix_kpool` x indexed layers | one run an indexed layer, a row a complete group of `ix_kpool` positions |
| `rings` | vram, fixed | see below | per layer in order: a sliding-window layer's latent rows, an indexed layer's value and gate rows; row = position % ring |
| `tail` | host, fixed | 32 | the last 8 token ids, position p in slot p % 8: the Engram n-gram table is looked up by the tokens before a position (`tokens[p - s]`, s < `ngram` <= 8) |

- The pools' rows are per GROUP: a run of C positions holds C / `ix_kpool` whole rows from its start. The Store grows,
  parks and saves a run by its used positions, which cover every complete group; an incomplete group has no row yet
  (it is pooled from `rings` when it completes). So a size that is no multiple of `ix_kpool` is harmless.
- One header says the layout for both sides: `src/hy4/hy4_state.hpp` (the engine binds by it, the family declares by it).
- Ring rows = window + max(slack, chunk) (`hy4_model.cu`, `ring = ...`). Today's slack is 16384 positions because a
  rewind reads the ring. The host copies the fixed parts whole at every checkpoint, so its slack is one chunk.
  `ModelSpec::rewind` stays 0 until a card run has shown a rewind (the slack would serve up to one chunk).
- `hring` (the trunk's last states) is read by the drafters only: unit 6 makes it a part, with the MTP block's rows
  (`hring`, `mtp_latent`, `mtp_pool`, `mtp_ring` beside the conversation's four, `parts_of(true)`). Its absence is a
  refusal of the drafters, not a silent zero. The MTP drafter is on (`--draft`, off until measured on a card); DFly2
  waits for a part.
- `mtp_done` - the drafter's mark, the block's rows valid up to it - rides the conversation's `SeqView::mark`, the slot
  the Store carries through parks and saves (QFN's RoPE level rides the same one). `snaps`, `imgs`, `df`: restore
  points, pictures. Off on this path.

## 3. What the host lacks for this model

1. **Routed experts in RAM or on the drive.** The planner sizes a card's expert slots (`DevicePlace::cache_slots`), but
   this engine's unit is a share of EVERY layer (`Options::vram_experts`), not a list. The adapter turns the slots into
   the share, rounded down. A per-layer list needs the engine's placer (unit 4).
2. **The CPU lane's RAM.** `DevicePlace::host_bytes` carries the pinned staging (`hy4_scratch.hpp` `pinned_bytes`). The
   mapped model file (43 to 90 GB, plus the n-gram table) is page cache; the host has no line for "wants to stay cached".
   Said in the placement's notes only. The lane's 4-bit copies need `Placement::expert_ram_bytes` (the ports' merge).
3. **A step of several chats.** The engine's `forward()` runs one conversation; `forward_rows()` (unit 3, built here)
   runs a step's rows in one window over the conversations' memory each. The family's joined pass - a step's rows,
   several chats', in one window, a chat alone the same path at its full speed (hy4-joined-144, as the other host
   families run it: ik2's `SAGUARO_IK2_HOST_JOIN` path, ds4's engine window) - is behind `SAGUARO_HY4_ROWS=1` (unit 3's
   own switch) and `SAGUARO_HY4_HOST_JOIN=1`; the adapter's default still runs the rows one after the other until a
   card run measures either (off until then). With the drafter on, the rows run one after the other whichever is on:
   the engine's `forward_rows` refuses the drafter's hring (unit 6), so the joined pass cannot carry the drafts.
4. **Reads beside decode.** `reads_beside()` stays false: one scratch, one stream.
 5. **Logits on the card.** `forward()` copies the logits to the host by default; with `logits_dev` (unit 2, built
    here) the copy stays on the card and the placement says `logits_dev`, so the host picks on the head's card. Off
    until a card run measures `SAGUARO_HY4_DEV_LOGITS=1` (the placement then says `logits_dev = -1`, the host picks on
    the CPU).
6. **A pack that is a folder.** `family_of()` opens `--pack` as a GGUF. The Hy4 pack is a folder (`hy4.txt`,
   `tensors.txt`, `engram.bin`): start with `--family hy4`. A Hy4 GGUF is recognised by its architecture and described
   from its header; binding it needs the packed folder and says so.

## 4. The units

Each at most about 2,000 moved lines, each builds alone.

| Unit | What | State |
|---|---|---|
| 1 | `models/hy4/`: spec, reader (folder and GGUF header), placement, registration, CPU tests; the engine's external state (`Options::external_state`, `Model::bind_state`); load, prefill and decode of one chat on one card | this branch, see `REPORT-hy4-host-143.md` |
| 2 | the logits left on the card in the host's window; the stop flag between chunks | this branch, see `REPORT-hy4-rows-144.md` (`SAGUARO_HY4_DEV_LOGITS=1`, off until measured on a card) |
| 3 | rows of several chats in one step: `forward_rows()` over (chat, position) rows; `attn_core` takes the state a row | this branch, see `REPORT-hy4-rows-144.md` (`SAGUARO_HY4_ROWS=1`, off until measured on a card); the family's joined pass - the same window behind `SAGUARO_HY4_HOST_JOIN=1` too (hy4-joined-144) |
| 4 | `give_way` / `take_back` over `kv_give_experts`; the placer driven by the host's slots; `HY4_HOT` in `quiet()` | this branch, see `REPORT-hy4-give-144.md` (`SAGUARO_HY4_GIVE_WAY=1`, off until measured on a card) |
| 5 | several cards: the layer split first (parts per card, `StatePart::dev`), then tensor parallel | open |
| 6 | the drafters: `hring` as a part, the MTP block's rows as parts, then DFly2 | this branch, see `REPORT-hy4-draft-144.md` (the MTP drafter, `--draft` the switch, off until measured on a card; DFly2 waits for a part) |
| 7 | pictures: `hy4_vision.cu` behind `vision::Tower` | this branch, see `REPORT-hy4-pictures-144.md` (the pack's own tower behind the host's seat, `--vision` the host's way, off until measured on a card) |
| 8 | 8-bit rows picked by the host's plan (F16 where the context fits, as `--kv auto`), K/V streaming to RAM as `Tier::both` | open |
| 9 | `families/hy4.py` and the setup start `saguaro-model`; `hy4_main.cpp` retires after the card gates | open |

## 5. Decided here, with the source

- One engine, no second copy of kernels: the family library links `maya-hy4`'s own objects without `hy4_main.cpp`.
- State pointers bound per call: the shape of `models/ds4/ds4_runtime.cpp` (`seq_bind` before `feed`), with the bytes
  in the Store instead of the engine. Invented here: `bind_state`'s argument list.
- The warm-up of `Model::load` runs forwards over the caches; on this path there are none at load, so it is left out
  (as `SAGUARO_HY4_NO_WARMUP`): the first request pays the kernels' first launches.

## 6. Unit 4 in detail: experts give way to growing chats (built - this branch)

Built behind `SAGUARO_HY4_GIVE_WAY=1` (off until measured on a card): item 1's preferred shape (the blocks behind one
reserved range, no kernel change), `Model::give_vram` / `take_vram` (items 2-3), the family's `give_way` / `take_back`
/ `quiet` (item 4 - `quiet`'s `answered` + `idle` and `bind_state`'s settle of a pending window are ungated: HY4_HOT's
bookkeeping over several chats is correct with or without the blocks), the load's reserve at the first cells (item 5),
the refusals (item 6) and the tests (item 7, the card run left to the manager).  `REPORT-hy4-give-144.md`.

Before the unit the family kept the defaults (`give_way` and `take_back` returned 0), so the chats' full context was
kept out of the experts at the load (`hy4_family.cpp` bind: `reserve_gb` + state + half the largest part). Correct, but
a long context nobody uses costs experts on the card. The unit makes that room lent. Source of the design: QFN's
give-way (`engines/qfn/src/program/evict_experts.hpp`), then this engine's own `HY4_KV_GROW` (`grow_set`), which
already moves slots both ways between answers.

1. **Blocks that can go back.** Today a layer's experts are one allocation and `Impl::give_way` frees whole layers for
   good and turns `HY4_HOT` off. New, external path only: a layer's slots in blocks of B slots, each its own allocation,
   slot -> block through a table. Invented: the block (64 MiB or one layer's slots, whichever is less).
   The kernels take one base and a stride a layer (`SetArgs::wbase`, `l.experts`), so either the blocks are mapped
   behind one reserved range (as `kv_grow_vmm` does for the rows; preferred, no kernel changes), or this unit stops here.
2. **`Model::give_vram(bytes)`** (engine): `settle`, then the blocks with the least routed experts (`hot.score`, else the
   profile's order) from the layers' ends: move a wanted expert into a lower free slot first, set `slot_of` to -1, upload
   the map, unmap. Returns the bytes freed. `HY4_HOT` stays on. The same for a layer that is wholly on the card: it has
   no lane rows yet (`partial()`), so `cex.init` runs for every layer at the load on this path, and the staging slots are
   always booked (they are).
3. **`Model::take_vram(bytes)`**: whole blocks only, at most the load's count; map, fill with the most routed lane experts
   through `h_stage` (the copy loop of `grow_set`), upload the maps last. A failed map ends it, with what it has.
4. **Family**: `give_way(dev, bytes)` and `take_back(dev, bytes)` call them for the one card, 0 for another. The host calls
   both from the loop's thread between steps (`host_loop.cpp`), never inside a forward. `quiet()` calls `answered(end)` and
   `idle()` (`HY4_HOT`'s swaps). `HY4_HOT` counts a window's routes at the next forward by position (`hot_settle(pos0)`),
   so with several chats the pending window must be settled when `bind_state` names another conversation.
5. **The load**: with the give-way on, bind reserves only the chats' first cells (`StoreConfig::initial_cells`) plus the
   fixed parts, not the full context. Behind `SAGUARO_HY4_GIVE_WAY=1`, off until measured; one load line says both sizes.
6. **Refusals**: `SAGUARO_HY4_PSTREAM` and the GPU fetch copy into blocks: both stay off on this path (they are).
7. **Tests without a card**: the slot and block arithmetic as a header (give, take, give more than there is, the maps a
   permutation, never an expert without a slot and without a lane row); a fake family in `host_loop_test` that is asked
   while a chat grows. **On a card**: one chat grown to 200K beside a full card, answers equal to a load whose experts
   were fewer from the start only up to rounding (an expert's sums differ between the card and the lane).
 Size: about 350 lines in the engine, 60 in the family, 200 of tests. No change to `saguaro-hy4`.

## 7. Unit 6 in detail: the MTP drafter (built - this branch)

Built behind `--draft` (the host's switch, `cfg.draft`; default 0 - off until measured on a card); no new `SAGUARO_*`
is read, so no line joins `config/env_reads_allow.txt`. `REPORT-hy4-draft-144.md`. The drafter is the family behind
`spec::ModelDrafter` (the table at the top): the engine's MTP block proposes, the host verifies, picks and keeps. DFly2
waits for a part (its state is not a part yet); this unit is unit 6's first half.

Before the unit the engine's `Model::draft` existed but nothing on the host path called it: `hring` and the MTP block's
rows were not state parts, the mark had nowhere to ride, and a width > 1 window had no rollback. The unit makes the
drafter's state conversation-owned and the window exact.

1. **The state rides the view** (`src/hy4/hy4_state.hpp:90`). `StateView` gains `mtp_done` (the mark - the block's rows
   valid up to it, contiguous from 0), `text`/`text_n` (the conversation's tokens beyond the tail's 8). The mark rides
   `SeqView::mark`, the slot the Store carries through parks and saves (`runtime/conv/src/store.cpp:1159`, `:1211`,
   `:1603`, `:1700`, `:2085`) - the same slot QFN's RoPE level rides (`models/qfn/qfn_host_engine.cpp:323`,
   `kv = want ? 1 : 0`). The text rides the view because the engine's own `tokens` hold only the tail's 8 after a bind,
   while the block's catch-up rows read `tokens[q]` for `q` in `[mtp_done, pos)` - a gap of up to `W-1` after a verify
   and up to the ring's reach after a restart - and zeros there corrupt the block's pooled keys.
2. **The engine binds and catches up** (`src/hy4/hy4_model.cu`). `bind_state` (`:13927`) binds the drafter's parts
   (`hring`, the block's `kv`/`pooled`/`ivg`) when the MTP block is loaded, fills `tokens` from the view's text and sets
   `mtp_done` clamped to `pos`. `Model::mtp_catch_up(upto)` (`:13995`) advances the block's rows to a bound
   conversation's end - idempotent below the mark, refused beyond the text's reach - so the mark the Store carries says
   exactly what the block's rows hold. `forward_rows` (`:14970`) refuses a drafter's bind (`:14982`): the batched
   window's `store_rows` would write several conversations' states into one `hring`, so with the drafter on the step's
   rows run one after the other (mm3's precedent, `models/mm3/mm3_runtime.cpp:220`).
3. **The family's drafter** (`models/hy4/hy4_draft.hpp`). `Hy4Drafter::propose` (`:46`) seats the row's state
   (`seat_view`, `hy4_run.hpp:23`), binds, asks `Model::draft` (`hy4_model.cu:15076`) for `W` drafts, writes them and
   their probabilities out, raises the mark to `pos + 1` and keeps the request's tokens in the `DraftBook`
   (`hy4_run.hpp:72`, keyed by conversation). A drafter error never ends an answer: it is said once, every count is
   zeroed and the drafter stays off until the next load (mm3's shape, `mm3_runtime.cpp:41`).
4. **The window and its rollback** (`models/hy4/hy4_run.hpp`). `run_window` (`:170`) runs the row's `W` tokens and
   commits nothing (the tail and the mark stay - the host picks yet). `keep_window` (`:197`) commits the kept cells:
   their tokens into the tail and the book, the conversation bound at the kept end, `mtp_catch_up` to it and the mark to
   it. A row count or width mismatch is refused before anything moves.
5. **The gate** (`models/hy4/hy4_spec.hpp:210`). `draft_on` - asked (`cfg.drafter && cfg.draft > 0`) and the pack
   carries the MTP block as an indexed layer (`mtp_block`, `:184`; every Hy4-Flash pack's is, `tools/hy4/pack_gguf.py`)
   - else why, by name, text only (mm3's shape). Bind no longer refuses `--draft`; a pack without the block serves text
   only and the placement's note says why.
6. **Tests without a card** (`models/hy4/tests/hy4_spec_test.cpp`, 191 checks): the drafter proposes twice at width 2
   with the mark and the text riding the view, `run_window` binds and forwards the rows one at a time, `keep_window`
   catches the block up to the kept end and puts the mark there; beside several chats each conversation's mark and book
   stand through the other's; after park and restore a fresh engine over the restored mark proposes with the gap empty
   (and the restart that zeroes the mark proposes over the whole context); after a give-way the chat's mark and book
    stand. Reverting the mark's ride over the view (`seat_view`'s `mtp_done`) turns 9 of them red. **On a card**: the
   card run is left to the manager (the report's commands).
 Size: about 120 lines in the engine, 560 in the family (the drafter's header among them), 410 of tests. No change to
`saguaro-hy4`.

## 8. Unit 7 in detail: pictures (built - this branch)

The engine's own vision tower behind the host's `vision::Tower` seat, as `models/mm3` does it.  No new `SAGUARO_*`
is read, so no line joins `config/env_reads_allow.txt`: the host path's gate (`SAGUARO_HY4_HOST=1`) is the switch,
and inside it the pack's tower loads when the pack carries one - declared by `describe()`, lent by the plan, one log
line at the load - and a request's pictures ride the server's picture step (`serve/families/hy4_pictures.py`, the
`FAMILY_PICTURES["hy4"]` `serve/server.py` names) to the seat over the engine's tower.  `--vision` is the host's own
way (a note, never a refusal - mm3's shape).  `REPORT-hy4-pictures-144.md`.  Off until a card run measures it.

Before the unit the family refused `o.vision` (`external_refusal`), `describe()` declared no picture fact, and
`serve/families/hy4.py` refused `--vision on`: the engine's tower (`src/hy4/hy4_vision.cu`) existed, but nothing on
the host path called it.  The unit seats it, and the loan is booked where the plan can see it.

1. **The tower's pure facts are header-only** (`src/hy4/hy4_vision.hpp`, mm3's `mm3_vision.hpp`'s shape):
   `vision_in_pack` / `vision_geometry` (the engine's `Vision::in_pack` / `geometry` now delegate to them - one
   source), `vision_room` / `vision_room_max` (`Vision::Impl::layout`'s carve re-derived term for term, so the
   plan's loan and the tower's room are one number) and `vision_tokens_per_picture` (the worst case of
   `VisionGeo::tokens`' rule - a picture one factor wide at the pixel bound, `2 * max_pixels / factor^2`, 8192 for
   the released geometry; a square picture of it carries `64 * 65 = 4160`).  `describe()` and the host's planner
   read these without a GPU.
2. **The picture fact** (`models/hy4/hy4_spec.hpp`): where the pack carries the tower and its geometry runs,
   `describe()` declares `caps.images`, a `VisionSpec` (`peak_bytes = vision_room_max`, `tokens_per_picture`,
   `served` / `on_card` / `in_pack`) and the placement's note; a pack whose tower's geometry is unexpected serves
   text only and says why, by name (mm3's shape).  `external_refusal` no longer refuses `o.vision`.
3. **The seat adapter** (`models/hy4/hy4_tower.{hpp,cpp}`, mm3's `mm3_tower`'s shape): the request's IMG1 blob's
   pictures in prompt order -> one SVE1 record each (the host's `sve1_read` reads it back and splices the rows at
   each picture's `start`).  Hy4's tower lives behind the engine's `Model`, whose methods are not virtual, so the
   seat's answers come through a `TowerEngine` seam the family's bind fills from the loaded `::hy4::Model` and a
   test fills with a fake - the one departure from mm3's direct-pointer shape, and why this seat is testable on
   CPU.  Nothing is resident between pictures (the engine's tower takes its room and gives it back); a picture the
   room will not hold is refused and that request alone ends (`place`: the card, no park - the loan is not the
   chats' K/V's, and the room is the engine's to give).
4. **The family loads and seats it** (`models/hy4/hy4_family.cpp`): bind loads the engine with `o.vision` where the
   gate passed, seats the loaded tower, reconciles the loan the plan booked against the tower's own room (a NOTE on
   drift) and says in one log line that pictures are on and the loan it booked.  `prefill` seats the read's pictures
   as the engine's images (`set_images`, cleared per call - `SeatEnd`, mm3_runtime.cpp:498's shape), so each chunk
   splices its own intersection; inert on a text read.
5. **Tests without a card** (`models/hy4/tests/hy4_spec_test.cpp`, 225 checks; `serve/test_hy4_pictures.py`): the
   picture fact (a pack that carries the tower is declared, a bad geometry is text only saying why), the released
   geometry's figures pinned straight from the header (8192 tokens a picture at the most, the room 869188096 - the
   carve `Impl::layout`'s), `external_refusal` passing `o.vision`, and the seat's file logic on the fake card
   (`Hy4Tower` over a fake `TowerEngine`: the IMG1 read, the per-picture encode, the SVE1 answer, the refusal and
   abandon checks).  **On a card**: the card run is left to the manager (the report's commands).
 Size: about 95 lines in the engine's header (the tower's pure facts - the .cu's `in_pack` / `geometry` delegate to
 them), about 385 in the family (the seat adapter's 257 among them), about 275 of tests, and the serve side
 (`serve/families/hy4_pictures.py`, `hy4.py`'s `--vision`, `hy4_vision.py`'s `expand_ids`, `server.py`'s table).
 No change to `saguaro-hy4`: its loop is never called or wrapped, and it stays the default.
