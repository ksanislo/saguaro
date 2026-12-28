# MiniMax-M3.1-Flash (mm3) on the shared model host

State 2026-12-28: units 1 to 6 and 8 are written, not run on a card (REPORT-mm3-host-143.md, REPORT-mm3-pictures-144.md, REPORT-mm3-dspark-144.md, REPORT-mm3-joined-144.md and REPORT-mm3-stages-144.md for what is proven). `saguaro-mm3` stays the default engine. The host's family is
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
| `mm3_model.cu`: load, layer split, residency, pinned pool, promotions, CPU lane calls, the token / window / prompt paths, graphs, card pipeline; and K/V ring, elastic index keys, `state_save`, park jobs | 6,061 | family, through `Options::host_kv`; the second half of the list is the host's and is skipped in that mode |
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
- Logits: the engine reads them to the host, so the window is host memory (`logits_dev` -1) and the host picks - unless
  `SAGUARO_MM3_DEV_LOGITS=1` (unit 8, off until measured; never with `SAGUARO_MM3_STAGES=1`, unit 6 refuses the pair by
  name): the placement then names the head's card, the host's window and its
  device picker go there, and the engine's copy stays card to card (`mm3_model.cu`'s `chunk_`).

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
- The ring is carried whole by every move - park, restore, the checkpoint and the undo (the store's fixed-part paths; pinned by
  `mm3_spec_test`'s `test_ring_moves`) - so a rolled-back chat's ring is exactly what it was and there is no window where drafts
  are off for one.  `rewind` 0 stands until a measured card says the ring's 64-token slack could serve a few positions back.
- The draft's taps are one engine-wide buffer: a tap layer off the head writes them on its own device's stream (`copy_peer`) while
  the previous forward's feed reads them on the head's stream.  The feed's event orders that - `feed_ev`, recorded on the head's
  stream after every feed (succeeded or not) and waited on every tap device's stream at the top of the next forward
  (`mm3_model.cu`'s `chunk_`; the race the dspark report left open, mm3-joined-144 step 1).  The rest of the ordering is the
  host's one engine thread - every prefill, decode, read and propose runs on the loop's thread even with a picture's encode going
  beside (pinned by `host_pictures_test`'s `engine_threads_case`) - and a card run with concurrent rows must still check it holds.

## Several stages at once (unit 6, mm3-stages-144)

- The switch: `SAGUARO_MM3_STAGES` (`mm3_spec.hpp`'s `stages_on()`), on by default since 2026-12-28; `=0`: one lane,
  `begin()` is `decode()`, no read beside - every path byte for byte as before, and `bind()` says the switch's load line when
  it is on.  `SAGUARO_MM3_DEV_LOGITS=1` with it is refused by name (`refusal_of`, pinned cardless by `mm3_spec_test`'s
  `test_refusals`): the pipeline's logits come back to the host (`pipe_tick`'s D2H), so a window on the card is not served, and
  the pair is refused rather than silently downgraded.
- `models/mm3/mm3_stages.hpp`'s `StagesDrive` is the host's scheduler - CPU-safe, no engine / CUDA / `Model` include, so the
  fake-card test builds without a GPU: a lane per engine stage; a group of rows enters `pipe_tick` one at a time (the engine
  seats each group's rows in sequence slots of its own), each group's logits come back when it reaches the last stage
  (`pipe_take`) and are stored into its lane's window; a failed tick or seat wrecks every lane under way (the engine's
  `pipe_drop`, the reason said to each lane, the others' chats untouched).  A step of width > 1 - a drafted step; the pipe
  carries one token a row - or a machine without a pipeline runs alone through the engine's `forward` with the pipe empty, as
  today's `decode()` did.  A read takes one of the engine's sequences beside the steps (`read_begin` / `read_landed` /
  `read_finish`).  `models/qfn/qfn_step.cpp`'s `StepPipe` is the shape this follows.
- `models/mm3/mm3_runtime.cpp` is the seat, wired in `bind()` (the drive's eleven ops over the engine's `pipe_stages` /
  `seqs` / `vocab` / `pipe_busy` / `pipe_tick` / `pipe_take` / `pipe_drop` and the family's own seat, window and chunk calls);
  `lanes()` is the drive's lane count, `reserve()` refuses rows past the engine's sequences by name, and `prefill()` under the
  switch is that read machinery run synchronously (nothing decodes during a lone prefill, so the pipe is empty).  `settle()`,
  `give_way()` and `take_back()` drain the pipe first - the sequences the groups hold are the engine's to move.
- The single engine thread holds (the plan's rule, mm3-joined-144): every engine call the drive makes happens inside the loop's
  own `begin()` / `landed()` / `finish()` / `read_landed()` calls, on the loop's thread.  The drafter shares the head card's
  stream and the conversations' rings (`draftm` loads with the head stream and the head's weights, its context feed writing the
  ring), so `Mm3Drafter` grows a `gate_` the seat sets to drain: the pipe is emptied before every `propose()` - a no-op with the
  pipe empty, which it is whenever every step is drafted.
- Known gaps, honest: a drafted step always runs alone, so with `--draft` the pipeline mostly serves the width-1 steps; a read's
  chunk runs inside one `read_landed()`, blocking the loop while it runs (QFN's reads run on their own thread, mm3's cannot
  without breaking the rule above); `pipe_tick`'s enter passes `can_take = pipe_busy() == 0`, so a group admitted under VRAM
  pressure while another is in flight can fail by name ("elastic context: ... needs its experts' VRAM with work in flight") -
  that wreck is the lane's error, not a hang; the lanes carry no `bad` marking of their own.
- Pinned without a card by `mm3_stages_test` (12 cases over a fake pipe: the wiring and lane count; begin / landed / finish with
  the slot given back; re-begin refused by name; two lanes in begin order; the drafted step's drain-then-alone; slot exhaustion
  refused by name; the read's slot, drained then run; a failing tick wrecking every lane with the pipe dropped once; a failing
  begin's tick wrecking the other lane and freeing the failing one; one stage - alone path only; `settle()` landing the
  conversation's lane; every engine call on one thread).  It cannot build on the base (the drive is new here) and a stub forcing
  the alone path fails 23 of its checks.  The card's side is the step below.

## Logits on the head's card (unit 8, mm3-joined-144 step 4)

- The switch: `SAGUARO_MM3_DEV_LOGITS=1` (only 1; `mm3_spec.hpp`'s `dev_logits_on()`, as hy4's unit 2).  Off until measured on a
  card: the window in host memory, the picks on the host, as every unit before had it.
- On: `describe()` names the head card (the last stage's, where the head's rows and the draft are) as the placement's
  `logits_dev`, with the note saying so.  The host's side needed no change - `host_main.cpp` takes `head_dev` from that
  declaration on a device seat, `host_loop.cpp` allocates the window on `head_dev` and sets its `where` to `kDevice` with it, and
  the device picker runs there (unless `--pick host`).  The family's `window()` takes `kDevice` as well as `kHost` (a unified
  window is still refused by name) and says which it is; `bind()` says the switch's load line.
- The engine's side: `Model::forward` / `forward_rows` take `logits_dev` (default false - every other caller untouched) and
  `chunk_`'s head copy stays card to card (`cudaMemcpyDeviceToDevice` on the head's stream, both the fast head's GEMV path and
  the `kHeadRows`-blocked path), ordered before the call returns by the all-device sync below it.  Host memory keeps the pinned
  staging buffer, the sync and the host's memcpy, byte for byte as before.  The tensor-parallel path refuses the switch by name
  (its copies go to the host), and the family refuses tensor parallel anyway.
- The declaration is pinned by `mm3_spec_test`'s `test_dev_logits`; the card-to-card copy and the picker's run are the card's
  side, in the list below.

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

2. **K/V window**: written, see above.
3. **Learned expert profile**: written (unit 3): load / save in the family (`quiet()` saves to the settings' `profile_out`,
    atomically, when routings moved), items 1 and 2 above in the host (item 2 closed by `ModelConfig::settings`).
4. **Pictures**: written (unit 4), see above: `Vision` behind `vision::Tower`, its room from the engine's lender; `set_images`
    from `ReadCtx::pictures`.  Not run on a card.
5. **DSpark**: written (unit 5), see above: its ring as a state part, `propose()` over `draft()`, steps of width > 1 row by row
    through `forward()`.  Not run on a card.
6. **Several stages at once**: written (unit 6), see above: `SAGUARO_MM3_STAGES` (on by default), `StagesDrive` over
   `pipe_tick` - lanes, begin / finish and a read beside the steps, the DEV_LOGITS pair refused by name.  Not run on a card.
7. **Tensor parallel** (`mm3_tp.cu`): needs its K/V shards as parts. ~2,000 lines.
8. **Logits on the head's card**: written (unit 8), see above: `SAGUARO_MM3_DEV_LOGITS=1` (off until measured), the placement's
    `logits_dev` naming the head's card, the family's window taking it and the engine's copy staying card to card.  Not run on a
    card.
9. The switch-over in `serve/` and `families/minimax.py` after the card gates; then the host's half of `src/mm3` is deleted.

## The card tests, in order (smallest machine first)

One machine has held this model: mangonel, 4 x T4 (sm_75); hold the cards first (`tools/card_hold.py`).  `P=/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`,
32K context unless a step says otherwise, and the learned profile at `/opt/llm/saguaro/data/expert-profile-mm3.bin`.  None of
these commands was run - the branch had no card.  The smallest machine that holds the model goes first: try one card with
`--devices 0 --max-context 8192` (the dspark report's fallback), else two, else the four.  This engine is not bit-repeatable:
where a step compares two runs, run the reference twice and compare against that spread.

1. **Drafts on / off, and the old program** (unit 5's gates, still open; the dspark report's list).  Drafts on:

       SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin build-host/saguaro-model --family mm3 --pack $P \
         --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --draft 6 --serve

   Reference A - the same host, drafts off:

       build-host/saguaro-model --family mm3 --pack $P --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --serve

   Reference B - the old program with DSpark:

       build-host/saguaro-mm3 --pack $P --gpus 0,1,2,3 --max-context 32768 --chunk 1024 --kv-streaming off --dspark on

   Pass: the load finishes and each card's used memory is at most the plan's figure (`--plan`, the same flags with `--draft 6`);
   the head card carries about 2414.74 MiB more work than the drafts-off plan and the ring part is booked per chat (40.62 MiB);
   the drafts-on answer reads correctly and its first 32 tokens match Reference A within that spread, and match Reference B
   within it; `--parallel 2` with two chats answers both correctly, and one chat parked in mid-answer and brought back keeps its
   draft state (the ring is its state part, carried whole, `settle()` having ordered the write).

2. **The logits window on the card** (unit 8; the same machine and flags as step 1's drafts-on run, plus the switch):

       SAGUARO_MM3_DEV_LOGITS=1 SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --draft 6 --serve

   Pass: the load line "the logits window stays on the card (SAGUARO_MM3_DEV_LOGITS=1): the picks run there" and the placement's
   note say it; the picks run on the card (the device picker); the greedy tokens match step 1's drafts-on run within its spread
   (the copy is the same bytes either way) and the acceptance rate stands; no CUDA error on stderr.

3. **The vision lender** (unit 4's known check; one card holds it): a picture chat beside text chats, the lender's room forced:

       SAGUARO_MM3_VISION_LEND=1 build-host/saguaro-model --family mm3 --pack $P \
         --devices 0 --max-context 8192 --parallel 2 --serve

   with one chat carrying a picture (an IMG1 blob, `serve/img1.py`'s layout) that asks about its content, and the other a text
   chat.  Pass: the picture's answer reflects the picture (the rows are the picture's - a question the picture answers, asked of
   it), the text chat's tokens match its run without the lender within its spread, the encode runs on the card (no CPU-path
   refusal), and neither chat hangs or ends in error.

4. **The taps' order under concurrent rows** (mm3-joined-144 step 1; two cards or more - a tap layer off the head is what the
   race needs): the drafts-on run of step 1 with two chats decoding at once, on two cards so the layer split puts tap layers on
   both:

       SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0,1 --parallel 2 --max-context 8192 --chunk 1024 --draft 6 --serve

   Pass: both chats' answers read correctly; the draft acceptance rate matches the one-chat run's (a taps buffer read mid-feed
   would show as a collapsing acceptance rate or garbled drafts); no hang, no CUDA error on stderr.

5. **Several stages at once** (unit 6; two cards or more - the pipeline needs two stages; the machine of step 4, minus its
   `--draft 6` at first - a drafted step runs alone, the pipeline is what this step tests - plus the switch):

       SAGUARO_MM3_STAGES=1 SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0,1 --parallel 2 --max-context 8192 --chunk 1024 --serve

   Pass: the load line "the stages switch is on (SAGUARO_MM3_STAGES=1): the engine's 2 stages run as the host's lanes, a read
   beside the steps" (or the engine's stage count on more cards); both chats' answers read correctly and their greedy tokens
   match step 1's drafts-off run within its spread; a long read going on beside them shows its lines interleaving with both
   chats' step lines - in bursts, the read's chunk running inside one `read_landed()`; no hang, no CUDA error on stderr.  With
   `--draft 6` added: the acceptance rate stands (the pipe is drained before every propose; a drafted step runs alone).  With
   both switches at once the family refuses by name - the placement's note carries "SAGUARO_MM3_STAGES and
   SAGUARO_MM3_DEV_LOGITS are not combined yet" and the host does not start.

6. **The whole join** (this branch's premise end to end; two cards or more): several chats decoding with drafts, a long read
   going on beside them, a picture chat among them - the load of step 4 with `--parallel 3` or more and the requests arriving
   together.  Pass: every chat finishes; each chat's greedy tokens match its solo run within its spread; the loop's per-step lines
   show the chats' steps and the read interleaving; no error lines on stderr.

## Measured (two Tesla T4, 2026-12-28, Maya-S, 65K context, `--parallel 2`, greedy, 80-token answers)

| | host | `saguaro-mm3` |
|---|---|---|
| one chat | 5.8-5.9 tok/s, first word 0.4-0.8 s | 4.4-4.7 tok/s, 0.5-2.1 s |
| two chats at once | 3.2 + 3.2 tok/s | 3.2 + 3.2 tok/s |
| a fresh 6K read | 32 s | 35 s |
| a short prompt that arrives in a 6K read | first word 34 s | 32 s |
| a picture (shapes, colours, text) | right; 21 s, the next turn 4.6 s | right; 19 s, 8.6 s |

Before the host set the CPU lane's threads (`Options::cpu_threads`, which only `mm3_main.cpp` did) it ran no lane: 3.4 tok/s.
Not run: four cards, the K/V window past the cards, DSpark, a restart in mid-chat.
