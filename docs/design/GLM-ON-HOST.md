# GLM-5.3-Flash on the model host

`saguaro-model --family glm` serves the model through the shared host (app/model_host, include/saguaro/model/model.hpp).
Today's program `saguaro-glm` (src/program/generate.cpp) stays the default until the new path is measured on cards.
Status words: done = in the tree and built; card = needs a card test; open = not written.

State 2026-12-28 (glm-joined-144): the three separately-reviewed units are joined on the shared host - glm-draft (MTP
drafts, unit 4), glm-kvwindow (the K/V window, unit 5) and glm-pictures/ports-server (pictures + the serve side, unit 6
and the paragraph below). The serve side is ported - a `saguaro-glm` config runs on the model host with
`SAGUARO_GLM_HOST=1` (`serve/families/glm.py`; the shared machinery is `serve/families/host_port.py`) - and it now
translates the drafts (`--mtp`), the K/V window (`--kv-resident N` -> `--kv-window N`) and the pictures
(`--vision-mmproj` and the config's vision entry -> `--mmproj` / `--vision-exe`), and `--spec N` to the host's `--draft`
(N >= 2 -> N - 1); those are no longer refused by name. DFlash, the profiles and the refused engine switches still are
(this file's open units are refused by name); a layout the host does not run yet falls back to `saguaro-glm` with one log
line. `saguaro-glm` stays the default (`DEFAULT_HOST` in `serve/families/glm.py`, flipped after the card tests at the
foot of this file). Setup pairs the GLM build with a `saguaro-model` that carries the family (`HOST_FAMILY_TARGETS` in
`saguaro.py`). No card has run any of this.

State 2026-12-28 (glm-draft-batch-144): the host's drafts batch. One engine call now drafts every conversation of a
step - the ones that can together in groups of `hd_slots_` rows through the NextN block, one wait a step instead of
one a conversation a step (`host_draft_batch_run`, src/core/glm_host.cu:1194, over src/core/glm_draft_batch.hpp's
plan) - behind `SAGUARO_GLM_HOST_DRAFT_BATCH`, off by default: `host_draft_run`'s serial chain (:1410) stays
byte-identical until a card measures it. A conversation that cannot draft (no window record, one the request's anchor
does not stand on, one whose rows were never committed, none asked, text that does not reach the anchor) sits out
without holding the others, and a call that cannot run at all drafts nothing and ends no request. The window-cache
fill reads no picture rows on this path (`mtpw_cache_rows`' `no_img`, src/core/glm_mtp_rows.cu:859 -
glm-pictures-144's known gap 2: an interleaved text chat's empty seat cleared an image chat's rows before its
window-cache fill read them); the old program's `mtpw_draft_queue` keeps the default and is unchanged. And the
position mark gained a third field (`HostMark::win`, glm_host.cu:27): a width-1 step after a partly refused window
rolls every recurrent state back through the window's record before it trusts the mark (`host_win_rollback`, :260;
the rule is glm_draft_batch.hpp's `win_step`, :149) - the shape IK2's `hosted_rollback` runs. CPU:
`glm_draft_batch_test` 75 checks; nvcc 13.1 sm_75 and ROCm clang (gfx1201, `-fsyntax-only` over the changed files)
clean. No card has run any of this (REPORT-glm-draft-batch-144.md).

## Who does what

| today | file | on the host |
|---|---|---|
| queue, turns, stop, serve protocol | src/program/generate.cpp | host (runtime/sched, runtime/wire) |
| chats, prefix match, reply-start points | generate.cpp, src/core/glm_multi.cu, glm_fast_path.cu's slots | host (runtime/conv Store) |
| saves (slot files) | glm_fast_path.cu, slot_* | host (runtime/conv session files); old slot files are not read |
| K/V, indexer keys, KDA states: memory | load_pack's state arena, glm_multi.cu's elastic reservations | host: the three state parts below |
| expert pool giving way to chats | pool_give / pool_take_back | host asks (give_way / take_back), the engine does it |
| sampling | generate.cpp, glm_rows.cu | host; the family leaves the logits on the last card |
| weights, expert cache, RAM tier, CPU lane, kernels, the step | src/core/glm_*, src/kernels | family, unchanged |
| prompt path (chunks, streamed experts, read help) | src/core/glm_prefill.cu | family, unchanged |
| layer split | glm_auto_bounds, glm_search_bounds | family: `--layout K1,K2,..`, else shared out by the cards' memory |
| MTP / DFlash drafts | glm_mtp*.cu, glm_dflash*.cu, src/spec | MTP: unit 4, joined (host_draft_run over the window's record; batched behind SAGUARO_GLM_HOST_DRAFT_BATCH, glm-draft-batch-144); card gate below. DFlash: open, refused by name |
| pictures | tools/vision, generate.cpp's image rows | host: the external vision-glm program behind vision::Tower (unit 6: glm_pictures.hpp's loan, glm_tower.hpp's GlmTower over the config's mmproj); the rows seated at the image tokens' places by prefill (seat_image_rows); a picture that does not fit ends that request alone (a card's refusal falls back to the CPU inside the tower's encode; refused on both, encode answers false and the host's fail() ends the request - pinned in glm_pic_tower_test, tower reusable after) |

## How a call works

`Glm5Model::host_mode()` before the load: no state arena, no sequences, the expert pool capped at the slots the host planned.
A read binds the conversation (`host_bind`, src/core/glm_host.cu), runs today's prefill() / forward(), waits for the cards and
lets go (`host_unbind`). Nothing of a chat stays in the engine between calls. The mode is off unless the family turns it on:
`saguaro-glm` never does.

A step (`host_begin`, `host_finish`) is one path for one chat and for many: `rows_pass` (src/core/glm_rows.cu), which today's
multi_rows and multi_issue_rows use too. One row runs the token path's layers, so a lone chat has today's kernels and graphs;
two to eight rows run the batched layers, each dense weight read once for all of them; more go in groups of eight. The cards'
expert tables are settled before every step that finds the cards idle, else every 32 rounds.

A lane a card: while a later card still works on one step, the first card can take the next. A read, give_way and take_back
wait for the steps under way first. A failed step marks its chats' states, which then serve only a new start.

The host starts a second step only from 8 chats on (group_min = 4). Two chats on 4 cards may do better as two steps
(the live engine's way) than as one: SAGUARO_STEP_GROUP_MIN=1 is there to measure it.

State parts, one set a card (suffix `.0`, `.1`, .. on several cards):

- `kv`: the DSA layers' latent rows, one run a layer; 1024 bytes a position and layer, or 544 with SAGUARO_GLM_KV_INT8=1,
  as today.
- `indexer`: the DSA layers' pooled keys, one run a layer, 128 bytes a position and layer.
- `rings` (fixed): the residual pair, the KDA layers' states, the indexer rings (8256 positions), 64 bytes that name the
  position the states stand at. A call at any other position is refused, never answered from a wrong state.

A captured layer graph (SAGUARO_GLM_KDA_GRAPH) holds the caches' addresses; when the host moves a chat's caches the graphs
are dropped and captured again.

## The plan (`--plan`)

models/glm/glm_pack.hpp reads the pack folder: dense bytes a layer from index.txt and the shards' types, slot size from
native_experts.txt. The rules are the engine's own (include/saguaro/core/glm_pack_index.hpp, used by both). Estimates, from
the live engine's load lines on 4 T4, to be checked on a card: 512 MiB a card for context, prompt path and route state,
448 MiB for what kernels allocate on first use.

## What the host lacks for this model

1. RAM tier: counted since unit 3, as each card's pinned host bytes; parked chats get what is left. Its size is
   SAGUARO_GLM_RAM_GB, else the free RAM less the headroom and one whole chat, and the engine then takes that size. The free
   RAM leaves ZFS's cache out, so name the size on such a machine. The planner's own "experts in RAM" line comes on top of
   it and reads too low; it decides nothing.
2. K/V in host RAM: unit 5 - a chat's K/V window is the Store's `Tier::both` part; the engine reads and writes the host
   tier's rows in place (below the split, the card's window at or above it), its own streaming (SAGUARO_GLM_KV_RESIDENT)
   untouched and refused on this path. The one assumption no card has proven: the Store's pinned host tier is
   device-reachable for those in-place reads and writes (the manager's first check).
3. The fixed part is about 250 MB a chat (93 MB indexer rings, 153 MB KDA states). Each reply-start checkpoint copies it.
   The engine's own snapshots keep only the open group's ring rows and the KDA states.
4. Layout search: the host passes cards and memory; glm_search_bounds' cost model still needs a loaded engine.
5. `family_of` opens the pack as a GGUF: the pack folder needs `--family glm`; a shard's path finds the pack beside it.
6. Link order: libmaya_kernels_cpu holds CPU versions of 20 Glimmer kernels under the GPU kernels' names (glimmer_linear,
   glimmer_attn, glimmer_prefill). saguaro-model links both libraries since glm joined and takes the GPU ones, because
   maya_kernels stands first. A changed order would silently run Glimmer on the CPU: compare `nm -S` after a link change,
   or give the CPU ones names of their own.

7. The host cannot be told that a card's expert cache does not shrink. The family works around it: such a pool starts at its
   smallest and give_way hands out what it left free, so those cards serve short chats with fewer experts than they could.

## Units

1. Declaration, pack reader, plan. Done, CPU-tested.
2. One chat on 1..16 cards: load, prefill, greedy decode. Written; card.
3. Rows together and steps under way at once, the RAM tier in the plan. Written; card.
4. MTP drafts. Joined (glm-draft), CPU-tested; card gate below. The state after a verify window is the hard part: the KDA states cannot go back,
   and the host tells the family what it kept only by the next call's position. As planned: the window records its rows'
   KDA inputs (mtpw's `kin`) and the states before it in the chat's fixed part, and the commit replays up to what was kept
   (mtpw_commit_part's batched replay) before the next call, at p0 + kept, steps. The NextN block's rows ride a fourth
   ("drafter") part - the block's latent rows a position, its pooled keys in the head card's indexer part's run past the
   trunk's - and Model::drafter() (GlmDrafter) runs the block's chain over them (host_draft_run), the window's rows coming
   from HostConv rather than the sequences. Widths, sampling and acceptance are the host's; a drafter error hands back no
   drafts and ends no answer. The card invariants (greedy drafts on == off, one seed one text, two chats, a chat parked
   mid-answer) are the manager's. DFlash stays open (the host refuses SAGUARO_GLM_DFLASH).
   The join's first finding (REPORT-glm-joined-144.md) - `host_draft_run` runs each conversation's chain serially and
   synchronizes every step (src/core/glm_host.cu:1410, :1552), so R conversations x W steps are R*W single-row launches
   where the old engine's `mtpw_draft_queue` batches n <= 16 into W batched rows (src/core/glm_mtp_rows.cu:1005,
   SAGUARO_GLM_MULTI_MTP_DRAFT_ROWS on by default) - is glm-draft-batch-144's, behind SAGUARO_GLM_HOST_DRAFT_BATCH, off
   by default so the serial chain stays byte-identical until measured: `host_draft_batch_run` (:1194) runs a step's
   requests as groups of `hd_slots_` rows through the NextN block once a step - glm_draft_batch.hpp's plan says which
   conversations draft, how many drafts each and which group and slot of the draft buffers each takes, and why each one
   left out sits out - one wait a step instead of one a conversation a step. Correctness is unaffected either way - the
   window verifies, a wrong or missing draft is simply not accepted. The window-cache fill reads no picture rows on this
   path (`mtpw_cache_rows`' `no_img`, src/core/glm_mtp_rows.cu:859; glm-pictures-144's known gap 2: an interleaved text
   chat's empty seat cleared an image chat's rows before its window-cache fill read them - the host has no sequences to
   seat a picture in, so the fill reads the token's own embedding). The mark's third field (item 4): a window that ran
   and was never committed leaves the position mark saying a window is under way (`HostMark::win`, glm_host.cu:27;
   `host_window` writes it, :1049-1063), and every path that binds or opens a conversation - `host_bind_part`,
   `host_begin`, `host_win_issue` - rolls the recurrent states back through the window's record first
   (`host_win_rollback`, :260; the rule is glm_draft_batch.hpp's `win_step`, :149), the shape IK2's `hosted_rollback`
   runs (docs/design/IK2-ON-HOST.md); off, nothing is written and nothing rolls back. A give-way while a drafted step
   runs is safe under the single-thread host-loop contract: `host_window` and `host_draft_run` each synchronize within
   their call (glm_host.cu:1032, :1384/:1552) and the draft chain's expert reads (`rows_moe`, :1361/:1534) complete
   before either returns, while the store's give-way (`host_give` -> `give_ram` -> `pool_give`) fires at the loop
   thread's quiet points (`Store::host_room` / `settle`), so the pool never moves with a draft or window in flight
   (glm_host.cu:667-669, :688-690); the encode thread runs the vision tower and never gives way (item 3).
5. K/V streaming on the host's windowed parts. Written, decode and prompt paths; CPU-tested, CUDA + HIP clean; card.
   About 700 lines was the estimate. `describe_placed` declares the kv part `Tier::both` with `caps.kv_host_tier`
   (glm_pack.hpp), as `describe()` and glimmer / mm3 have it; `row_regions` validates the windowed PartView and `host_open`
   offsets each DSA layer's latent run by `-split` and records the host-tier run's base per layer (glm_host.cu,
   glm_model.cpp); the two-tier read - a cell's latent row from the host's pinned region below the split, else from the
   card's window, both by absolute position - threads `lat_host` + `split` through the five mla kernels and MlaToks (per
   token for the rows), the mla / mla_attend / mla_attend_batch / mla_attend_rows entry points as trailing args defaulted
   null / 0, and fast_dsa / rows_dsa / fast_dsa_window via RowSeq.dsa_lat_host / lat_split; mla_split_attend refuses the
   window's v70 one-pass. The prompt path crosses the split the same way: prefill_begin captures the host tier's run and
   the split into the View, and glm_batch.cu's ten prompt attention kernels read a cell's row from either tier while
   dsa_prep writes a position below the split to the host's pinned region (win_host / win_split; mla_attn /
   mla_attn_f16q / mla_attn_wmma2 take the pair defaulted null / 0). The layout's arithmetic - the bounds, the `-split`
   offsets, the base choice - lives in one place, include/saguaro/core/glm_kv_window.hpp, which row_regions, host_open and
   both lat_bases hold to and glm_kvwindow_test checks on the CPU (219 checks). Feature-OFF (split 0) is byte-identical
   and the old program is unchanged (saguaro-glm links at the defaults). The card invariants (greedy KL against
   saguaro-glm across the split, a slide / grow dropping the graphs, the host tier's device-reachability for the reads
   and the writes below the split) are the manager's.
6. Pictures. Done, CPU-tested; card. The external vision-glm program behind vision::Tower (glm_tower.hpp's GlmTower over
   the config's mmproj, glm_pictures.hpp's 2 GiB loan estimate and 4096-token cap); the plan books the loan on the first
    card's line (D-031 - not the expert pool's lent slots, the sketch's first idea) and the 512 MiB picture cache on the
    host; the rows seated at the image tokens' places by prefill; a picture that does not fit ends that request alone.
    serve/families/glm.py translates the config's vision entry and `--vision-mmproj` to `--mmproj` / `--vision-exe`
    (glm-joined-144 item 4); what it must pass, the card commands and the known gaps are in REPORT-glm-pictures-144.md.
7. Read beside decode: read_begin() over the prompt path's View, which already keeps a read apart. Written; CPU
   compile-checked, CUDA + HIP clean; card. Model::reads_beside / read_begin / read_landed / read_finish (glm_model.cpp):
   the read runs through prefill_begin's background on a thread of its own while the steps go on - the View keeps the
   read's layout apart and the plan lock the pool's staging, as the old program's Reader has always done; read_finish
   joins it, settles the steps under way (host_quiet - the lent tail goes back with nothing in flight), finishes the
   prompt path, and writes the row's position mark to the read's own regions (the engine's host_read_end: the bound row
   may be another conversation's by then), then takes the chunk's last token - whose logits the prompt path leaves -
   through the step. A chunk the prompt path takes not (a few tokens) is read here and now, as prefill() reads it. The
   card invariants (a read beside steps lands the same tokens alone, a cancelled read ends at its end) are the manager's.
8. Smaller: the expert profile and usage file as host settings, a small checkpoint, EXL3 packs,
   the split search from the pack alone.
9. Card gates against saguaro-glm, then the default, then generate.cpp's loops go.

## Card tests (one ordered list; one T4 first, then scale)

Placeholders: `<pack-dir>` the GLM pack folder (`--family glm` is required for a folder pack, "What the host lacks"
item 5), `<mtp-pack>` the MTP / NextN drafter pack `--mtp` names, `<mmproj>` the setup-downloaded `mmproj-BF16.gguf`,
`<vision-glm>` the encoder program built from tools/vision (REPORT-glm-pictures-144.md commands 1-2), `<llama-pin>` the
pinned llama.cpp. Build the host with the family (CUDA, touched targets only, `-j6` max - RULES 1.4.1):

```sh
cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_GLM=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
cmake --build scratch/build-card --target saguaro-model -j6
```

Run in order; each expects the previous to have passed.

1. **Plan + describe, every part on - each booked once (join item 2).**

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --mmproj <mmproj> --vision-exe <vision-glm> --kv-window 32768 --draft 3 --plan
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --mmproj <mmproj> --vision-exe <vision-glm> --kv-window 32768 --draft 3 --describe
   ```

   Expect: plan's JSON books the fourth ("drafter") part, `vision_loan_bytes` inside the first card's `must`, and the K/V
   window (`kv_resident_cells` = the window; `device_window + device_kv` = one cell + the indexer's, no part in two
   places); describe carries `"images": 1`. Then the same two with none of `--mtp/--mmproj/--kv-window/--draft`: no
   drafter part, no loan, `kv_resident_cells` 0, K/V all on the card. (Pinned CPU-side in `glm_kvwindow_test`, 39 checks.)

2. **Unit 2 - one chat, greedy decode (1 card, then 1..16).**

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> --serve
   ```

   Expect: the load line, a prefill, then greedy decode identical to `saguaro-glm` on the same prompt and seed. Repeat
   with `--devices 0,..,N-1` for N = 1..16 (the layer split follows the cards' memory).

3. **Unit 3 - rows together, steps under way, the RAM tier (several cards, several chats).**

   ```sh
   CUDA_VISIBLE_DEVICES=0,1,2,3 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> --parallel 4 --serve
   ```

   Send 4+ chats at once. Expect: rows batch (group_min = 4), steps overlap across the cards, parked chats get what the
   RAM tier leaves (`SAGUARO_GLM_RAM_GB`, else free RAM less headroom), and each chat's answer matches `saguaro-glm`.

4. **Unit 4 - MTP drafts, the four invariants.**

   ```sh
   # greedy drafts on == off
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> --mtp <mtp-pack> --draft 3 --serve
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> --serve
   ```

   Expect: identical output with and without `--mtp` (the window verifies; drafts only propose). Then: one seed one text
   (same seed + prompt -> the same draft tokens); two chats (two conversations drafting at once, both correct); a chat
   parked mid-answer (idle past `--resident`, resumed -> the continuation is correct). A drafter that erred hands back no
   drafts and ends no answer (the host verifies without them).

5. **Join item 3 - a give-way while a drafted step runs.**

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --draft 3 --parallel 4 --keep 1 --serve
   ```

   Four chats drafting while `--keep 1` (and a low `SAGUARO_GLM_RAM_GB`, or a second process filling VRAM) forces
   give-way / parking under load. Expect: no corruption and no crash; the drafts verify; the pool moves only at the loop
   thread's quiet points (a draft step or window is never in flight when `pool_give` runs - glm_host.cu:667-669, :688-690);
   every answer completes.

6. **Unit 5 / join item 1 - the K/V window with a context past the window.**

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --kv-window 8192 --cells 131072 --serve
   ```

   A conversation whose context passes the 8192-cell window. Expect: the window slides and the chat is served up to the
   window - but an attention read of a position below split is **expected to be wrong here**: the indexer's whole-context
   pool can select one and no kernel reads `dsa_lat_host` yet, so the read lands before the card's window (the open half
   of unit 5, "What the host lacks" item 2). This test documents the gap; it passes once the mla / rows / window / token
   paths read the host tier. With `--kv-window 0` (all in VRAM) the same context is served correctly - the no-window path
   is byte-identical to before the window.

7. **Unit 6 - pictures.** REPORT-glm-pictures-144.md's "Exact card test commands": build `<vision-glm>`, measure the loan
   (`vision-glm --measure`), describe/plan book it on the first card's line, serve's first encode starts the program with
   the arguments `glm_pic_tower_test` pins, then the overflow gates (a card refusal falls back to the CPU for that request;
   a picture that does not fit ends that request alone and the tower is reusable for the next).

8. **The serve side (join item 4) - the config translates, nothing refused that the host now does.**

   ```sh
   SAGUARO_GLM_HOST=1 <the serve/ server run with a saguaro-glm config naming --mtp, --kv-resident, --vision / --vision-mmproj, --spec>
   ```

   Expect: the host child is started with `--mtp <pack>`, `--kv-window N` (from `--kv-resident N`), `--mmproj` /
   `--vision-exe` (from the config's vision entry / `--vision-mmproj`) and `--draft` (from `--spec N`, N >= 2 -> N - 1);
   drafts, the K/V window and pictures are no longer refused by name. DFlash (`--dflash`), the profiles and the refused
   engine switches still are, by name. Without `SAGUARO_GLM_HOST=1` the run is `saguaro-glm` (the default, unchanged).

9. **glm-draft-batch-144 - the batched drafts, on == off (several cards, several chats).**

   ```sh
   CUDA_VISIBLE_DEVICES=0,1,2,3 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --draft 3 --parallel 4 --serve
   SAGUARO_GLM_HOST_DRAFT_BATCH=1 CUDA_VISIBLE_DEVICES=0,1,2,3 ./scratch/build-card/saguaro-model \
       --family glm --pack <pack-dir> --mtp <mtp-pack> --draft 3 --parallel 4 --serve
   ```

   Send 4+ chats at once, each run to completion. Expect: identical output with and without the switch (the batches
   only propose, the window verifies - the accepted tokens are the trunk's greedy ones either way); the load line's
   groups' note naming the switch when it is on ("one call drafts a step's conversations together, in groups of N rows
   (SAGUARO_GLM_HOST_DRAFT_BATCH)"); and a shorter draft phase per step (groups x W launches instead of R x W - the
   manager's measurement; the switch stays off until then). Then unit 4's four invariants again with the switch on
   (greedy drafts on == off, one seed one text, two chats drafting at once, a chat parked mid-answer), and the
   pictures' known gap 2's shape: an image chat and an interleaved text chat drafting together with the switch on -
   the text chat's empty seat must not clear the image chat's rows before its window-cache fill reads them (the host's
   fill reads the token's own embedding; the old program's queue keeps the image rows).
