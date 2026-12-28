# GLM-5.3-Flash on the model host

`saguaro-model --family glm` serves the model through the shared host (app/model_host, include/saguaro/model/model.hpp).
Today's program `saguaro-glm` (src/program/generate.cpp) stays the default until the new path is measured on cards.
Status words: done = in the tree and built; card = needs a card test; open = not written.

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
| MTP / DFlash drafts | glm_mtp*.cu, glm_dflash*.cu, src/spec | MTP: card (unit 4); DFlash: open |
| pictures | tools/vision, generate.cpp's image rows | open (unit 6) |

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
2. K/V in host RAM: a part may be `Tier::both`, but the engine's streaming (SAGUARO_GLM_KV_RESIDENT) keeps its own ring and
   page maps. Until unit 5 a chat's K/V stays on the cards.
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
4. MTP drafts. Done, CPU-tested; card. The state after a verify window is the hard part: the KDA states cannot go back,
   and the host tells the family what it kept only by the next call's position. As planned: the window records its rows'
   KDA inputs (mtpw's `kin`) and the states before it in the chat's fixed part, and the commit replays up to what was kept
   (mtpw_commit_part's batched replay) before the next call, at p0 + kept, steps. The NextN block's rows ride a fourth
   ("drafter") part - the block's latent rows a position, its pooled keys in the head card's indexer part's run past the
   trunk's - and Model::drafter() (GlmDrafter) runs the block's chain over them (host_draft_run), the window's rows coming
   from HostConv rather than the sequences. Widths, sampling and acceptance are the host's; a drafter error hands back no
   drafts and ends no answer. The card invariants (greedy drafts on == off, one seed one text, two chats, a chat parked
   mid-answer) are the manager's. DFlash stays open (the host refuses SAGUARO_GLM_DFLASH).
5. K/V streaming on the host's windowed parts. Decode path written; CPU-tested, CUDA + HIP clean; card. About 700 lines
   was the estimate; the decode half is here. `describe_placed` declares the kv part `Tier::both` with `caps.kv_host_tier`
   (glm_pack.hpp), as `describe()` and glimmer / mm3 have it; `row_regions` validates the windowed PartView and `host_open`
   offsets each DSA layer's latent run by `-split` and records the host-tier run's base per layer (glm_host.cu,
   glm_model.cpp); the two-tier read - a cell's latent row from the host's pinned region below the split, else from the
   card's window, both by absolute position - threads `lat_host` + `split` through the five mla kernels and MlaToks (per
   token for the rows), the mla / mla_attend / mla_attend_batch / mla_attend_rows entry points as trailing args defaulted
   null / 0, and fast_dsa / rows_dsa / fast_dsa_window via RowSeq.dsa_lat_host / lat_split; mla_split_attend refuses the
   window's v70 one-pass. Feature-OFF (split 0) is byte-identical and the old program is unchanged. Not done: the prompt
   path - glm_prefill.cu reads the windowed `V.dsa_lat` (prefill_begin:4686) through glm_batch.cu with no two-tier read,
   so a prompt past the window size would read host-tier positions wrong with the window on - and unit 7. The card
   invariants (greedy KL against saguaro-glm across the split, a slide / grow dropping the graphs) are the manager's.
6. Pictures: the tower's room lent from the expert pool, rows injected at image positions. About 500 lines.
7. Read beside decode: read_begin() over the prompt path's View, which already keeps a read apart. About 500 lines.
8. Smaller: the expert profile and usage file as host settings, a small checkpoint, EXL3 packs,
   the split search from the pack alone.
9. Card gates against saguaro-glm, then the default, then generate.cpp's loops go.
