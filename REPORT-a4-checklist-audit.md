# A4 report - the five engines against docs/NEW-MODEL-CHECKLIST.md sections 2-4 (read-only audit)

Base: `saguaro/dev` @ `179000b4d`. Method: code reading only - no GPU runs, no engine starts, no builds.
Engines: GLM (`saguaro-glm`, target `maya`, `src/`), DeepSeek (`saguaro-ds4`, `src/ds4/`), QFN
(`saguaro-qfn`, `engines/qfn` strata + the `q36` runtime `engines/qfn/src/qwen35/q36_engine.cu`),
Inkling (`saguaro-ik2`, `src/ik2/`), MiniMax (`saguaro-mm3`, `src/mm3/`). All five share `serve/server.py`.
Every claim cites file:line at the base commit. "Code-only" marks a judgement the code supports but a profiler or a
card would settle (the >= 50 %-of-solo-speed and throughput claims in particular).

What changed: nothing but this file (the audit is read-only by instruction). Tests run: none - no code changed.
Results: the table, the ranked gaps and the card tests below.

## The table (yes / no / partial + where)

| # | checklist item (docs/NEW-MODEL-CHECKLIST.md:26-58) | GLM | DS4 | QFN | IK2 | MM3 |
|---|---|---|---|---|---|---|
| S2.1 | chunk size follows free VRAM, also with several conversations | yes* | yes | yes | partial | no |
| S2.2 | a read uses every card of a layer split at once (chunks pipelined card to card) | yes | yes | yes | partial | yes |
| S2.3 | no host sync per layer per chunk on the read path | **no** | yes (code-only) | yes (code-only) | yes (code-only) | **no** |
| S2.4 | several conversations' reads in flight together | **no** | yes | yes (opt-in) | partial | **no** |
| S2.5 | decode keeps running during a read | yes | yes | yes | yes | yes (nuance) |
| S2.6 | a short request gives way into a long read (BYIELD) | **no** | yes | yes | **no** | **no** |
| S2.7 | live read rate reported while a read runs | yes | yes | yes | yes | yes |
| S3.1 | restoring a saved conversation never stops the engine (worker thread) | **no** | **no** | yes | **no** | **no** (park is off-thread) |
| S3.2 | displaced conversations park in RAM, budget from free RAM | partial | partial | yes | partial | **no** |
| S3.3 | the saved-conversation folder cap follows current free disk | **no** | **no** | **no** | **no** | **no** |
| S3.4 | saves/restore points/park/pause/priority/read-back tooling (saves_check style) | partial | yes | yes | yes | partial |
| S3.5 | conversations with pictures save and restore; tower in their identity | yes | yes | yes | partial | **no** |
| S4.1 | layer-split planner counts real buffers (ledger); fit levels before hybrid | yes | yes | yes | yes (1 GPU) | yes |
| S4.2 | uneven layouts / mixed cards; MMQ row-table pads; 1024/2048/4096 chunks | pads fixed | pads fixed | pads fixed | n/a (no MMQ) | n/a (excluded) |
| S4.3 | decode across the split: lanes, head split, drafting alone and in a batch | yes | yes | yes (q36; strata head-split not found) | partial | yes (lanes) / partial (head, batch drafting) |
| S4.4 | production `--parallel` matches the agent count; batches above 8 together | cap 8 | cap 8 | cap 8 | cap 8 | cap 8 |

\* GLM's `--prefill auto` is off in the engine's own defaults (`src/program/generate.cpp:229`) but the production
setup writes it (`saguaro.py:4556-4557`), so a configured GLM reads with the auto chunk.

## Item by item

### S2.1 chunk size follows free VRAM

- **GLM - yes.** `--prefill auto` picks the largest chunk from free VRAM (`src/core/glm_prefill.cu:1202-1220`;
  parse `src/program/generate.cpp:5622-5623`). Engine default is off (`generate.cpp:229`) but the setup writes
  `--prefill auto --expert-cache auto` (`saguaro.py:4554-4557`).
- **DS4 - yes.** The chunk (4096 / 2048 / kVlRows) is chosen from the free VRAM and the CPU lane's share
  (`src/ds4/ds4_model.cu:4557-4596`); calibration via `prof_chunk` (`ds4_model.cu:2682`).
- **QFN - yes.** q36: auto chunk 4096..1024 from free VRAM, 2048 when the experts will not all fit
  (`engines/qfn/src/qwen35/q36_engine.cu:8834-8888`, `:8835` comment). Strata: `--prefill auto` is the default
  since 0.1.39b (#583) - the largest chunk (<= 8192, 16384 on gfx12, taken back to 8192 on a layer split) whose
  buffers the expert cache can lend, chunk and ring one budget, measured on a 120K prompt
  (`engines/qfn/src/program/generate.cpp:9043-9052`, `:756-768`, borrow `:774`).
- **IK2 - partial.** `--chunk auto` = the largest of 8192/4096 that keeps every expert in VRAM
  (`src/ik2/ik2_main.cu:11327`, `:12023-12050`), but the default is a fixed 2048 unless `auto` is given (or the
  Pascal tier forces it).
- **MM3 - no.** The default chunk is 1024 (`src/mm3/mm3_model.hpp:29-30`); `--chunk` plus an offline calibration
  (`--calibrate-prefill` writing `prefill-tune.txt`, `src/mm3/mm3_main.cpp:983`, `:2126-2134`). `plan_memory`
  shrinks the context and the staging slots against free memory but never sizes the chunk
  (`src/mm3/mm3_model.cu:2351-2354`). No load-time free-VRAM chunk scan.

### S2.2 a read uses every card at once

- **GLM - yes.** Prompt chunks pipeline over the cards (`glm_prefill.cu:4875`, `:4428`, `:4480`, `:5018`);
  `SAGUARO_GLM_PREFILL_SERIAL` opts out.
- **DS4 - yes.** The groups pipeline (`ds4_model.cu:20818`, `:22815`, `:4738`).
- **QFN - yes.** `--prefill-pipe` sizes the chunks for the pipeline (`prefill.cpp:2538-2626`, opt-in
  `SAGUARO_PREFILL_PIPE`); q36 cuts a split read shorter than a few chunks into 2 chunks per GPU (>= 512 rows) so
  short reads use every card (`cbaae1a9f`, `SAGUARO_Q36_PIPE_MIN_ROWS`, `q36_engine.cu:5101-5102`).
- **IK2 - partial.** No layer split (multi-GPU is expert-parallel or TP); EP spreads the experts over the two
  cards but no pipelined chunk read path was found in the code read. Card check below.
- **MM3 - yes.** The TP path takes the rest of the prompt in one call with chunks pipelined over the GPU groups
  (`mm3_main.cpp:980-982`, `src/mm3/mm3_tp.cu:1457`, `:1679`, `MM3_TP_PIPE`); on a layer split the prompt's
  forwards use every GPU (`mm3_main.cpp:1688` drain, `:4531-4537`).

### S2.3 no host sync per layer per chunk

- **GLM - no.** A per-layer, per-chunk `cudaStreamSynchronize` ("glm prompt route/count sync",
  `glm_prefill.cu:2985`); the host then reads the counts for the MMQ bounds and the staging
  (`glm_prefill.cu:3071-3130`). This is the Qwen4 failure mode the checklist names.
- **DS4 - yes (code-only).** Only six syncs across the whole `forward_chunks`
  (`ds4_model.cu:22822-23600`); the hand-offs are host-mapped (`ds4_model.cu:716`, `:833`).
- **QFN - yes (code-only).** The identity table is built on the device
  (`mmq::iota(m.ids_identity, m.T*K + mmq::ids_pad())`, `prefill.cpp:3122`); the syncs left are ring-DMA,
  teardown and verify (`prefill.cpp`).
- **IK2 - yes (code-only).** Routing, the fetch plan and the expert staging are device-side
  (`k::route_token`, `k::off_lane_plan`, `k::off_fetch_copy`, `k::off_lane_wait` all on the request stream,
  `ik2_main.cu:5324-5345`); host waits are the end-of-pass logits read-back (`ik2_main.cu:3726`, `:3739`), the
  elastic give-back (`:2217-2220`) and the prefetch events (`:4090`, `:4137`).
- **MM3 - no.** Every MoE layer of a prompt chunk copies its routing to the host and synchronizes
  (`cudaMemcpyAsync(d.top_h, d.top, ...)` + `cudaStreamSynchronize(d.s)`, `mm3_model.cu:4355-4357`) for the
  route check, the profile counts and the expert staging. Under `--parallel` the pipeline lets the other GPUs run
  while one waits (`mm3_model.cu:4531-4537`), but the sync itself is per layer per chunk.

### S2.4 several reads in flight together

- **GLM - no.** One Reader; the others wait in `pending` (`generate.cpp:2863-2868`, `:3727-3731`, `:3986-3987`).
- **DS4 - yes.** `read_line` is a deque the readers take turns on (`ds4_main.cpp:2279-2286`).
- **QFN - yes (opt-in).** `SAGUARO_BATCH_READS=1` with `SAGUARO_SLOT_ADMIT_MULTI` admits up to
  `SAGUARO_BATCH_READS_MAX` = 4 prompts together (`generate.cpp:18678-18700`); queued prompts share a chunk
  (`batch_reads_test.cpp`).
- **IK2 - partial.** One read pass per turn, FIFO among readers (`ik2_main.cu:15068-15070`).
- **MM3 - no.** `admit` reads the whole prompt inline on the serve loop, chunk by chunk
  (`mm3_main.cpp:1628-1720`); the outer loop only takes the next line after the current `admit` returns
  (`mm3_main.cpp:1854-1868`). One read progresses at a time.

### S2.5 decode keeps running during a read

- **GLM - yes.** The Reader thread plus `SAGUARO_GLM_PREFILL_INTERLEAVE` (`generate.cpp:1257-1264`, `:2863+`);
  `_FG=1` reverts.
- **DS4 - yes.** The `DS4_READER` background reader (`ds4_main.cpp:2415-2445`, `ds4_model.cu:2507`).
- **QFN - yes.** Reads beside decoding; the driver's slot note "its solo turn reads beside"
  (`serve/qfn_engine.py:2062`), the per-second RHB beats while a read runs (`serve/qfn_engine.py:2781`).
- **IK2 - yes.** Each turn runs one read pass and every writing conversation's token in one step
  (`ik2_main.cu:15068-15070` context).
- **MM3 - yes (nuance).** The running requests' decode steps are interleaved between the read's chunks and are
  taken out of the read's own clock (`gap_ms`; `mm3_main.cpp:1321-1323`, `:1769-1787`). A prompt with pictures is
  not interleaved - its chunks' rows are the pictures (`between = rows.empty()`, `mm3_main.cpp:1752`, `:1783`).

### S2.6 a short request gives way into a long read

- **GLM - no.** No BYIELD or give-way equivalent found.
- **DS4 - yes.** "a prompt whole in one piece goes ahead of the longer reads" - `Model::set_yield`
  (`ds4_main.cpp:2283-2286`, `:2617-2624`; `ds4_model.cu:1263-1273`).
- **QFN - yes.** Engine-side `BYIELD <slot>` (`generate.cpp:14202`, `:17570-17577`); the driver cuts at
  `serve/qfn_engine.py:2021`, `:2100`, `:2232`.
- **IK2 - no.** No BYIELD found.
- **MM3 - no.** A GEN that arrives during a long read waits for the current `admit` to finish its whole read
  (`mm3_main.cpp:1854-1868`); no give-way.

### S2.7 live read rate reported while a read runs

- **All five - yes.** Each engine prints PP parity lines with `new_read=` / `read_ms=` per chunk:
  GLM `generate.cpp:3547-3554`; DS4 `ds4_main.cpp:1829-1838`, `:1944-1949`; QFN `generate.cpp:8848`,
  `:11964-11990` plus per-second RHB beats (`rid= stage= done= new= reused= pass= ms= stage_ms=`);
  IK2 `ik2_main.cu:15393`, `:15804`, `:15828`; MM3 `mm3_main.cpp:1770-1771`. `serve/server.py` turns them into
  the web page sparkline (`:4820`), `_prefill_tok_s` (`:4923`), `_own_read_rate` (`:5059`, used `:4953`,
  `:5439`, `:5552`) and `/metrics` (`pre_rate`, `:5687`); `saguaro.py monitor` reads the same lines. QFN is the
  only engine with a per-second heartbeat independent of chunk completion (`serve/qfn_engine.py:832`, `:1132`,
  `:1436`, `:1699`, `:2540`, `:2781`).

### S3.1 restoring a saved conversation never stops the engine

- **GLM - no.** `slot_take` -> `slot_load` runs synchronously on the serve loop
  (`generate.cpp:1717-1760`, `:2141`, `:3931`).
- **DS4 - no.** `prompt_begin` -> `slot_take` -> `slot_load` runs synchronously inside `admit` on the serve loop
  (`ds4_main.cpp:1228`, `:1239`, `:1663`, `:2726`).
- **QFN - yes.** The admission restore runs on a dedicated thread (`jp->setup = std::thread(...)`,
  `generate.cpp:19123-19172`); a background preloader warms sessions (`--session-dir-preload`,
  `SessionDir::preload_loop`, `src/core/session_dir.cpp:127`, `:132`, `:531-563`).
- **IK2 - no.** The unpark (`conv_read` + `full_rows`) is synchronous in the single-stream serve loop
  (`ik2_main.cu:14595-14700`, `:8042`).
- **MM3 - no for the restore.** `slots.load` is synchronous inside `admit` on the serve thread
  (`mm3_main.cpp:1707`). The park side is off-thread: the S7 `ParkQueue` worker and pool copy a displaced
  conversation's state and write its file while the serve loop goes on - "one conversation's copy landing while
  the others decode is the whole point of --parallel here" (`mm3_main.cpp:559-600`, `:1333-1336`,
  `src/mm3/mm3_park.hpp`).

### S3.2 displaced conversations park in RAM, budget from free RAM

- **GLM - partial.** A RAM slot tier exists but `SAGUARO_GLM_SLOT_RAM_GB` defaults to 0 (off) and is a fixed env
  cap, not a free-RAM budget (`generate.cpp:1394-1395`, `:1422-1424`).
- **DS4 - partial.** Same shape: `SAGUARO_DS4_SLOT_RAM_GB` defaults 0 (off), fixed env cap
  (`ds4_main.cpp:913`, `:930-933`).
- **QFN - yes.** The conversation cache is on by default (`conversation_cache_mib = -1`), sized from free RAM
  (#3493; `generate.cpp:864`, `:11130-11170`); the park floor is `default_free_floor(hm->limit)` (<= 1/8 host RAM)
  and the budget reads `available_host_bytes()` (`src/core/conversation_memory.cpp:372`).
- **IK2 - partial.** RAM keep is on by default (`SAGUARO_IK2_KEEP` = 4) but the budget is a fixed env value
  (`SAGUARO_IK2_KEEP_GB` = 8.0), not free RAM (`ik2_main.cu:14284-14321`).
- **MM3 - no.** There is no RAM-resident conversation tier: conversations go to the folder, and the park pool is
  staging RAM for the file writes only (budget `min(kv_host_bytes/4, ram_avail()/2)` clamped to [512 MiB, 32 GiB],
  `mm3_main.cpp:560-577`). Nothing that could be kept in RAM is kept.

### S3.3 the folder cap follows current free disk

- **All five - no.** Every engine caps the saved-conversation folder with a fixed size chosen at start:
  GLM `SAGUARO_GLM_SLOT_GB` = 16 with an LRU and an 8 GB free-disk guard at save time
  (`generate.cpp:1418`, `:1661-1665`); DS4 `SAGUARO_DS4_SLOT_GB` = 16, `SLOT_CAP` = 4, `SLOT_DAYS` = 7 and an
  8 GB free guard (`ds4_main.cpp:910-929`, `:1060-1100`, `:1097-1098`); QFN `--session-dir-gib` = 64 with
  `--session-min-free-mib` = 4096 as a save guard (`generate.cpp:866`, `:887`, `:16985`, `:16997`;
  `enforce_caps_locked`, `session_dir.cpp:828-845`); IK2 `SAGUARO_IK2_SLOT_GB` = 64, `SLOT_DAYS` = 7, `SLOT_DIR`
  opt-in (`ik2_main.cu:14287-14324`); MM3 `MM3_SLOT_GB` = 64 with an LRU `trim()` and `MM3_SLOT_DAYS` = 7
  (`mm3_main.cpp:439-440`, `:500-502`, `:539-556`). The free-disk guards stop a save that would fill the disk;
  none re-prices the cap from the disk's current free space.

### S3.4 saves, restore points, park/unpark, pause/priority, restart read-back tooling

- **GLM - partial.** `--prompt-cache 6`, `--prompt-cache-every 16384`, `SAGUARO_GLM_SLOT_KEEP`, PAUSE with keep,
  and `tools/check_glm_conversations.py`. No saves_check-style suite covering restart read-back and the with/
  without-batch park case was found.
- **DS4 - yes.** Restore points (`marks=` / `shared=`, `src/ds4/ds4_marks.hpp`), `SAGUARO_DS4_RESTORE_TURNS`,
  `tools/ds4/slot_keep_test.py`, `tools/ds4/slot_image_test.py`.
- **QFN - yes.** `turn_save_test`, `SAGUARO_TURN_SAVE`, `SAGUARO_SESSION_APPEND`, and
  `tools/qwen4/saves_check.py` - the checklist's own reference - covering points, restart, pause, pause-dropped,
  park, priority, fair and disk on the q36 driver.
- **IK2 - yes.** `tools/ik2/conv_check.py` (set aside and resume, folder save plus a new engine's resume, edit the
  last message, continue an abandoned branch), plus `serve_check.py` and `par_check.py`.
- **MM3 - partial.** `tests/mm3_state_gate_test.cpp`, `SAGUARO_MM3_SLOT_DIR`, `PAUSE <rid> [keep]` with the
  `keepread` READY word (`mm3_main.cpp:1346`); the streamed and resident layouts write the same bytes. No
  saves_check-style suite found.

### S3.5 conversations with pictures save and restore; the tower in their identity

- **GLM - yes (pictures).** A slot keeps the pictures' `img_hash()` (`generate.cpp:1392-1394`, `:1727`). The
  tower's place in the state identity was not separately verified - the state id covers the pack.
- **DS4 - yes.** A kept conversation holds its picture marks (`ds4_main.cpp:24`, `pics_match`);
  `tools/ds4/slot_image_test.py` covers the image path.
- **QFN - yes.** Per-image start and hash in the session file (`src/core/conversation_file.cpp:689-690`,
  `:812-813`); the identity is the model fingerprint plus config plus engine version plus the resolved rope
  (`include/strata/core/conversation_file.hpp:25-100`) - the fingerprint covers the pack's tower (not separately
  verified).
- **IK2 - partial.** The conversation file carries the pictures' hashes (`sig`, one hash per picture row's
  position, `ik2_main.cu:2118-2119`, `:2149`, `:14291`, `:14338-14339`) and KV snapshots holding the rows the
  pictures produced (`sn.kv_k` / `sn.kv_v`, `:14360-14365`), so a picture conversation restores without the
  pixels. But the identity is only the model's file name and size, the KV dtype, the dimensions and the window
  (`slot_ident`, `ik2_main.cu:14330-14335`) - no fingerprint, no engine version, no explicit tower field.
- **MM3 - no.** "Conversations with pictures are not saved." (`mm3_main.cpp:440-441`); a sequence whose `held`
  pictures are non-empty is skipped at both save points (`mm3_main.cpp:1700`, `:1872-1874`). The identity
  (`state_id()` plus the pack, `:1331`) covers the tower, but it never gets there for a picture conversation.

### S4.1 the split planner counts the engine's real buffers

- **GLM - yes.** `--layer-split auto` prices every layer's dense weights and state, the head and the draft, the
  scratch and the reserves against the free VRAM, with a startability gate
  (`src/core/glm_model.cu:1745-1800`).
- **DS4 - yes.** Room per device = `free0 - keep_b`, where `keep_b` is the asked reserve plus the measured
  post-plan figure (`ds4_model.cu:9845`); the chunk estimates (`:4558`, `:4590`), the expert-group availability
  (`free0 - keep_b - 400 MB` per member, `:4713`, `:4747`), the `--vram-experts` fraction of the room
  (`:5485`, `:6007`, `:6263`, `:8485`) and the final fit check with the head's bytes on the head device
  (`:4850-4892`) all count real buffers; the vram-late ledger (#1026) measures what the start and the requests
  take after the plan and keeps it free beside the reserve from the next start
  (`ds4_model.cu:9837-9882`, `src/core/vram_late.hpp`).
- **QFN - yes.** q36: `SAGUARO_Q36_VRAM_LEDGER` (`q36_engine.cu:143-146`) and `plan_split`'s fit levels before
  going hybrid (`q36_engine.cu:1715-1726`). Strata: `--layer-split` (`generate.cpp:3266`), the batch groups
  sized per GPU stage (`:6148-6150`), the expert-cache lend/borrow ledger behind `--prefill auto` (`:756-774`).
- **IK2 - yes (one GPU).** The load-time sizing is pure functions with their own no-GPU test
  (`src/ik2/ik2_plan.hpp`, `tests/ik2_plan_test.cpp`): `experts_fit` counts every expert plus the dense weights
  plus the committed KV plus the work reserve against the measured free VRAM, experts within the `--cache-gb`
  cap (`ik2_plan.hpp:29-31`); `elastic_start` splits the ceiling from the committed start step so "the context
  ceiling costs ~0 until used" (`:40-46`); the VMM-backed elastic KV chunks and `take_plan` (freq/used -> who
  starts in VRAM) follow (`:53-152`); `tools/ik2_fit.py` mirrors them. Caveat: the elastic start is not taken on
  two GPUs, `--tp`, `--parallel` or the expert-parallel modes (`:40-46`) - those paths keep today's layout.
- **MM3 - yes.** The layer planner weighs every layer's dense weights, its routed experts
  (`n_exp * blob_estimate`) and the per-sequence KV plus elastic index rows against each GPU's free VRAM, the
  last GPU's cap less the output head, the 32*vocab*4 logits and 3 GiB of DSpark room
  (`mm3_model.cu:2293-2338`; `SAGUARO_MM3_SPLIT_OLD=1` is the old by-layer-count mode); `plan_memory` then sizes
  the context this PC holds - dense weights, scratch, staging slots and caches against free VRAM, the KV
  streaming host cache against RAM - turning KV streaming on, then shortening the context, then cutting staging
  slots, each with a NOTE, erroring only below 8K (`mm3_model.cu:2351-2354`). The vram-late ledger (#1026) is
  shared (`src/core/vram_late.hpp:1-14`, `mm3_model.cu:5592-5607`, `INFO reserve_short=` at
  `mm3_main.cpp:400-402`); `Draft::plan_bytes` pre-plans the draft and load warns when it holds more than the
  placement planned (`mm3_model.cu:2078-2083`, `:2676-2679`); the experts' placement is profile-driven
  (`prefill-tune.txt`, "the next start places its experts by it", `mm3_main.cpp:1298-1301`) with the elastic
  index keys growing from the coldest resident expert (`mm3_model.cu:2266-2291`).

### S4.2 uneven layouts and mixed cards; MMQ row-table pads; 1024/2048/4096 chunks

The pads (the a3 audit's fix list, `REPORT-a3-mmq-overread-audit.md` @ `a8de54e2c`):

- **GLM - fixed.** IDS_PAD = 512 (`include/maya/prefill/moe_mmq.hpp`; used `glm_prefill.cu:1608`, `:1717`,
  `:1785`, `:4913`).
- **DS4 - fixed** (`39fabf4ed`). Pad 512 (`SAGUARO_DS4_MMQ_IDS_PAD`), on the opt-in
  `SAGUARO_DS4_EXPERT_MMQ=1` path, HIP included.
- **QFN - fixed.** q36 pad 4096 (`e707df3ed`, `SAGUARO_Q36_MMQ_PAD`); the strata prompt MoE path (`ea9414aad`).
- **IK2 - n/a.** No MMQ path (a3 cleared it).
- **MM3 - n/a.** Excluded from the section (the a3 report; the latent hy4 copy stays behind `MAYA_DS4_IQ_ONLY`).

Uneven layouts and mixed cards (code side):

- **GLM.** `--layer-split` takes explicit cuts (`generate.cpp:5644`); `auto` prices per-GPU free VRAM
  (`glm_model.cu:1745-1800`), so unequal cards are handled at plan time.
- **DS4.** `--layer-split` is accepted and ignored - "the server's (this engine balances its own split)"
  (`ds4_main.cpp:4812`); the planner counts each device's measured `free0` (`ds4_model.cu:4558`, `:4713`), so
  mixed cards size themselves.
- **QFN.** `--layer-split` (`generate.cpp:3266`) and `--vram-reserve-later-mib` for the later cards - "a card
  that drives no display needs less than the one the monitors are on" (`generate.cpp:751-753`).
- **IK2.** No layer split; TP requires equal GPUs (`saguaro.py:2286`).
- **MM3.** `--layer-split` ("auto", or the first layer of each later GPU's share, `mm3_main.cpp:2451`) over the
  free-VRAM-weighted planner above; `SAGUARO_MM3_SPLIT_OLD=1` reverts.

The crash layout itself (`--split-layers 10,12,11,7`-style uneven cuts, later cards holding more layers) and the
1024/2048/4096 chunk runs are card tests - listed below.

### S4.3 decode across the split: lanes, head split, drafting

- **GLM - yes.** Lanes: the `multi_issue` pipelined decode with `SAGUARO_GLM_SPLIT_ROWS`
  (`generate.cpp:2719-2736`). Head split: the head's GEMV runs in pieces across the split's parts
  (`head_split_link` / `head_half_`, `glm_model.cu:1478-1615`). Drafting on the split: the MTP drafts and the
  pipelined verify window through a split (`SAGUARO_GLM_SPEC_WIN=1`, `decode_spec_pipe`, `generate.cpp:2610`);
  `SAGUARO_GLM_MULTI_MTP` needs `SPLIT_ROWS` on a split plus the NextN block (`generate.cpp:2730-2731`); DFlash
  exists (its split behaviour not separately verified).
- **DS4 - yes.** The head group's members each hold their columns (split128 of V) of the head and the norms, with
  `logits_part` joined into the lead's rows, and the drafter's markov bias split with them
  (`ds4_model.cu:733-740`); layers split with the head on the last GPU (`:4680`); `--tp N` (`ds4_main.cpp:4741`);
  drafting: DSpark (`--dspark on|off|none`) and MTP, batched through `step_multi` / `step_multi_spec`.
- **QFN - yes on q36; strata's head split not found.** q36 splits the head over the last two GPUs with a P2P
  join, on by default (`SAGUARO_Q36_HEAD_SPLIT`; "solo +4.5 %, batch 4 in 4 lanes", `q36_engine.cu:887`,
  `:2074-2098`, `:4303`, `:4348`). Strata: `--batch-groups auto` gives the decode pipeline one group per GPU
  stage so every card stays busy (measured 4x R9700, 8 clients: 90 -> 136 -> 166 tok/s for 1/2/4 groups,
  `generate.cpp:6148-6150`); drafting is MTP, dflash2, `--spec` and `--batch-mtp` (each slot verifies one MTP
  proposal per eight-row window, `generate.cpp:1081-1119`). No head split was found on the strata main path -
  the head sits on the last GPU (card check below).
- **IK2 - partial.** TP splits the heads: each member holds 1/N of every layer's heads
  (`ik2_main.cu:8882`, `:11420`, `:11565`); EP spreads the experts. Drafting exists (the `ik2::draft` Drafter,
  the suffix drafter, and a drafter on its own GPU - `ik2_main.cu:26-27`, `:38`, `:2029-2064`). But `--tp`
  refuses `--parallel > 1` (`:11441`) and `--parallel` is the single-GPU resident path (`:14801`) - several
  conversations decoding together across a split is not supported; drafting on the split is a card check.
- **MM3 - yes for the lanes, partial for the head and batch drafting.** Lanes: the layer-split decode pipeline
  (`pipe_tick` - a group enters the first GPU's layers while the earlier groups run the later GPUs',
  `mm3_model.cu:4525-4545`). Head: the TP path slices gate/up/down/o_proj by head rows across the members but
  puts the head, the draft and the vision tower on one member (`head_m`, `mm3_tp.cu:128`, `:304`) - the head is
  not split, so the checklist's "head not the bottleneck" is untested on MM3. Drafting: DSpark plus the suffix
  (lookup) drafter on the solo path with the draft policy between them (`mm3_main.cpp:405-409`); under
  `--parallel` there is no drafter at all ("No DSpark drafting", `mm3_main.cpp:1326`, `:1416`).

### S4.4 the production profile's --parallel matches the agent count; batches above 8 together

- **Every engine caps simultaneous conversations at 8**, so "batches above 8 decode together" is answered "not
  supported" for all five: GLM 1..8, enforced (`generate.cpp:5514-5517`); DS4 1-8 (`ds4_main.cpp:4801`);
  IK2 `kParMax` = 8 (`ik2_main.cu:8010`, `:11358`); MM3 1-8 (`mm3_main.cpp:2321`, `:2466`); QFN `--batch` /
  `--slots` 2..8 (`engines/qfn/src/program/generate.cpp:1080`), the batch window holding at most
  `kVerifyMaxT` = 8 rows and a bigger `--batch` cut back with a warning unless `--batch-mtp` waves more through
  the eight-row windows (`generate.cpp:6112-6145`, `src/kernels/cpu/kq_avx2.cpp:28`).
- **The production path.** The setup writes `--parallel` from the config (`saguaro.py:4650-4651`);
  `PARALLEL_FAMILIES = ("glm", "deepseek", "minimax", "ling", "qfn", "qwen4")` (`saguaro.py:2523`) and
  `check_parallel` refuses `--parallel` on a model that serves one request at once (`saguaro.py:2526-2535`).
  QFN's server turns the config's top-level `"parallel": N` into the engine's `--batch N`
  (`saguaro.py:2521`, `serve/qfn_engine.py:3671`). The server reports what the engine actually runs
  (`serve/server.py:3909`, `:11588`). Whether the production profile's parallel equals the agent count is a
  deployment check for the manager - the code side offers the knob and reports the result.
- **One inconsistency to flag:** IK2 has had `--parallel` since the 1.2.7 multi-keep
  (`serve/server.py:1744`, `ik2_main.cu:11358`) but is not in `PARALLEL_FAMILIES`, so `check_parallel` refuses
  it (`saguaro.py:2526-2535`) - the CLI would reject a flag the engine takes.

## The gaps ranked by how much they would hurt agents with 100K+ contexts

1. **MM3 and GLM: one read at a time, and no give-way (S2.4 + S2.6).** At 100K tokens a read is minutes long.
   MM3 is the worst shape: `admit` reads the whole prompt inline on the serve loop, so a short request that
   arrives mid-read waits for the entire long read before its own first chunk (`mm3_main.cpp:1628-1720`,
   `:1854-1868`) - exactly the "short read waits minutes behind a long one" the checklist names. GLM has a
   background Reader (decode keeps running) but still only one read in flight and no BYIELD
   (`generate.cpp:2863-2868`). DS4 (deque + `set_yield`) and QFN (batch reads opt-in + engine-side BYIELD) are
   the models; IK2's FIFO-without-give-way sits between.
2. **Four of five engines restore on the serve thread (S3.1).** GLM, DS4, IK2 and MM3's `slots.load` all run
   synchronously while every other conversation waits (`generate.cpp:1717-1760`; `ds4_main.cpp:1228-1239`;
   `ik2_main.cu:14595-14700`; `mm3_main.cpp:1707`). A 100K-context conversation's state is large - Qwen4's
   8-36 s stalls were the cited case, and these engines have the same shape. QFN alone does the restore on a
   worker thread with a background preloader (`generate.cpp:19123-19172`, `session_dir.cpp:531-563`). For a
   fleet of agents whose conversations get displaced and restored constantly, this is the biggest throughput
   cliff after the read queue.
3. **MM3: per-layer host sync on the read path (S2.3).** Every MoE layer of every chunk synchronizes to read its
   routing back (`mm3_model.cu:4355-4357`). A 100K read at chunk 1024 is ~100 chunks x every MoE layer x a full
   stall - the Qwen4 failure mode, unfixed here. GLM has the same per-layer "route/count sync"
   (`glm_prefill.cu:2985`). Both roughly halve long-read throughput on paper; DS4/QFN/IK2's device-side plans
   are the fix shape.
4. **MM3: no RAM park tier at all (S3.2), and pictures block saves entirely (S3.5).** With many agents and
   few slots, MM3 falls back to folder reads for everything it displaces (`mm3_main.cpp:440-441`, `:560-577`),
   and a vision agent's conversation can never be parked or restored - it is re-read from scratch every time it
   is displaced. GLM/DS4/IK2 have RAM tiers but off-by-default or fixed caps, so the same re-reads happen
   sooner than they need to.
5. **The folder caps never re-price against the disk (S3.3) - all five.** A 100K-context fleet writes large
   conversation files; a fixed 16-64 GiB cap with an LRU means either thrash (cap too small for the fleet) or a
   full disk caught only by the save-time free-disk guard (cap too big). No engine follows current free disk.
6. **IK2's chunk and budget defaults are fixed (S2.1, S3.2).** Default chunk 2048 unless `auto`
   (`ik2_main.cu:11327`) and `SAGUARO_IK2_KEEP_GB` = 8.0 fixed (`:14284-14321`); a 256K-ceiling agent on the
   default settings reads at a quarter of the chunk the card could take. MM3's default chunk 1024 is the same
   story (item 3's multiplier).
7. **Identity gaps (S3.5, S4.x).** IK2's conversation identity is the model's file name and size plus the
   dimensions (`ik2_main.cu:14330-14335`) - an engine update or a repack that keeps the size would silently
   restore a conversation onto a different model; QFN's fingerprint + config + engine version + rope is the fix
   shape. MM3's picture conversations simply do not save.
8. **Concurrency capped at 8 everywhere (S4.4).** A production profile running more than 8 agents gets queues,
   not parallelism, on every engine; QFN's eight-row verify window is the tightest version of the cap.

## Card tests left for the manager (no GPU runs were made here)

1. **Read queue under load:** MM3 and GLM with two conversations - a 100K prompt reading while a 1K prompt
   arrives; measure the short one's wait (expect: the whole long read on MM3, the Reader's queue on GLM). Then
   the same on DS4 and QFN (`SAGUARO_BATCH_READS=1 SAGUARO_SLOT_ADMIT_MULTI=1`) with BYIELD cuts - expect the
   short read to overtake.
2. **Per-layer sync cost:** profile a 100K read on GLM and MM3 (nsys / rocprof) for the per-layer
   `cudaStreamSynchronize` stalls (`glm_prefill.cu:2985`, `mm3_model.cu:4355`); on DS4/QFN/IK2 confirm the
   code-only "yes" for S2.3 (DS4's six syncs in `forward_chunks`, QFN's device-side iota, IK2's
   `off_lane_wait`).
3. **Decode-during-read speed:** the checklist's >= 50 % of solo for running conversations during a 100K read -
   GLM (`SAGUARO_GLM_PREFILL_INTERLEAVE`), DS4 (`DS4_READER`), QFN (RHB beats), IK2, MM3 (`gap_ms` in PP/DONE).
   MM3's picture prompts skip the interleave - measure those separately.
4. **Restore stall:** displace a 100K conversation and restore it on GLM, DS4, IK2 and MM3 while others decode -
   measure the serve-loop stall (expect: seconds, all conversations idle); on QFN expect only the requester to
   wait (restore thread + preloader).
5. **Uneven splits and mixed cards:** `--layer-split` with later cards holding more layers (the
   `10,12,11,7` shape) and 1024/2048/4096 chunks on GLM, DS4, QFN and MM3 - the a3 pads should hold; also
   mixed-VRAM cards (DS4's own balance, MM3's free0 weighting, QFN's `--vram-reserve-later-mib`).
6. **Head split on the strata main path:** confirm whether the head is the bottleneck on the last GPU during a
   batch decode on a strata layer split (no strata head split was found; q36's is `SAGUARO_Q36_HEAD_SPLIT`, on
   by default - measure its +4.5 % solo claim).
7. **IK2 multi-GPU:** EP read pipelining across the two cards (S2.2 partial), and drafting on the split (the
   remote drafter GPU) under `--parallel` refusal - confirm what the two-card paths actually deliver.
8. **saves_check-style suites:** run `tools/qwen4/saves_check.py` (QFN), `tools/ds4/slot_keep_test.py`,
   `tools/ik2/conv_check.py`, `tools/check_glm_conversations.py` and `tests/mm3_state_gate_test.cpp` on cards,
   each with and without the engine's batch/parallel flag, with more conversations than slots (the park case).
9. **Picture conversations:** GLM/DS4/QFN/IK2 save-restore a picture conversation across an engine restart
   (identity check); MM3 - confirm the refusal is graceful (ERR line, no corruption).

## Open questions

- GLM and QFN-strata: is the per-layer route/count sync (GLM) removable the way DS4's and QFN's device-side
  plans made theirs unnecessary, or does the MMQ staging need the host counts? (GLM's `h_counts` read bounds
  the MMQ tables - `glm_prefill.cu:3071-3130`.)
- MM3: can the routing read-back for expert staging move device-side (as IK2's `off_lane_plan` does) or be
  batched per chunk instead of per layer?
- QFN strata main path: is a head split wanted the way q36 has one, or does the batch-groups pipeline already
  keep the last card off the critical path? (No strata head split found.)
- IK2: `--parallel` exists in the engine since 1.2.7 but `saguaro.py`'s `PARALLEL_FAMILIES` refuses it - which
  is current?
- MM3 TP: the head/draft/vision on one member (`mm3_tp.cu:304`) - is that member the decode bottleneck on a
  big card? (No head split in the TP path.)
- The tower-in-identity claim for GLM and QFN rests on the pack fingerprint covering the tower; neither was
  verified end to end here.

## What changed, tests run, results

- Changed: added this report only (`REPORT-a4-checklist-audit.md`, force-added past the ambient
  `.git/info/exclude` `REPORT-*.md` rule, as the earlier reports were). No code, no engine, no build touched.
- Tests run: none - the audit is read-only by instruction (PLAN-a4-checklist-audit.md:6 "No code changes, no
  GPU runs"), and no test module is named by the plan for it.
- Results: the table above; the ranked gaps; the card tests for the manager. The three engines that satisfy the
  most of sections 2-4 in code are QFN (restore thread, RAM park budget, BYIELD, batch reads, ledger, pads
  fixed, q36 head split), DS4 (deque reads, yield, device-side chunks, ledger, pads fixed, head columns split)
  and - for section 4 only - MM3's planner (real-buffer layer planner + vram-late). GLM matches DS4 on the
  planners and pads but keeps the per-layer sync, the single Reader and the serve-thread restore. IK2 is solid
  on planning (`ik2_plan.hpp` with its no-GPU test) and conversation tooling but single-GPU for parallel
  decode, FIFO without give-way, and its identity is the weakest of the five.