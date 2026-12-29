# Ling on the shared model host

Ling-3.2-air (architecture `bailingmoe3`: 42 blocks, KDA and MLA attention, 512 experts a layer in the published
GGUF) runs today on its own program, `saguaro-ling`. This file is the inventory and the order of moving it to
`saguaro-model` (`app/model_host`). `saguaro-ling` stays the default until the new path is measured on cards.
CPU-side work only so far: no card has run any of this.

## 1. What today's files do, and who does it on the host

| Today (`src/ling`) | On the host |
|---|---|
| `ling_main.cu` 3,310 lines: options, stdin protocol, queue, slots, sampling, stop, session files, exit save | the host (`host_main`, `sched/host_loop`, `conv/store`, `sample`): nothing is moved |
| `ling_restore.hpp`: restore points and session files | the host's Store: checkpoint, park, save, load of the declared parts |
| `ling_conv_pick.hpp`, `Model::conv_init / conv_bind` (`--parallel`, one card only) | the Store's records; `Model::host_bind` binds one per call, on any number of cards |
| `ling_elastic.hpp`, `ling_vmm.hpp`, `kv_*`: the growing K/V | the Store grows the parts; the VMM is still the expert pool's (give-way) |
| `ling_gguf.hpp`: file set and geometry | the family (`models/ling/ling_spec.hpp` reads the same code) |
| `ling_model.cu`: load, layer split, read pipeline, step, expert pool, CPU lane | the family, by calling `ling::Model` (`models/ling/ling_host.cu`); no second copy of a kernel |
| `ling_kernels.cu` 2,983 lines | the family, unchanged |
| `ling_drafting.hpp`, `Model::mtp_*`, `step_window`: the MTP drafter | the family, by calling the engine's `mtp_draft` / `step_window` / `commit_window` behind a `ModelDrafter` (unit 4, done; the widths, the sampling and the acceptance are the host's) |
| `ling_vision.cu`: the picture tower | the family, by calling the engine's own tower as a `vision::Tower` (`models/ling/ling_vision_host.hpp`); no second copy of a kernel (done, not run on a card) |
| `ling_parity.*`: file and kernel checks | stays with `saguaro-ling` |

## 2. The seam

`Options::host_state` (off; `saguaro-ling` never sets it). With it `ling::Model`

- allocates no K/V and no KDA state; `host_bind()` points each layer at the host's regions before a call, and
  keeps one recorded step (graph) for each bound state, the least recently used one dropped;
- takes the prompt chunk and the layer split as the plan gave them, and sizes each card's expert pool by the
  host's slots (`host_pool_bytes`); it keeps no prompt tiles in unbooked VRAM (`LING_KV_REUSE`);
- gives room back from the expert pool when the host asks (`host_give_way`), takes it again at a quiet point
  (`host_take_back`: up to the size at the load, the hottest experts first), and ends each call with every card's
  stream idle (`host_sync`), as the host may move the state next.

State parts:

| Part | Kind | Holds |
|---|---|---|
| `mla_lat.<block>` | per cell, on the block's card | 1,024 B FP16 (`f16`, today's default) or 544 B INT8 (`q8`) |
| `mla_kpe.<card>` | per cell, a run per MLA block | 128 B a block |
| `kda.<card>` | fixed | each KDA block's recurrent state, then its convolution tail |
| `rope.<context>` | per cell, host, 1 B | only past the trained context: the rope level of the position's row |
| `meta` | fixed, host | the position the recurrent state stands at |

With a drafter (unit 4) three more parts, on the block's card - the last of the split, where the engine loads the
block: `mtp_lat` (per cell, the block's own lat rows, 1,024 B FP16 / 544 B INT8 a position - the same figure as
`mla_lat`), `mtp_kpe` (per cell, the block's own k_pe rows, 128 B a position) and `mtp_h` (fixed, the ring of hidden
rows its step reads, 256 rows of `n_embd` floats - 4.0 MiB). They are ordinary parts: the store grows, windows,
parks, checkpoints, saves and loads them.

A call must start at `meta`'s position or at 0; anything else is refused by name. The latent rows are a part a block so
that a growing chat moves one block's rows at a time: the plan books half of the largest part beside the rows (3.5 GiB at
1M for one part a card, 0.5 GiB for one a block). A chat of the published file takes 8,064 B a position in `f16`,
4,704 B in `q8`, and 74.9 MiB fixed. The format is the host's `--kv` / the config's `"kv"`; a save of the other format is
another identity and is not loaded.

**1M.** As today, a chat is plain up to 262,144 positions; the call that passes them turns the stored rows once
(`Model::rope_raise`) and the rest is written at the YaRN level. Two differences. A long new prompt is read in calls, so
its first 262,144 positions are computed plain; `saguaro-ling` reads it as one call, all at the YaRN level. And a chat
rolled back below the line has its rows turned back (`elastic::yarn_undo_scale`). The Store's checkpoint takes `meta`
back but not the rows, hence the level beside the rows. A call that fails while it turns rows marks them mixed, and only
a call at 0 is taken then. The factor is context / 262,144, so the part's name carries the context: saves of another
context setting are not loaded.

**RAM.** `Placement::expert_ram_bytes` says what the experts take in RAM at most - every expert at its real size, the
ceiling. The grant (`planner.hpp`, `grant_expert_ram`) is the out path: the experts past what the cards hold, at the
plan's own cache's real on-card number; the figure goes to the family (`ModelConfig::expert_ram_bytes`) as the store's
budget, and the store ranks the off-card experts first - what the grant does not hold is read from the drive. The chats
are planned with the room the cards' side and the granted experts leave (`chats_room`), not with what a whole-expert
RAM ask leaves. Nothing is booked where every card keeps all of its experts at the full context. Ling fills it by whole
blocks and reads the others from the drive.

A card that must give way later starts one expert short in each block: the engine keeps RAM copies only for blocks that
are not whole in VRAM, and without a copy a block cannot give.

Placement: equal block ranges in card order, as today's default. The prompt chunk is 256 to 2,048 by the room beside
the dense weights. Refused by name: more than 1,048,576 positions, another K/V format, tensor parallel, other layouts,
pictures, a step wider than one token a row.

**Moving to the shared expert tiers** (`runtime/experts`, `EXPERTS-ON-HOST.md`, not merged here). Nothing of it is copied.

| Here | There |
|---|---|
| `ModelConfig::expert_ram_bytes` | `RamOptions::budget` |
| `grant_expert_ram()` in `planner.hpp` | `expert_ram_budget()` |
| `Layer`: file, offset and stride of gate / up / down, a blob aligned to 256 | `ExpertLayout`: three parts, `align` 256 |
| `Layer::host_blobs`, by block | `RamStore`, by expert, hottest first |
| `read_expert_blob` | `ExpertSource::acquire` |
| `pool_give_gpu`, `pool_take_gpu` | `Residency` with the pool as its `Mover` |

## 3. What the host lacks for Ling

Nothing `saguaro-ling` does for a user is refused here any more: drafts (unit 4) and pictures (unit 5) are on the host.
`serve/families/ling.py` translates `--drafting` / `--spec-k` / `--mtp` to the host's `draft` and `--mmproj` to its tower.

| feature | `saguaro-ling` | host (today) | job |
|---|---|---|---|
| **Pictures** - `--mmproj` and the vision flags | reads them: `ling_vision.cu`'s tower encodes a picture with its 3-axis positions | served (written, not run on a card): `--mmproj` names the tower file the host loads, `--vision off` turns pictures off; the server resizes to the tower's grid, the tower encodes the rows at their 3-axis positions | unit 5 - pictures through the host's tower lending (written) |
| **Drafts** - MTP speculative decoding | `--drafting mtp` / `--mtp` / `--spec-k`: the MTP drafter (`ling_drafting.hpp`) drafts the tokens, `step_window` verifies them | the family calls the engine's `mtp_draft` behind a `ModelDrafter` (unit 4, done); `serve/families/ling.py` translates `--drafting mtp/auto`, `--spec-k` and `--mtp` to the host's `draft` (ling-joined-144); not run on a card yet | unit 4 - done in code; the card test below is what settles it |

The gaps in detail:

1. **Giving RAM back.** The experts' RAM is booked at the load and stays: parked chats that need more go to the session
   files. The shared RAM store gives way by expert; Ling gets that by moving onto it.
2. **RAM by use.** The planner knows the machine's RAM, not what other programs hold now. The engine takes the smaller
   of the booking and what is free less 8 GiB; the chats' share is not corrected.
3. **A guarantee for every chat.** The plan wants room for all `--parallel` chats at the full context. `saguaro-ling`
   starts several chats at 1M and lets them share what there is.
4. (closed) **Drafts.** The MTP block's own K/V and its ring of hidden rows are three state parts (`mtp_lat`,
   `mtp_kpe`, `mtp_h`, section 2), the `ModelDrafter` is the family's `LingDrafter` over the engine's `mtp_draft`, and
   `step_window` / `commit_window` run `Step.width > 1` (unit 4); `serve/families/ling.py` translates the old settings
   to the host's `draft` (ling-joined-144). The block's experts are booked in the head card's pool
   (`Options::host_mtp_slots`) and are never given way - the drafter's is the one part of the pool that is pinned.
5. **Rows in one step.** A step still runs its rows one after another by default (as `--parallel` has always done):
   N chats share one chat's speed. It is no longer the only mode, though (ling-batch-144, unit 6): the engine's
   `host_bind_rows` / `step_rows` run a step's R rows x W cells in ONE forward - every row's attention on its own
   state, every layer's expert work grouped over all the rows' tokens, R == 1 the single-row path at full speed -
   and the step's rows' drafts go through one engine call (`mtp_draft_rows`). The family runs them behind
   `SAGUARO_LING_SHARED_STEP` (OFF until measured: unset or 0 the rows run one after another as before, and it only
   engages above `--parallel` 1), the plan books the multi-row buffers with it on, and a step that cannot share - a
   turning row, rows at another rope level, a fresh row at pos 0 - runs a row at a time. Unit 6's card measure
   ("2 and 4 chats faster than taking turns") is what turns it on.
6. (closed) **A client's cancel inside a read call.** The host raises the stop flag for the chat being read too (`HostLoop::cancel`),
   so a read on several cards ends between blocks.
7. **Reads beside answers** (`reads_beside`); pictures with their 3-axis positions are unit 5 (written, not run on a card).
8. **Room after the load.** Exact in the plan: the BLAS workspace (32 MiB, QFN's) and the prompt kernels' rows (72 MiB).
   Not measured: the kernels' code (144 MiB) and a chat's recorded step (8 MiB), and AMD's libraries (320 MiB, Hy4's figure).

## 4. Units

| # | Unit | Lines moved or new | Done when |
|---|---|---|---|
| 1 | Family, plan, one and several cards, several chats, saves (done, not run on a card) | ~900 new, ~220 moved | the card test in `REPORT-ling-host-143.md` passes |
| 2 | `q8`, 1M, the experts' RAM in the plan, the pool grows back (done, not run on a card) | ~350 | the same test, steps 5 to 8 |
| 3 | Onto `runtime/experts`: RAM by expert, give-way, the drive's cache (done, not run on a card) | ~600 | no slower than `saguaro-ling` with a third of the experts outside VRAM |
| 4 | Drafter: two parts, `ModelDrafter`, windows (done, not run on a card) | ~900 | greedy text the same with drafts on and off |
| 5 | Pictures through the host's tower lending (done, not run on a card) | ~800 | the picture smoke of `saguaro-ling` |
| 6 | One forward for several rows; reads beside answers (done, not run on a card; behind `SAGUARO_LING_SHARED_STEP`, off until measured - ling-batch-144) | ~1,500 | 2 and 4 chats faster than taking turns |
| 7 | `families/ling.py` and the server use the host (done, not run on a card; the drafting translation is ling-joined-144) | ~200 | no target slower than `saguaro-ling` |

Each unit builds alone and leaves `saguaro-ling` as it is. Tensor parallel (`--tp 2`) follows unit 6.

## 4a. Measured (Tesla T4, 2026-12-28, Maya-S IQ2_XXS, FP16 K/V, greedy; `saguaro-ling` = the old program)

| | host | `saguaro-ling` |
|---|---|---|
| one card, 300 tokens, four prompts | 38-41 tok/s, first word 0.1-0.9 s | 37-40 tok/s, 0.7-0.8 s |
| one card, a 43K read (both cards tried) | 85-88 s | 81-84 s |
| ... again after a restart | 0.9 s | 83 s (reads it anew) |
| two cards, 300 tokens | 47-50 tok/s | 47-48 tok/s |
| two cards, a 43K read | 44.3 s | 44.4 s |
| two cards, two chats at once | 25 + 25 tok/s | not served |
| a chat beside an 18K read, one card | 17 tok/s | 8.4 tok/s |
| a picture (shapes, colours, text) | right; the next turn 1.6-3.5 s | the server never passed pictures on |

## 5. The card tests, in the order to run them

One list, consolidated from the three unit reports (`REPORT-ling-experts-144.md`, `REPORT-ling-draft-144.md`,
`REPORT-ling-server-144.md`). **One Tesla T4 (sm_75) first** - the measured card - then any other NVIDIA card of
compute capability 6.1 or newer (a P40 / GTX 10, not a P100) and the RX 9070 XT (HIP) after. `<gguf>` is a
Ling-3.2-air GGUF that carries the MTP block (`blk.42`); nothing here was run on a card - these are the commands the
manager runs and what each must show. `DEFAULT_HOST` stays `False` until step E3 passes.

**A. Build and carry (T4 first).**

- **A1.** Build the model host with the family and the tests:
  `cmake -S . -B scratch/build-t4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON`
  then `cmake --build scratch/build-t4 -j 6 --target saguaro-model`. Must come out: rc 0, no errors. (The pair and
  the P40: the same with `-DCMAKE_CUDA_ARCHITECTURES=61`; the RX 9070 XT: the HIP build, `compile_engine_hip`.)
- **A2.** `./scratch/build-t4/saguaro-model --engines` must print `saguaro-model: carries the Ling family` - the line
  `serve/families/ling.py`'s `carries_ling` reads; a host without it is refused by name at the start.

**B. The drafter (unit 4 - the newest code; `--draft` is its switch).**

- **B1.** `./scratch/build-t4/saguaro-model --pack <gguf> --family ling --devices 0 --draft 0 --describe` - the parts
  and the booking: `mtp_lat` / `mtp_kpe` / `mtp_h` in the state (section 2), `caps.drafts: ["mtp"]`, and the head
  card's line carrying the block (its `cache_slots` up by `n_expert`, `mtp_work_bytes` + `mtp_read_bytes` in its work).
- **B2.** `... --draft 3 --plan` - the plan fits with the block's weights (0.055 GiB), its buffers and its 512 expert
  slots booked; the load line says which of the three the drafter is (on / no room / no block).
- **B3.** `... --draft 3 --serve` and one greedy chat (temperature 0, a fixed seed): the load line says "the MTP block
  drafts", the done line's "drafts accepted x of y" is **not** zero, and the answer's text is **byte for byte** the
  `--draft 0` answer to the same prompt and seed. This is unit 4's "greedy text the same with drafts on and off".

**C. The experts' tiers and the give-way (unit 3).**

- **C1.** At the load of B3 (or `--devices 0` with a chat): `ling experts: the shared tiers - the RAM store N experts
  (X GiB of the Y GiB asked) ...` and `ling experts: the shared residency - the pool's M slots on 1 cards ranked by
  the profile's counts ...`.
- **C2.** One chat decodes; no `could not be read` line.
- **C3.** When the host takes VRAM back (a chat grows): `ling elastic: CUDA0 layer L gives expert E's slot back (...)`;
  at a quiet point: `ling elastic: CUDA0 layer L takes expert E back (...)`. A RAM give-way shows in the host's own
  give-way log (rank 5, `expert_ram_tier`), the store's count dropping; the refill that reads it back in rides the
  source's stats. **The drafter's block is the one part of the pool never given** (question 1): no `gives expert ...
  back` line ever names the block's layer (`blk.42`).
- **C4.** The old program unchanged: `saguaro-ling` with the same pack logs the old lines (`ling ssd: ...`) and no
  `shared tiers` line.

**D. The drafter's robustness (unit 4 runs 4-8).**

- **D1.** The same chat sampled (`temperature 0.8`, one seed): one seed, one text, run twice - identical.
- **D2.** Two chats at once (`--parallel 2 --draft 3`): both answers whole, neither's drafts leaking into the other.
- **D3.** A chat parked in mid-answer (`--session-dir`, kill, restart, continue): the drafts' K/V (`mtp_lat` /
  `mtp_kpe`) and the ring (`mtp_h`) come back with it and the answer continues from the right position.
- **D4.** A chat past 262,144 positions (`--max-context 524288`): the block's rows turn to the YaRN level with the
  trunk's and the answer stays whole (the re-review's RopeGuard crossing).
- **D5.** `--draft 0` after all of it: no drafts offered, and the block's memory is the only difference.

**E. The server path (unit 7).**

- **E1.** Serve the new path: `SAGUARO_LING_HOST=1 ./saguaro.sh` (the switch read from the environment or the config's
  `env`). Send one fixed greedy request (temperature 0, a fixed seed) and a second the model would end on
  `<|im_end|>` / `<|endoftext|>`; record both answers, the usage figures and `nvidia-smi`'s VRAM.
- **E2.** Serve the old path: `SAGUARO_LING_HOST=0 ./saguaro.sh` - `saguaro-ling` (unset: the host on one or two NVIDIA cards, since 1.4.4).
  Send the same two requests; record the same.
- **E3.** The parity checks: (a) the greedy answers from E1 and E2 are byte-identical; (b) the stop-set request ends
  where `saguaro-ling`'s does (Ling's template uses neither `<|im_end|>` nor `<|endoftext|>`, so the host's extra stop
  tokens must not fire); (c) the VRAM from E1 is within `saguaro-ling`'s from E2 for the same pack and quant - book
  the figure. Then the engine's own card tests: `ctest --test-dir scratch/build-t4 -R ling` (`ling_kernels_test`,
  `ling_mv_heads_parity_test`; `ling_spec_test` is the CPU fake-card stand-in).
- **E4.** Flip the default - only after E1-E3 pass: set `DEFAULT_HOST = True` in `serve/families/ling.py` (the one
  constant), re-run E1 and E2 without the environment variable, and `saguaro-ling` yields to the host.
