# DeepSeek-V4.1-Flash on the model host

Today `saguaro-ds4` (target `maya-ds4`, `src/ds4/`) is a whole program: engine, conversations, memory, serve loop.
On the host the engine keeps the model and its experts; the host keeps the conversations, the queue, the sampler and
the protocol. This file says who does what, what the host lacks for this model, and the units left.

State 2026-12-28 (ds4-pictures-144, unit 6): the serve side is ported - a `saguaro-ds4` config runs on the model host with
`SAGUARO_DS4_HOST=1` (`serve/families/ds4.py`; the shared machinery is `serve/families/host_port.py`): every old setting
is translated to the host's own way or refused BY NAME (this file's open units are refused by name - tensor parallel,
several cards, the RAM/SSD expert store, ERNIE; the drafters are the host's now - `--dspark on/off/none`
maps onto `SAGUARO_DS4_HOST_DRAFT` and the config's `draft` width one to one, `--dspark-conf` is refused with a note
that the host has no confidence floor to set - and the pictures are the host's now, unit 6 below: `--vision on/off`
is a note either way, the tower standing or falling with the pack); a layout the host does not run yet falls back to
`saguaro-ds4` with one log line. `saguaro-ds4` stays the default (`DEFAULT_HOST` in `serve/families/ds4.py`, flipped
after the card tests below). Setup pairs the DS4 build with a `saguaro-model` that carries the family
(`HOST_FAMILY_TARGETS` in `saguaro.py`). No card has run any of this.

ds4-joined-144's review read the four jobs together and answered with file:line, in `REPORT-ds4-joined-144.md`: the
give-way is safe while a drafted step runs - it moves expert granules only, never a conversation's state or a draft ring
(`el_layers_ok` skips the drafter's layers and the take pool carries only the expert tail's granules,
`src/ds4/ds4_model.cu:2071-2102`; the take stands before the step begins, `runtime/sched/src/host_loop.cpp:1814/1945`);
the plan books the drafter, the rings and the take's slots each exactly once, drafting on and off - the blocks' rings
are two allocations, the engine's own `l.win` at the load (`src/ds4/ds4_model.cu:8630`, booked in `Work::spec`) and the
host's per-conversation `drafter_rings` part, each booked once and pinned by `ds4_pack_test.cpp:145-203`; a width-1
step after a partly refused window reads committed state only (`keep()` commits the kept rows, undoes the rest and
seeds the blocks' rings with them, `models/ds4/ds4_runtime.cpp:343-361`). The card tests are the one ordered list below.

## Who does what

| today in `src/ds4/` | on the host |
|---|---|
| `ds4_main.cpp`: GEN lines, admission, batching, PAUSE / STOP, stop words, INFO lines | `runtime/sched` + `runtime/wire` |
| `ds4_main.cpp`: conversation slots, restore points, session files, turn saves (`ds4_slots.hpp`, slot_save/load) | `runtime/conv` Store over the family's state parts |
| `ds4_model.cu`: elastic K/V pool, `el_*`, who gives memory to whom | Store regions + host plan; experts give way through `Model::give_way` (unit 2) |
| `ds4_model.cu`: sample, log-probabilities, penalties | host picker over the logits window |
| `ds4_main.cpp`: arch defaults, NUMA policy, shipped expert profile, module warm-up | `ds4_startup.cpp` + `ds4_module_warm.cpp`, called by both programs (unit 1b, done) |
| `ds4_model.cu`: load, dense layers, experts in VRAM / RAM / SSD store, CPU lane, prompt chunks, decode | stays: called, not copied |
| `ds4_model.cu`: DSpark drafter, verify windows, draft cost | `Model::drafter()` + host draft widths (unit 4, done) |
| `ds4_vision.cu` | `Model::tower()` - the seat, `models/ds4/ds4_tower.hpp` (unit 6, done) |
| `ds4_model.cu`: layer split, TP, EP pairs, read helper, piped decode | stays in the engine; the placement reports it (unit 5) |

## How a conversation's state is the host's

The engine already keeps a set of pointers a conversation (`SeqState`) and swaps them in. `Options::host_state` (off by
default; the old program never sets it) lets the caller supply them: `Model::seq_attach()` points an engine
conversation at the host's regions before each call. The engine then holds nothing between calls, so any host
conversation can use any engine slot. The parts, in order (`models/ds4/ds4_pack.hpp`):

| part | kind | bytes |
|---|---|---|
| `rings` | fixed, card | every trunk layer's window ring (128 x 528) and each compressor's partial group (2 x ratio x 512 x 4) |
| `kv.<layer>` | per cell, card | one a KV source: ceil(288 / ratio); rows are packed, a row a completed group |
| `index_keys.<layer>` | per cell, card | one a KV source an indexer layer reads: ceil(80 / ratio) |
| `engram_tail` | fixed, host | the last (n-gram - 1) Engram tokens: the look-back at a read's start |
| `drafter_rings` | fixed, card | with `SAGUARO_DS4_HOST_DRAFT=1` and the pack's DSpark blocks (unit 4): one window ring a block (128 x 528), the rows `draft()` chains from and `spec_commit` seeds with what the host kept |

A V4.1-Flash conversation is 920 bytes a token (0.90 GiB at 1M) plus about 2.6 MiB of rings. K/V formats are unchanged. `bind()` compares
this layout with the engine's own (`host_layout()`) and refuses a difference. The older `describe()` counted index
keys for every indexer layer; the engine only keeps them for KV sources, so the host uses the layout above.
The last part is unit 4's and last on purpose: `regions()` reads the parts in order, and a layout that grew a part in
the middle would silently mis-assign every part after it. With the switch on the engine carries the blocks too
(`Options::dspark`), `host_layout()` reports their rings, and the check above carries `drafter_rings` /
`drafter_ring_bytes` - so the two agree or `bind()` refuses.

`Options::host_state_bytes` keeps the card room the host allocates after the load (rings x rows, K/V at the context, the
largest part's copy while it grows, logits window, 128 MiB) free of experts.

## What the host lacks for this model

1. **Experts in RAM / on SSD.** The planner already splits a model's experts over VRAM, RAM and SSD, but the host gave
   the conversations it parks all of that RAM too. Now the family asks for the experts' own sizes (`Placement::expert_ram_bytes`),
   the plan grants, the chats get the rest; with less than all of them granted the engine reads them from the files.
   Still different: the engine copies only with 16 GiB to spare (its margin and the auto rule), the planner does not know that.
2. **Experts leaving the card: done for one card** (unit 2 below - `Model::host_give` / `host_take` behind
   `DS4_HOST_GIVE_WAY`, off until measured). The engine takes at most the plan's slots (`Options::host_cache_bytes`) and
   keeps the whole context free from the start; what it holds less than the plan's figure at the load gives way to the
   growing conversations and comes back. What is left: the pair - the give-way answers the engine's device 0 only
   (unit 5).
3. **CPU lane.** The host has no line for its threads; the engine picks them itself.
4. **Pairs of cards (EP).** `DevicePlace` cannot say "this expert is served by the other card of the pair".
5. **Reads beside decode.** The engine's reader works on its own streams and wants a conversation of its own for the
   whole read; the host's read call is one chunk.
6. **Turbo.** The host carries one on/off per row, DS4 has two levels (`set_turbo`).

7. **Start-up before CUDA.** `bind()` runs after the host has asked the cards for their memory, so a
   `CUDA_MODULE_LOADING` the engine sets there comes too late. Only `DS4_MODULE_WARM` and `DS4_READ_HELP` want one (both
   off). The NUMA policy holds for the threads the engine starts, not for the host's own.

None of these stops one chat on one card; none was built here.

## The engine's own buffers in the plan

`src/ds4/ds4_work_mem.hpp` counts them from the pack's numbers with the engine's own lists: a window's buffers, the prompt
path's fixed part, its ring at the most it can be (400 MB; the real size follows the measured link), a multi step's rows, the
load's small conversation. The slots of the pulls count only on a card that does not hold every expert.

With unit 4's drafter on the engine's `spec_bufs()` stands and the load allocates more (unit 4): a trunk layer's verify
backups (`kWin` rows of ring backups at every layer, and on a KV source of ratio > 1 its compressor's snapshot - a ratio
group a conversation - and its rows), and the DSpark blocks' own window rings, which `seq_attach` points at the host's
`drafter_rings` part instead. `ds4_pack.hpp`'s `work_of` books them (`Work::spec`, in `card()`, so in `DevicePlace::work_bytes`
- the figure `bind()` prints planned against loaded); the head device's own few (`d.tap`, `d_confv`, `d_ints`, `d_specq`)
are left out, under a MiB between them. The blocks' weights are booked apart, as `weight_bytes`.

**The rows of a prompt chunk** (1.8 GiB for 8K tokens, 3.5 for 16K, 7.1 for 32K). A GGUF pack's lie in expert slots when the
card's room for experts holds them twice; else the engine takes its own. `chunk_pick()` applies that rule to the room left with
every chat at the whole context, less 1.25 GiB for the engine's reserve: rows that do not fit twice are booked. The engine
takes no longer default chunk than the one planned (`Options::host_chunk`), so it can not choose rows the plan did not see. On
a card near the limit that is a shorter chunk than `saguaro-ds4` would take, and slower long reads. An EXL3 pack's are always booked.

With the give-way on (`SAGUARO_DS4_HOST_GIVE_WAY`, off until measured) that price is the load's, not the whole context's
(`ds4-read-yield-145`): the chats' K/V is booked at the load's cells - the Store's first size, `min(ctx, 4096)` - because the
experts give their room back as the chats grow (unit 2), so the room `chunk_pick()` prices against is the bigger one and the
chunk longer. Its buffers must still fit when the chats have grown, so the rows must then lie in expert slots - the lent
buffers above, borrowed for the run and handed back after (the engine's loan guard gives the conversations' given granules
back first) - and where they cannot lend the chunk keeps the whole context's price and its own buffers, the worst case it
always was. One clause of the load's line says which price the chunk took.

**Host RAM** (`DevicePlace::host_bytes`): the embedding, three sets of a chunk's rows, the ring's stage in RAM, the request
ring, the swap, refill and pull stages, and the Engram rows' cache at its most (256 MiB, not pinned).

V4.1-Flash GSQ-RCO, 2 chats: 1,122 MiB of card buffers at 1M context, 968 MiB at 128K, 173 MiB of pull slots; RAM 2.7 GiB (16 GB
card, 1M) to 4.3 GiB (24 GB). Not counted: cuBLAS's workspace, the kernels' code, the load's own short-lived stages. The lists
are a second copy of the engine's, so `bind()` prints planned against loaded and says when the load took over 16 MiB more.

## Units left

Each is at most about 2,000 moved lines and builds alone. Every new behaviour behind its own switch, off.

1. **1a. Card check of this step** (no code): the list below's first test. (`REPORT-ds4-host-143.md`, which this line
   once named, was removed from the root; its text lives in git, 6673babe12.)
   **1b. Setup parity: done**, not run on a card. bind() still never writes `<pack>/expert-profile.bin`.
2. **Experts give way**: done on the host branch (the state and the plan below), behind `DS4_HOST_GIVE_WAY` (off), not
   run on a card - the list below's third and fourth tests.
3. **Read beside decode.** `reads_beside()` over the engine's reader; needs lacking item 5.
4. **DSpark drafter: done** on the host branch, behind `SAGUARO_DS4_HOST_DRAFT` (off), not run on a card - the state below.
   **Lookup windows are still left** (`Options::lookup`'s prompt lookup: the same `drafter_rings` part is not needed, but
   `spec_bufs()` already stands with the drafter, so the backups are booked either way).
5. **Several cards.** Layer split first (one part a source per card that reads it), then TP, then EP pairs 0-1 / 2-3;
   `Placement` from the engine's split.
6. **Pictures: done** on the host branch (the state below), the tower standing or falling with the pack - not run
   on a card, the report's commands.
7. **RAM and SSD store:** `--ssd-cache` and `--mmap-experts` as family settings.
8. **HIP.** Link the same objects on RDNA4; the seam uses only calls the engine already makes there.
9. **Switch-over.** Setup and server configs, saved conversations, then delete the serve loop, slots, sampler and
   elastic pool from `src/ds4/`. Only after equal text and equal speed on every card type.
ERNIE-5.5 shares the engine but has MLA caches of another shape: refused by name until it has its own parts.

## The card tests, in order

ONE list, the smallest machine that holds a test first. Every test below fits one 16 GB card; a 24 GB card runs them
all, with its own higher free-VRAM figure. None has run - no card in any of these worktrees. Run them in this order:
each test's answers are the one before it's compared against. Clocks locked as for every measurement (`ref/RULES.md`).
The commands were gathered from this file's unit sections and the task reports the root no longer carries
(`REPORT-ds4-host-143.md` at 6673babe12, `REPORT-ds4-give-144.md` at e73f84601e); `REPORT-ds4-draft-144.md` was never
committed.

The pack for every test: `/data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya` - the smallest, served in
production before, and the one `tools/card_tests/dspark1214_arms.py` ran DSpark on (that program's own, at
`SAGUARO_DS4_DRAFT_VRAM=32` / `SAGUARO_DS4_DRAFT_COST=1`), so its DSpark blocks (block 5, markov rank 256, target
layers 37-39) are what the host's drafter reads. A pack without the blocks offers no drafter (`caps.drafts` empty):
tests 2's arms 2-4 and tests 4-5 would then have nothing to draft - the load's `[ds4]` line says which ran ("the DSpark
drafter is on" / "no drafter").

Build once (the arch the box's card wants; 75 is the T4's, 61 the P40's):

    cmake -S . -B build-host -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
          -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_DS4=ON
    cmake --build build-host --target maya-ds4 saguaro-model -j6

**1. The serve parity (unit 1a; one card, no drafter).** `bench/ds4_host_check.py` runs both programs over the same
prompts:

    python3 bench/ds4_host_check.py --old build-host/saguaro-ds4 --host build-host/saguaro-model \
          --pack /data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya --ids prompt.ids --device 0 --n 128 --out <dir>

A prompt of about 300 ids, then one of about 9,000 (past the read chunk and the engine's own scratch rows); the script
starts the host at two chats and 32K context (its own defaults: `parallel: 2`, `--max-context 32768`). **Expected:** exit 0. Every host answer (alone, after another chat, next turn, two at
once, after a restart) matches `saguaro-ds4` for at least as many tokens as two `saguaro-ds4` runs match each other
(answers are not bit-equal from run to run - an expert's sums depend on where it runs; if the two old runs part early,
compare KL against the old-against-old spread). In the host's log: no "PAST THE PLAN" beyond the expert cache, no
error, and the `[ds4] planned / loaded` line never says "MORE than planned" (that would mean `src/ds4/ds4_work_mem.hpp`
misses a buffer).

**2. The four drafting arms (unit 4; two chats, temperature 0, one seed).** The same prompts over four loads, each a
fresh server (`P` is the pack above):

    saguaro-model --pack P --family ds4 --parallel 2 --serve                                    # (no drafter)
    SAGUARO_DS4_HOST_DRAFT=1 saguaro-model --pack P --family ds4 --parallel 2 --serve --draft 0    # (loaded, offers nothing)
    SAGUARO_DS4_HOST_DRAFT=1 saguaro-model --pack P --family ds4 --parallel 2 --serve --draft 15   # (the drafter's own width)
    SAGUARO_DS4_HOST_DRAFT=1 saguaro-model --pack P --family ds4 --parallel 2 --serve --draft 15 --draft-fixed

`--draft 15` is the cap `serve/families/ds4.py` now translates `--dspark on` to; the host clamps it to the drafter's
own width (`max_drafts()` - block 5, two chats: an even share of the 16-row verify window, the way `draft_width()`
takes it). **Expected:** the same tokens with drafts on and off (greedy); one seed one text over two runs of one arm;
two chats answering at once; a chat parked in mid-answer resuming to the text it would have reached. The parked and the
ending chats are ds4-joined-144's item 3 on a card: a width-1 step after a partly refused window must read committed
state only (`keep()` undoes the rejected tail and seeds the blocks' rings with the kept rows,
`models/ds4/ds4_runtime.cpp:343-361`) - one divergent token after a park or an ending is that item's fault, by name.

**3. The experts give way (unit 2; two chats).**

    DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 saguaro-model --pack P --family ds4 --parallel 2 --serve

`DS4_CHECK_ELASTIC=1` compares the bytes of every granule and RAM copy as they are given and taken
(`src/ds4/ds4_model.cu:11705`, the message at :12284). Grow one chat past the load's state (the experts give way), end
it, let the host go idle (the experts come back), repeat three times. **Expected:** "every byte as given" (no
mismatch), no "PAST THE PLAN" (`app/model_host/host_plan.hpp:835`), free VRAM back at its first figure after each
idle, answers like the switch-off run's.

**4. Both switches at once (ds4-joined-144's item 1: the give-way while a drafted step runs).**

    SAGUARO_DS4_HOST_DRAFT=1 DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 \
      saguaro-model --pack P --family ds4 --parallel 2 --serve --draft 15

Test 3's procedure with the two chats drafting throughout. **Expected:** test 3's, and the answers identical to test
2's third arm's. The give-way moves expert granules only - never a conversation's state, never a draft ring
(`el_layers_ok` skips the drafter's layers and the take pool carries the expert tail's granules,
`src/ds4/ds4_model.cu:2071-2102`; the take stands before the step begins, `runtime/sched/src/host_loop.cpp:1814/1945`)
- so a byte not as given, or an answer apart from arm 3's, is item 1's fault, by name.

**5. The measurement (last; it needs the runs above stable).**

    ./tools/card_tests/draft_measure.py CONFIG --port 8099 --out scratch/draft_measure --max-tokens 256

`CONFIG`: the DeepSeek config as `serve/families/ds4.py` now translates `--dspark on` to (`SAGUARO_DS4_HOST=1`, the env
`SAGUARO_DS4_HOST_DRAFT=1`, `"draft": 15`), or the model-host config itself; the arms are off / shipped / depth sweep.
**Expected:** the acceptance and the verify cost per depth, read off the engine's own per-request lines. Then the speed
runs: short chats with the drafting switch on against off, and with `DS4_HOST_GIVE_WAY` on against off - each switch's
worth against its own off.

## Unit 2: experts give way (plan)

**State.** Steps 1-6 are in on the host branch: the pool's `out` / `give_out` / `refill`, the GGUF recent-slot take and
empty give-back, `host_take_bytes` with the no-granule `el_open` / `el_fill`, `keep_b` leaving out the take while it stands
with `place_experts`'s retry that clears it and places again where a card cannot stand it - the four conditions the step
names, all checked before any tail is allocated, `tail_alloc` / `tail_drop` releasing the tail a second call replaces -
`Model::host_give` / `host_take` wired into `Ds4Model`, and the post-`CacheFit` pinned-capacity re-check (`cache_take_fits`,
host_plan.hpp) that cuts the take to the plan's pinned headroom, booking the take's pinned RAM in the plan by construction.
Each step built alone; CUDA and HIP clean, the CPU tests green, and `ds4_elastic_pool_test` fails when `give_out`'s `out[]`
accounting is broken or when `tail_alloc`'s second call for one device leaks the tail it replaces. The card test has not
run - no card - its commands are in the one list above; the review's fixes and the full record were removed from the
root (`FIX-REPORT.md` and `REPORT-ds4-give-144.md`; the latter's text at e73f84601e).

**Gain.** Today the room of the whole context stands empty while the chats are short. For GSQ-RCO at 1M that is 170 experts with 2
chats (813 instead of 643 on 16 GB, 1,595 instead of 1,425 on 24 GB) and 678 with 8 chats (24 GB). No answer depends on it.

**Why it is not a wrapper.** `el_take` / `el_give_back` do the move already, but:

- `el_open` makes no pool under `host_state`, and the pool's granules go to the engine's own conversations. The host's go through
  the driver, so a given granule must be released to it, and made again on the way back.
- `el_take_refusal` refuses whenever `recent_n > 0`. One GGUF card has 32 recent slots a layer by default (`DS4_LAND`), so on
  one card nothing would ever be taken. The recent slots are the last slots of a layer: they lie in the very tail that gives.
- Whether the tail can give is known only after the slots are placed: `kmax` is the smallest layer's slot count less one, and a card
  that lends no prompt rows has no tail. Experts placed into room that then can not be given back would starve the chats.

**Steps.** Switch `DS4_HOST_GIVE_WAY=1`, off; one load line says the bytes that can move. Each step builds alone.

1. `elastic::Pool`: `give_out(di, n)` releases idle granules to the driver, `refill(di, n)` makes them again; a count `out[di]` that
   `audit()` and `held_dev()` include. Test: `ds4_elastic_pool_test` on its fake driver, with a create that fails half way.
2. `el_take_solo` for a GGUF layer with recent slots. `rc_drain(true)` is there. A recent slot's expert is a copy: clear
   `rc_exp` / `rc_fill` / `rc_land` as the EXL3 branch does, no RAM slot and no file read; on the way back the slot returns empty.
   `el_slot_given` already keeps fills out of a given slot. Drop the refusal for this mode only.
3. `Options::host_take_bytes` = (slots at the load - slots at the full context) x slot size. `el_open` makes the pool with no
   conversation buffers, each sequence's `tokens` set to the context, so `seq_backed`, `el_cover` and `seq_reserve` stay
   no-ops; the load's own scratch K/V keeps its plain allocation (`el_open() != nullptr` at the window buffers and in
   `alloc_seqs`). `el_fill` makes no granules and sets `el_rmax` to the bytes plus two granules.
4. `keep_b` leaves out `host_take_bytes` only while the take stands. In `place_experts`, before the tail is allocated: if the
   refusal is not empty, the card does not lend, `cap < need + take_room`, or `tail_alloc` fails, clear the take and place
   again. Nothing is allocated before that point but the engine's own rows, which are taken once.
5. `Model::host_give(bytes)`: `el_take`, then `give_out`; `host_take(bytes)`: `refill`, `el_give_back`, then `give_out` of what was
   not used. Whole granules (2 MiB); both restore the current device. `Ds4Model::give_way` asks `CacheRoom` first, then this;
   `take_back` the other way round. The host calls both between steps, on the thread that runs them.
6. Plan: a taken expert keeps its bytes twice in pinned RAM (its granule's page and a copy-tier slot); book 2 x `host_take_bytes`
   in `host_bytes`, or drop the page where the copy tier has the expert.

**Card test.** In the one list above - its third test alone, and its fourth with the drafting switch on too: the
procedure and the pass criteria are there.

## Unit 4: DSpark drafts (state)

**State.** Steps 1-5 are in on the host branch behind `SAGUARO_DS4_HOST_DRAFT` (off by default; the old program never sets
`Options::host_state`, so every new engine path stays dark without it): the blocks' rings as the state's last part
(`drafter_rings`, fixed, card) and their bytes booked as weights; the engine's host state covering them (`HostState::dwin`,
`host_layout()`, `seq_attach()` over `nl + nmtp`, and `Model::spec_commit` - `verify_multi`'s rollback and drafter seeding
without its verdict); `Ds4Drafter` over the engine's `draft()`; `decode()` running verify windows of `W` cells a row through
one `step_multi_spec`; `keep()` committing the host's own verdict; and `draft_width()` - the host's draft width, an even share
of the engine's verify window per conversation, the way `saguaro-ds4`'s own round takes it. Each step built alone; CUDA and
HIP clean, the family's CPU tests green, and `ds4_pack_test` fails when `draft_width`'s even share (108 FAILs) or
`work_of`'s booking of the verify backups (3 FAILs) is taken out. The card test has not run - no card - its commands are
in the one list above (the `REPORT-ds4-draft-144.md` this line once named was never committed).

**What moved, and what did not.** `drafter_rings` / `drafter_ring_bytes` in `StateLayout` and `HostLayout`, `dwin` in
`HostState`, `spec_commit` in the engine; `Ds4Drafter`, the window branch of `decode()`, `keep()`, `drafter()` in
`models/ds4/ds4_runtime.cpp`; `draft_width()` and `Work::spec` in `models/ds4/ds4_pack.hpp`. Nothing of `src/ds4/ds4_main.cpp`'s
draft loop is called or wrapped.

**Why not the engine's `verify`.** The design named it; the plan does not allow it - "widths, sampling and acceptance are the
HOST's, nothing of the old draft loop" - and `verify_multi` runs its own draft, sample and accept. So the window forward
(`step_multi_spec`) and the commit (`spec_commit`) are two calls with the host's verdict between them: `decode()` runs the
window and reads back every cell's logits, the host samples, accepts and decides the widths, and `keep()` hands it over.
`spec_commit` is then exactly what `verify_multi` does after its verdict - `rollback_run`, `seed_drafter` with the kept rows,
the step's draft stats - parked and pointed as it is.

**The repeats.** The host repeats a row's last cell past its drafts (`host_loop.cpp`) and this family cannot tell a repeat
from a draft, so a row's whole width goes to the engine. That is sound because attention is causal - row `t` attends rows
`0 .. t` of its own conversation - so the logits the host reads (`0 ..` its accepted drafts) are what a window of exactly the
row's cells would have given, and `keep()` undoes the rest. A shape past the engine's verify window is refused by name rather
than run, and `max_drafts()` keeps the host's widths inside it.

**A drafter error never ends an answer.** `propose()` returns a `Status` the host logs and carries on from
(`runtime/sched/src/host_loop.cpp`); only a `decode()` failure ends a chat, as before.

**Card test.** In the one list above - its second test's four arms (the same prompts, the same temperature 0), and its
fifth for the acceptance and the verify cost per depth and the speed.

## Unit 6: pictures (state)

**State.** Steps are in on the host branch: the tower's facts sized pure and booked (`src/ds4/ds4_vision.cuh`'s
`vision_room_max` / `vision_host_bytes`, transcribed from `VisionTower::load`'s put order and pinned against an
independent hand count by `ds4_pack_test` - at the fixture's geometry, a room of 112980480 and 3523328 bytes of
pinned weights); the pack declaring them (`ds4_spec.hpp`, `ds4_pack.hpp`: `caps.images`, the plan's `Work::vision`
in `host()`); the seat (`models/ds4/ds4_tower.{hpp,cpp}`, new: the IMG1 read with the engine's own bounds, the
BF16 widening, the SVE1 answer - the encoder a `Ds4SpanEncoder` seam, so the tower carries no engine include);
and the runtime's seating (`models/ds4/ds4_runtime.cpp`: the tower made at the bind when the pack carries one and
the engine loaded it - `image_token() >= 0`, a tower that failed to load leaving the engine reading text,
`src/ds4/ds4_model.cu:5055-5063`; `Model::encode_image` behind `Impl::engine_mu`, the lock named at every entry -
`propose()` :125, `prefill()` :331, `decode()` :369, `keep()` :432, the seat's encoder :246; the read's picture
rows placed at the prompt's place). The server's half: `serve/families/ds4_pictures.py` (new: the family's grid
and span over `serve/ds4_vision.py`'s picture code, so both paths size a picture the same way) in the shared IMG1
step (`serve/server.py`'s dispatch, `engine.family` "ds4"), `--vision` translated in `serve/families/ds4.py`.
Each step built alone; the CPU tests green - `ds4_tower_test` (new) fails when the seat's arithmetic is taken out -
CUDA and HIP clean on the changed files. The card test has not run - no card - its commands are in
`REPORT-ds4-pictures-144.md`.

**What moved, and what did not.** `vision_room_max` / `vision_host_bytes` in `src/ds4/ds4_vision.cuh`,
`vision_room()` / `vision_device()` on the engine's `Model`, the vision facts in `models/ds4/ds4_spec.hpp` and
`ds4_pack.hpp`; `models/ds4/ds4_tower.{hpp,cpp}` (new) and the seating and the mutex in
`models/ds4/ds4_runtime.{hpp,cpp}`; `serve/families/ds4_pictures.py` (new), the dispatch's ds4 branch and
`serve/families/ds4.py`'s `--vision`. Nothing of `src/ds4/ds4_main.cpp`'s picture path (`--images`,
`--encode-image`, its GENI file) is called or wrapped; the old program keeps its own and stays the default.

**The mutex, and the gap beside it.** The host's picture step runs the encode on its own thread, beside every
other row's reads and steps (`runtime/sched/src/host_loop.cpp:730-733`), and the engine is single-threaded by
origin - so every engine entry point and the seat's encoder take `Impl::engine_mu`. No call site nests, so there
is no deadlock. The gap stood here until ds4-elastic-arena-145 step 3, stated not hidden: `give_way()` /
`take_back()` - the loop's `card_lend` / `card_back` (unit 2, behind `DS4_HOST_GIVE_WAY`, off by default) - did
not take it, so a give-way could move the tail's granules and the experts under an encode in flight, and the
vision-while-giving-way combination was not serialized. Closed: both now take `engine_mu` for their whole body.
What the gap avoided - the loop's own memory management waiting out the engine section in flight - is the
serialization the pair needs; the wait is bounded, nothing of the seat being called from inside the engine
section (CacheRoom's give/take are bookkeeping, `host_give`/`host_take` the engine's own), so no call site nests.
The seat's ordering and its mutex over a fake engine are pinned by `models/ds4/tests/ds4_giveway_test.cpp`; the
pair's card test - the give-way's switch measured with a picture chat beside it - is owed when the switch is
measured.

**A picture that does not fit ends that request alone.** The seat's `encode` answers false on any picture the
encoder refuses or an abandon arrives, and removes its partial output; the host's picture step then ends that one
request with the tower's own words (`host_loop.cpp`'s `pic_build` at :942, the encode's failure at :1334-1340)
while every other row's read and step carries on - a text answer never waits for an encode (:1279-1280), and an
encode that fails on the card runs again on the CPU (:1393-1402, the room measured, not reserved). A request that
arrives where no tower loaded is refused by name at the admission (:616-621, "its pack carries no vision tower"),
as every admission refusal is. A picture over IMG1's bounds is refused by name before the blob is written
(`serve/img1.py`'s check, the same figures the tower's reader bounds), and the server sizes every picture to the
tower's grid first - the seat's contract (`include/saguaro/model/model.hpp:485`), so the loan covers the worst
case by construction.

**Card test.** In `REPORT-ds4-pictures-144.md`: the build, the start and its load line, the picture request and
its parity against the old program over the same HTTP request, and the concurrency check. The one list above's
tests 1-5 are untouched by this unit (no drafter, no give-way in any of them).
