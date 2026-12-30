# DS4-LAYER-SPLIT.md - DeepSeek over several cards on the model host: the layer split

The record of PLAN-ds4-layer-split-145 step 1 (written down with file:line, before any change), and the design note
the later steps extend. Base: saguaro/q1-int-145-prep at 853c20868b; every line number below is that commit's.
Scope: ref/MAP-ds4.md section 3 step 4's FIRST PART ONLY - the layer split; TP and EP pairs are later jobs
(PLAN-ds4-layer-split-145.md:2). Rules: ref/RULES.md; the goal: ref/PORTS.md; docs/design/DS4-ON-HOST.md:138-139
(unit 5: "Several cards. Layer split first (one part a source per card that reads it), then TP, then EP pairs
0-1 / 2-3; `Placement` from the engine's split"). The map's line ranges are stale against this commit (checked:
dm:18038-21228 now holds the flow/copy-ahead, helper-check and CPU-lane code); the ranges below are re-found by
content.

## 1. How the old engine splits layers over cards

The engine (src/ds4/ds4_model.cu, `Model::load`) splits at load, into `groups` - runs of devices that hold the
same layers. With `--tp 1` (what the model host runs) every device is its own group and the split is a pure layer
split: contiguous layer ranges, one card each.

- **Groups** (dm:4990-5014): runs of `o.tp` devices of one kind (their memory within a small share,
  ds4_tp_kind.hpp, #1276); a device unlike the next stays alone; `tp_all` (tp == the device count) makes one
  group of every GPU whatever its kind. At tp 1: one group per device (the loop's `tp` = 1 short-circuits the
  same-kind walk, :5004).
- **The split** (dm:5197-5224): contiguous layer ranges, each group's share of the total by its free memory.
  `avail[gi]` = sum over the group's members of `max(0, free0 - keep_b - 400 MiB)` (:5199-5203);
  `need_sum` = the head's bytes + every layer's `dense_bytes + blob * n_exp` (:5204-5205, `blob * n_exp` the
  layer's routed experts); layers walk in order - the drafter's (DSpark) blocks first, on the first GPU
  (:5210-5214) - and a layer moves to the next group when `cum + lb/2 > target`, `target` the running share
  (:5218-5221). So: which layers go where is priced by each card's free memory against the bytes it must hold.
- **The chunked-prompt refinement** (dm:5228-5271): with a prompt chunk (`chunk > 0`), 2-6 groups and no
  `SAGUARO_DS4_SPLIT`, a DP over contiguous cuts picks the split that streams the least into its busiest member
  - a chunk's groups run as a pipeline and its slowest stage sets the pace (:5225-5227); the cost of a range on
  a group (:5247-5251) is the experts the card's VRAM cannot hold after the dense bytes (a TP member's dense
  priced x1.3), over the members. `cap` per group is its members' free memory less a 1.1 GiB chunk-buffer share
  (:5230-5241); the head's bytes come off the last group's cap (:5241).
- **Overrides**: `SAGUARO_DS4_SPLIT=a,b,..` - the trunk layers each group takes, the drafter staying with the
  first, leftovers to the last group (dm:5273-5284); `SAGUARO_DS4_DSPARK_GROUP` - the drafter's blocks on a named
  group, requiring `SAGUARO_DS4_SPLIT` (dm:5285-5300).
- **Layer -> device** (dm:5302-5305): `l.dev = groups[l.grp].mem[0]`, the group's lead; `l.nm` the group's width
  (the drafter's blocks whole on the lead). `head_dev = L[g.nl - 1].dev` (:5329) - the head rides the last
  layer's card, and `forward_serial` refuses any other shape (:26389-26392, "the head is not on the last layer's
  GPU"). A card whose free memory cannot hold its layers' dense weights refuses at the load (:5332-5359).
- The old program's `--layer-split` is accepted and ignored: src/ds4/ds4_main.cpp:5487 ("the server's (this
  engine balances its own split)").

## 2. The hand-off between cards

- **Serial path** - what the model host runs (`par = o.threads || tp > 1` is false there: the host does not run
  the engine's thread lane, serve/families/ds4.py:44-45): `forward_serial` (dm:26338-26394, "one thread: the
  layers device after device, the hand-offs through pinned memory and events"). At a layer whose device differs
  from the last (:26352): the four rows - `h` (T*H*D*4), `pre` (T*8*4), `topk` (T*topk_stride*4),
  `cand` (T*cand_stride*4) - copy D2H into the sender's pinned bounce `a.bounce` (:26358-26362), an event
  `a.ev_out` is recorded (:26363), the receiver's stream waits it (:26365) and the rows copy H2D into `b.h`,
  `b.pre`, `b.topk`, `b.cand` (:26366-26369).
- **The bounce** is per device, pinned host memory: `Dev::bounce` (dm:763), allocated at the load
  `halloc(d.bounce, bounce_bytes(), ...)` on the device's NUMA node (:5562-5563, DS4_NUMA_STAGE),
  `bounce_bytes()` = `kWin * (hc*dim*4 + 8*4 + topk_stride*4 + cand_stride*4)` (dm:13723-13725) - a whole
  window's four rows.
- **Threads path** (`forward_par`, Options::threads, ds4_model.hpp:64): a host thread per GPU enqueues its
  layers, the hand-offs host-mapped - not the host's path (the host refuses --threads, serve/families/ds4.py:44).
- **DS4_DECODE_TRIM 8** (opt-in): the same hand-off through the device's host-mapped `dhand` rows and a flag -
  `xfer_put` on the sender, `xfer_get` on the receiver, no runtime copy or event (dm:21401-21422 for the
  drafter's blocks; the head's gather rides the same shape, :26187-26213).
- **The drafter's blocks** hand theirs the same way when a block lands on another card than the last
  (dm:21426-21439: "its rows through pinned host memory, as a layer split's groups hand theirs: h, then pre").
- **K/V sources** do not cross cards in the hand-off: each source's compressed rows and index keys are staged
  per source on the source layer's device (`Src::h_ckv` / `h_ik`, dm:5577-5580; the pipe's copies at
  dm:29355-29374) - a card reads its own sources' rows, which is why DS4-ON-HOST.md:138 says "one part a source
  per card that reads it".

## 3. Piped decode

`SAGUARO_DS4_PIPE=1` (dm:29269-29278): a layer split's GPUs at once, two groups of conversations in flight -
a step's work queued on each GPU's own stream, the hand-off ordered by an event, so a second group's step queued
behind the first runs its early layers on the first GPU while the first group's later layers run on the next.
Two slots (`PipeSlot pslot[2]`, dm:29291) each carry the staging buffers a step stages through the host or
leaves for a later read: the embedding rows, the Engram rows, each GPU's hand-off bounce and event, each source's
rows for the other GPUs, the head's logits (dm:29279-29290). `pipe_ready()` (dm:29306-29325): the switch on,
conversations attached, `!par`, no helper, no dumps, no EP, no ERNIE, at least 2 groups, every trunk layer whole
on one GPU (`l.nm != 1` refuses - a TP layer's the plain split's, :29318), the CPU-lane layers all on one GPU
(:29313-29323, the lane answers in order from that one GPU), `2 * lane_n < kRing`. `pipe_make` (dm:29335-29389)
makes slot 1 at the first pipelined step and logs one line (:29386); `pipe_point` (dm:29391-29406) re-points the
model's staging at the slot; `pipe_submit` (dm:29410+) queues one token into each of n conversations, with its
own error text (:29412). A pipelined step seeds no drafter rings and collects no profile (dm:29277-29278); the
expert cache's tick waits for none in flight (`pipe_tick_due` / `pipe_tick`, dm:29326-29333).

## 4. What the old engine's speed rests on

- The split priced by free memory, refined to the least streaming into the busiest member (the chunk pipeline's
  slowest stage sets the pace, dm:5225-5227).
- The prompt chunk's default (dm:5042-5058): 2048 on one GPU, 4096 on several, 8192 with the experts read in
  place - with the measured figures in the comments (a 16K prompt at --tp 9: 896 -> 1336 tok/s; decode 54.4 ->
  52.3 tok/s at 3.5 bits; 2 V100 ~24 GB: a 3K prompt 343/347/335, 8K 567/675/654, 29K 675/870/994 at chunk
  4096/8192/16384). `file_experts` auto (dm:5020-5041): the experts read in place where the VRAM does not hold
  them and the RAM this process can get does not hold them either.
- The hand-off's cost per boundary per window: four rows through pinned host memory (serial), or the host-mapped
  xfer under DS4_DECODE_TRIM 8 - the decode's per-step PCIe traffic is `hc*dim*4 + 32 + topk + cand` bytes per
  boundary times the window.
- Piped decode overlaps two conversation groups across the split's GPUs (decode latency hiding; the two-slot
  staging is what keeps them apart).
- The head on the last card, its logits gathered across the head group's members (dm:26162-26215).
- The engine's own split search prices a decode window the way exec::choose prices a plan (exec's header says so
  itself, choose.hpp:15-16: "the way the engine's own split search prices a decode window").

## 5. What the seat reports today with 2+ cards

Every path refuses by name today; nothing multi-card exists on the host side yet.

- **serve** (serve/families/ds4.py): `len(updates["devices"]) > 1` refuses - "the model host runs DeepSeek on
  one card yet; several cards are a later unit" (:145-146); `--layer-split` is refused by name - "a hand layer
  split is not on the model host (its split is the family's even one)" (:61); `--tp` above 1 refuses - "tensor
  parallelism is a later unit" (:121-122), `--tp 1` a way-note (:118-119).
- **the family's report** (models/ds4/ds4_pack.hpp `describe_host`): with `cfg.devices.size() > 1` the spec's
  placement is layout "single" with no devices and the note "ds4: DeepSeek-V4.1 runs on one card on the model
  host so far (N named)" (:465-468, :474-478). The one-card placement (:479-500) books every layer on
  `cfg.devices[0]`, the state parts on that one card (`host_state(p, lay, dev)`, :471; the parts' `dev` at
  :290-312), the experts' RAM ask, `logits_dev` on it.
- **the host** (app/model_host): `host_plan` (host_main.cpp:578) takes the placement's branch (:583-586) and
  `card_demand` (host_plan.hpp:113-119) returns the family's note as the why - "the family placed nothing on
  these cards" when there is no note, else the note itself; the plan fails with it. (host_main.cpp:622-626's
  "reports no placement, so it serves one card" line is the no-placement-at-all shape - QFN's before its split
  search, host_plan.hpp:116 - not ds4's: ds4 does report a placement, with the note.)
- **the seat** (models/ds4/ds4_runtime.cpp): `bind()` passes `o.gpus = cfg.devices` (:189) and sets
  `o.host_state = true` (:213) - but the engine refuses that shape at the load: `o.host_state && gpus.size() != 1`
  fails with "the caller's state: one GPU so far" (dm:4633-4636; the comment at :4629-4632 says ERNIE's MLA
  caches and more than one GPU are refused by name). The seat's own figures are one-card too: `host_state_bytes`
  priced off `plan->devices[0]` (:211-216), the planned-vs-loaded line compares `devices[0]` only (:277-278),
  the load line says "one card" (:320-323), and the give-way answers the first card only - `give_way` /
  `take_back` return 0 for any other dev (:509-510, :528-529; "The give-way answers the first card only (unit 5
  covers several)", :520-521).
- **the engine's multi-card capability exists, but only off the host's path**: the groups/split/bounce/pipeline
  above run under the old program (saguaro-ds4 / maya-ds4), which never sets `Options::host_state`
  (ds4_model.hpp:82-86: "One GPU." for the caller's state; ds4_pack.hpp:26-27 says the old program never sets it).

## 6. What this job changes (steps 2-3, per the plan)

- **Step 2 - the placement comes from the shared parts**: the family gives costs per layer (weights, K/V per
  token, experts); runtime/exec's rule splits them; `--layer-split` still means the same; any number of cards.
  Today exec's LayerSplit rule (choose.hpp:388-413) splits `n_layers` over the cards proportionally to their
  VRAM (`detail::split_layers`, choose.hpp:181-208) off `ModelShape`'s whole-model figures (facts.hpp:70-78:
  n_layers, n_experts, weights_bytes, expert_bytes, hidden, act_bytes - no per-layer costs); the family's
  describe_host must price the split from the pack's own per-layer bytes (the engine's own need figure,
  dm:5204-5205, is the shape: dense + experts per layer, the head on the last card) and report one
  `DevicePlace` per card with its layer range, its weight bytes and its state parts on that card
  (StatePart::dev, model.hpp:103-115 - "the card the part's VRAM region lives on under the family's placement").
  The engine must then run the split the host planned: the seat passes it (the engine's own manual split is
  `SAGUARO_DS4_SPLIT`, dm:5273-5284 - layer counts per group, the drafter with the first), and the engine's
  host_state refusal for the layer-split shape (dm:4633) lifts - the shape is the plain split's: every trunk
  layer whole on one card, the state's parts the caller's (seq_attach, dm:12858-12907, points a conversation at
  the caller's regions; the host allocates each layer's part on that layer's card).
- **Step 3 - the hand-off goes through runtime/exec's Comm**: what exec's Comm lacks for this is exactly what
  made the other families' hand-offs family-local - `Comm::send` / `recv` move a buffer to "the same offset" on
  the peer (comm.hpp:100-117, a symmetric allocation), while the layer split's hand-off moves between two
  different buffers, one per card (nc_comm.hpp:6-7 says it for NemoChonk; glm_tp_comm.hpp:36-39 for GLM's).
  That move goes into runtime/exec once, with a test (runtime/exec/tests/comm_test.cpp), the DeviceApi shape
  (device_api.hpp) carrying the driver calls so the CPU build and gpu::fake run one code path (nc_comm.hpp:8-9).
  The engine's own code the Comm replaces is then deleted in the same commit - scoped by "maya-ds4 still builds
  and runs": what the old program's paths (threads mode, DS4_DECODE_TRIM 8, the drafter's blocks, the piped
  decode) still reach stays until those jobs, and what the host's path replaces goes.
- **Step 4 - the fake-card tests**: 1, 2, 3 and 4 cards - the split at the borders, unequal cards, a chat that
  grows on one card while another has room, give-way on one card; ctest, serve.test_ds4_host, the CUDA build of
  saguaro-model + maya-ds4, HIP syntax, tools/check_env_ban.py. Nothing keyed on a card's name; no four-card
  lockstep run planned (PLAN-ds4-layer-split-145.md:9).