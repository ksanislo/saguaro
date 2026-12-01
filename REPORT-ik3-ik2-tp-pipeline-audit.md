# REPORT-ik3-ik2-tp-pipeline-audit - Inkling 2 Mini on 4 T4s: 2 x (TP 2) pipeline stages

Ken 11-30, PLAN-ik3-ik2-tp-pipeline-audit.md. Read-only audit + design; **no engine code changed** (the plan: "Design
(no code)"). Everything below is read from this worktree; line numbers are HEAD (3d430a95b) unless a commit is named.
Nothing measured (the plan: "measure nothing"); every figure marked (est.) is arithmetic from cited constants.

## 0. What was read, and one finding before the five answers

**Finding: `docs/TOPOLOGY.md` does not exist** - not in the tree, not in any branch's history (`git log --all --
docs/TOPOLOGY.md`: empty; `git ls-files | grep -i topology`: empty). The plan's machine facts (GPU 0-1 one socket, 2-3
the other, peer copies only within a pair, cross-socket = a copy through the host; `--tp 4` refuses with "every pair of
its GPUs needs peer access"; `--tp 2` on one pair 72.6 tok/s write / 1453 tok/s 8K read, 11-30 clocks locked) are
taken as given, and what the tree does have is cited instead: the machine is the 4x Tesla T4 16 GB box, "PCIe 3.0 x16,
2x Xeon E5-2660 v2, 251 GB RAM" (docs/BENCHMARKS.md:21), and its Mini `--tp 2` row reads 72.3 tok/s (72.1-72.5) / 976 /
1456 (docs/BENCHMARKS.md:26, docs/SPEEDS.md:9). The refusal message the plan quotes is verbatim at
src/ik2/ik2_main.cu:8432-8433, and its own hint says today's answer: "on a PC whose GPUs are peers only in pairs,
`--tp 2` over one pair (CUDA_VISIBLE_DEVICES)".

Read: src/ik2/ik2_main.cu (Config/loop 240-331, `--tp` 6262-6361/8184-8210/8413-8436, the split 3556-3700, the forward
hop 6883-6937, layer->device 8981), src/mm3/mm3_link.cuh (whole), docs/INKLING2-MINI.md, docs/INKLING2.md section 8,
docs/BENCHMARKS.md, docs/SPEEDS.md, docs/DIVERGENCE.md:430-463, upstream's `--gpus N` from the u85 intake:
commit 02610a5ec (branch `saguaro/q1-u85-merge`) `src/ik2/ik2_main.cu` 3616-3760/5293 (dumped to
scratch/upstream-u85-ik2_main.cu), and the live cross-socket pipeline this box already runs for another model:
engines/qfn/src/program/generate.cpp:10520-10574.

**Does something like this exist already?**
- For **Inkling 2 / ik2**: three multi-GPU modes, none a stage pipeline. `--gpus 2` = the split (`TwoGpu`,
  ik2_main.cu:3556-3587): GPU 0 runs everything, GPU 1 holds "the next experts by the profile's picks a byte" and runs
  a token's picks of them; its prompt helper `Pf1` explicitly copies through pinned host memory "no peer access between
  these cards" (:3638-3641). `SAGUARO_IK2_EP` / old `SAGUARO_IK2_TP` (:400-410): expert / expert-width parallel over
  two GPUs, "the older two-GPU modes are outside the preview" (:7992). `--tp N` (:6262+): every member holds 1/N of
  every layer's heads, experts' width **and K/V cache of every layer** - it replicates the model's depth on every card,
  so it adds no context capacity; it requires every member pair to be a tested peer copy because the two per-visit
  sums are peer reads inside the token's CUDA graph (:8413-8433, :6284-6298). `--gpus 3..8` is refused at :7978-7979.
- **Upstream's `--gpus N` (the u85 intake)** extends the split, not the pipeline: "GPUs 1 .. N-1 each a TwoGpu of its
  own (g_peer, device order), each holding a further share of the experts - the next by the profile's picks, as many as
  its free memory holds" (02610a5ec:3624-3627; `kMaxPeers = 7` at :3681; the order at :5293), with `SAGUARO_IK2_PART`
  splitting every miss' rows across every PCIe link (:3700+). GPU 0 still keeps the whole K/V cache and every prompt -
  so upstream's 8 cards add expert-cache VRAM and fetch bandwidth, **zero context gain**. That branch is not in HEAD
  (`git merge-base --is-ancestor efd95c42f HEAD` fails; HEAD refuses 3+ GPUs at :7978). Orthogonal axis: could later
  give each stage a peer of its own.
- The mechanism IK3 needs does exist twice: (a) ik2's own **layer-split hop** - `Layer::dev` ("the layers in equal
  runs", :270, assigned at :8981 as `l * n_gpu / c.n_layer`) and forward()'s hop block :6887-6904, which copies the
  stream, the block states and the position across and - already fixed for exactly the plan's hard case - "A hop inside
  a looped core's later pass: the layers over there read their messages from the pass before's bank, filled on this
  GPU - it goes along too (#1107)" (:6897-6900); (b) **gpulink** (src/mm3/mm3_link.cuh), built for "maya-mm3's layer
  split, maya-ik2's two-GPU split": per-pair peer / driver-copy / pinned-host two-half-piece streaming, tested copies
  both ways (#1100: a PHB pair took peer copies and delivered 99.6 % of the bytes wrong), and `pick_by_time` measuring
  driver vs host-staged round trips in us (:1-8, :86-241, :250-353, :358-389).
- And the box runs this today for another model: QFN's layer split stages "hand off ... in mapped host memory" unless
  `SAGUARO_P2P_HANDOFF=1` finds peer (engines/qfn/src/program/generate.cpp:10542-10574), and it does 45.4 tok/s at 1M
  context on all 4 T4s across the sockets (docs/BENCHMARKS.md:21). A cross-socket host-staged stage pipeline on
  mangonel is proven ground, just not for ik2.

Baseline to beat (docs/DIVERGENCE.md:442-445): the live group `inkling-pairs` runs **two instances**, `--tp 2` per
socket pair: 72.6 tok/s each, 138 tok/s together, 128K context each. IK3 is only interesting for one conversation
deeper than one pair holds before its elastic K/V spills (~128K configured, ~360K to the spill, est., section 3).

## 1. Where the stage cut goes, and why

Model facts (docs/INKLING2.md:229-232): 24 layers of weights, layers **6..17 run 3 times = 48 layer visits a token**;
C 2304, 24 heads on 8 K/V heads of 128, 128 experts a layer (8 a token), window 1024 on all layers but 5, 11, 17 and
23 - so the cache grows only at **8 full visits** (layer 5 x1, 11 x3, 17 x3, 23 x1): 32 KB a token FP16, 16 KB FP8
(INKLING2.md:297). `n_layer = n_visit - (n_pass - 1) * n_core` and the core bounds are GGUF keys
(`loop.core_start/_end`, ik2_main.cu:8292-8303) - the cut below is stated for Mini's 24/48/6/18 and stays correct for
any looped `inkling2` file because the engine reads them.

**Answer as asked (loop wholly inside one stage):** the cut must sit outside [6, 18), so it is **layer 18 (stage A =
0..17, stage B = 18..23) or layer 6 (the mirror)** - those are the only choices, and there is no balance in them: 42
of 48 visits on one stage, 6 on the other (1:7), and the growing (full) visits split 7/1, not 4/4. Decode latency is
a sum (one stream is strictly A-then-B), so it equals today's `--tp 2`; the context bottleneck is the 42-visit stage,
growing at 14 KB a token against today's 16 with a somewhat smaller expert tier - **~1.3-1.5x, not 2x** (est.) -
while one pair idles ~88 % of every token. That is the honest quantification of "the hard case": a loop that must not
cross is a loop that eats 36 of 48 visits and 7 of 8 growing caches on one side, and no cut around it balances work.

**Recommended design: cut the visit list, not the layer list.** The two boundary-crossing cuts, quantified:

| cut | work split (visits) | hops a token | growing (full) visits per stage | expert bytes per card | verdict |
| --- | --- | --- | --- | --- | --- |
| layer 6 / 18 (loop whole) | 6 / 42 | 1 | 7 / 1 (the loop's stage keeps 11 and 17 x3 plus 5 or 23) | all experts follow the cut, no replication | ~1.3-1.5x (est.), the 42-visit side idles nothing, the 6-visit side idles ~88 % of every token: fails the point |
| **pass boundary: A = pass 0 of all 24 layers, B = passes 1-2 of the core** | **24 / 24** | **1 (A->B after pass 0)** | **4 / 4** | A all 24 (7.4 GiB/card, = today), B core only (3.2 GiB/card; core dense + experts replicated across stages) | **balanced, 1 hop, 2x per-card cache** |
| layer 12 (splits the core) | 24 / 24 (6+18 vs 18+6) | 5 (3 of them cross back) | 4 / 4 | A 3.2 / B 4.2 GiB/card - halved everywhere | balanced, max context room, 5x the hops |

Why the pass-boundary cut is the one: per token the engine runs pass 0 (layers 0..23, embedding through layer 23) on
stage A, **one** hand-off, then passes 1 and 2 of the core loop entirely inside stage B, then the head (the head rides
with the last stage, B, as it does with `g_cur`'s device at forward's end). The loop's cross-pass data - the bank - is
exactly what the existing hop already carries, and only at the pass start (:6899-6900: later passes read "the pass
before's bank"; the bank "does not change within a pass", INKLING2.md:271-272 - so B's second pass reads B's own bank,
local, and only the A->B hop at the pass boundary moves it). The per-layer messages are produced and consumed within
one visit (`msg` at :6924-6930), never cross. The 8 growing visits split 4/4 (5,11,17,23 pass 0 on A; 11,17 passes
1-2 on B), each stage's tp-2 pair splits those heads by 2: **8 KB a token FP16 per card against today's 16**. Work
splits 24/24 (288 us a visit -> ~6.9 ms a stage, (est.)). The layer-12 cut keeps every layer on one stage (no expert
duplication, least VRAM per card) at 5 hops and 3 back-hops B->A - keep it as the variant the first card measurements
can promote; both live behind one flag value.

What must stay where it is: each stage is a `--tp 2` pair with **peer access inside** (the per-visit sums are remote
reads in the token graph, :6284-6298, :8413); the cross-socket edge is gpulink host-staged (driver copy only if its
tested copy wins `pick_by_time`). Device order per the plan's pair layout: stage A = GPUs 0+1 (pair, peer ok), stage
B = GPUs 2+3; cross edges 1->2 / 3->0 style hops all go through the host pair of pinned halves (mm3_link.cuh:358-389).

## 2. The per-token hand-off cost vs the cross-socket link

Estimates only, from docs/BENCHMARKS.md:21 (PCIe 3.0 x16, 2 sockets) and the plan's own facts. PCIe 3.0 x16 = 15.75
GB/s raw, ~12-13 GB/s practical D2D; a host-staged cross-socket hop moves each byte out one PCIe and in another
through pinned halves, overlapped by gpulink's two-half pieces (mm3_link.cuh:355-389): sustained ~5-9 GB/s (est.),
but a hand-off is a wait, not a bandwidth - which is exactly what `pick_by_time` measures ("a hand-off is a wait, not
bandwidth", :243-249; it prints "measured: %.0f us a round trip against %.0f us by the driver", :349). Small-message
cost is dominated by 2 async copies + event waits: ~30-80 us a hop (est.).

- Decode, the plan's own figure: hidden 2304 x fp16 = 4.6 KB a token; the engine actually moves fp32 plus the block
  states (residual block 6 -> the stream + ~4-5 states, INKLING2.md:232, hop copies at :6892-6896): ~(1+5) x 2304 x
  4 B = ~55 KB, plus the ~5-state bank where a hop starts a later pass (:6899-6900 - for the pass-boundary cut, that
  is every hop). At 5-9 GB/s the bytes are 6-20 us; with
  latency ~50 us a hop. A decode step at 72.6 tok/s is 13.8 ms (BENCHMARKS.md:26) -> **pass-boundary cut (1 hop):
  ~0.3-0.6 % off the token; layer-12 cut (5 hops): ~1-3 % (est.)**. Both invisible against the box's own "drifts by
  about a tenth between runs" (INKLING2-MINI.md:115).
- Prompt: the hop carries the chunk: at `--chunk 2048`, ~(1+5) x 2048 x 9216 B ~ 115 MB fp32 -> ~13-23 ms (est.) at
  5-9 GB/s against ~1.41 s a chunk at 1453 tok/s (the plan's read figure; BENCHMARKS.md:26: 1456) = **~1-1.6 % a
  chunk**, scaling with `--chunk` at the same ratio. The hop overlaps stage A's next chunk if the staging is
  double-buffered (section 4, P4b); unmapped today: forward()'s hop is a synchronous `cudaMemcpyPeer` after a full
  stream sync (:6891-6896) - and a peer copy is precisely what the cross-socket pair must not be.
- Sanity from the live box: QFN crosses every stage boundary of its 4-card layer split through mapped host memory
  (generate.cpp:10542-10545) at a bigger per-boundary message than Mini's (its Qwen hidden is wider) and still writes
  45.4 tok/s / reads 649-953 tok/s at 1M on this machine (BENCHMARKS.md:21); and ik2's own T4 pair already ships a
  per-token two-card protocol today (`two_send`/`two_take` per MoE layer over the link, :3591-3636) inside the split's
  ~51 tok/s (INKLING2-MINI.md:105). A cross-socket hop once a token is, by both precedents, nothing.

## 3. Expected decode / read vs `--tp 2`, and the VRAM context gain

Per-visit cost is unchanged (a stage is the same T4 pair doing the same tp-2 visit), so per-token **latency is a sum
of 48 visits either way**: one stream cannot go faster - 4 cards buy depth, not speed.

| | today: 2x T4, `--tp 2`, 128K | IK3 pass-boundary (rec.) | IK3 layer-12 |
| --- | --- | --- | --- |
| decode (single stream) | 72.3-72.6 tok/s (BENCHMARKS.md:26, plan) | ~-0.5 %: ~72 (est.) | ~-2 %: ~71 (est.) |
| read (single stream) | 1453-1456 tok/s 8K (same) | ~same serialized; **up to ~2x (est. 1900-2700)** with chunk pipelining across stages (A on chunk n+1's pass 0 while B loops n) | same ceiling, +5 hops/chunk overhead ~-1.5 % |
| aggregate multi-stream | 2 instances on 2 pairs: 138 tok/s, 128K each (DIVERGENCE.md:442-445) | bounded 2x of one instance only via `--parallel` over tp - refused today (:8205): same as today until that lands | same |
| context (FP16 cache) | measured fill 125K of 131K, 1 GiB held (INKLING2-MINI.md:176); spill room ~5-6 GiB/cache per card (est. below) | ~2x before the elastic K/V spills (stage A ~780K against today's ~360K, est.) | ~2.5-3x - 1M FP16 fits (est.) |

The context numbers, from the cited constants - cache growth 32 KB a token FP16 / 16 FP8 at the 8 growing visits
(INKLING2.md:297); experts 14.7 GiB + dense 1.1 GiB (INKLING2-MINI.md:249); layers 0-19 NVFP4 / 20-23 Q8_0
(INKLING2.md:243-244) so a 12-layer cut is ~6.4-8.3 GiB and a stage's dense share ~0.3-0.6 GiB. Cache room a card has
once experts, dense, the 1 GiB `SAGUARO_IK2_ROOM_MB` and chunk-2048 work buffers (~1-2 GiB (est.)) are paid:

| context (one conversation, `--chunk 2048`) | today 2 cards, FP16 | today, FP8 | IK3, FP16 (pass / layer-12) | IK3, FP8 |
| --- | --- | --- | --- | --- |
| 128K | fits - measured (INKLING2-MINI.md:176) | fits | fits with ~3-5 GiB/card spare - room for drafting back on, `--chunk 8192`, the drafter's window | fits |
| 512K | cache 8 GiB/card > ~5.5 GiB room: **elastic K/V spills to RAM** (ik2_vmm.hpp) | ~4 GiB/card <= room: fits, little spare | **fits, no spill** (4 GiB/card <= ~5.5 room on the pass cut's A; ~9 room on layer-12) | fits with >5 GiB/card spare |
| 1M | 16 GiB/card: no - today a 16 GB card needs KV streaming at 1M (INKLING2.md:310-312) | 8 GiB/card > room: spills | FP16: spills on the pass cut's stage A (8 GiB > 5.5), **fits on the layer-12 cut (~10.2 GiB room)** | **fits on both cuts** (4 GiB/card) |

So: "2x the VRAM for context" is real but only for the boundary-crossing cuts - 128K becomes boring, 512K stops
spilling, 1M fits in VRAM FP8 on the recommended cut - and it is ~1.3-1.5x (est.) at best for the
loop-inside-one-stage cut the plan asked about, paid for with one pair idle 88 % of every token. The rooms are
arithmetic (est.), to be re-measured at build time (section 5, m4); what is
solid is the mechanism: growing visits 8 -> 4 per stage -> per-card cache growth 16 -> 8 KB FP16, exactly half, on
every crossing cut.

## 4. The work, sized in files/functions, phased

Engine: src/ik2/ik2_main.cu only (plus tests/tools/docs); serve/qfn_engine.py untouched; no QFN changes.

- **P0 - probe (no behavior change; see section 5).** Add a link-probe path reusing `gpulink::Links::setup` over the
  4 devs inside the existing `--tp` peer test (ik2_main.cu:8413-8436, gated by `SAGUARO_IK2_LINK_PROBE=1 --gpus 4`):
  print `lk.say` + `pick_by_time` us for the two pairs and the two cross edges, exit. Half a day; answers everything
  in section 5 without the pipeline. (mm3_link.cuh is already included for the split, :32.)
- **P1 - structure.** `--tp N --stage S` (S in 1..4, N*S <= 8): parse at :8190-8210 (`n_gpu = g_tpn * g_stage`, pair
  order 0,1=A / 2,3=B), `check_preview` :7958-8002, refuse list extended (:8195-8206: `--parallel`, KV q4/streaming
  carry over; GGUF-only), g_tpm members indexed s*N+m (:344-347), per-stage `gpulink::Links` (inside: keep the
  all-peer die at :8431; between stage leaders: a Links with host-staged fallback), per-stage `tp_init` (:6310-6336)
  with the receive slots now stage-local. ~1 day; still single-stage behavior.
- **P2 - routing.** `Visit.mem` (:323) carries (stage, member); build V per stage in visit order and keep the main V's
  union list for serving state (:344-345), `bind_visit` (:348-355) indexes `g_tpm[stage*N+member]->L`; `Ly.dev` at
  :8981 becomes `tpN > 1 ? stage_of(l) * N + tm : ...` with `stage_of` = the chosen cut (pass-boundary: stage by
  `Visit.pass`; layer-12: by `l`; both read the GGUF's `loop.core_start/_end` at :8294, nothing hardcoded).
  Expert/dense loading already walks `Ly.dev` (:8977-8990). ~1-2 days; unit-test on the visit list (a layer's visits,
  its K/V and conv states belong to the visit - :317-331 - unchanged by the cut).
- **P3 - the token's hop (decode).** The cross-stage state (stream h, block states, pos, and at each pass start the
  bank + `lp_pre`, per :6910-6922) moves on a parity pair of pinned halves between stage leaders, mirrored to the
  leader's partner by the existing in-pair peer mechanism (the same shape as `tp_push`/`tp_reduce`'s send/receive
  slots + events, :6300-6359): stage A's graph ends, host-ordered hop (outside the CUDA graph - gpulink's piece
  ping-pong cannot be captured), stage B's graph starts: `g_tpgraph[4]` (:6308, tp_token_launches :6372, tp_token
  :6618-6655) splits into `g_tpgraph_stage[2][4]` + the hop. ~2-3 days; the decode-loop event discipline is the risk
  (the parity rule at :6266-6269 is the model to copy).
- **P4 - the prompt hop.** tp_forward's visit loop (:6657+) is already a host loop with a sync per visit
  (DIVERGENCE.md:444-445) - insert the chunk hop at the stage boundary via `gpulink::Links::copy` (mm3_link.cuh:358),
  replacing the plain-`cudaMemcpyPeer` hop of forward()'s non-tp path (:6887-6904) for cross-stage use (that block
  keeps working inside a stage where peer holds). **P4b (the read gain, optional, split off):** double-buffer the
  staging so stage A streams chunk n+1's pass 0 while B runs chunk n's loops - the `--prefill-pipe` shape QFN runs
  (serve-side plumbing engines/qfn/serve/server.py:1954). ~2 days + ~2 days.
- **P5 - fit, serve, docs.** The resident-path fit (:8760) per stage (each stage's cards must hold *their* layers'
  experts - the pass cut's replication means A needs all: keep the die message honest per stage); the elastic VMM is
  per-device already (ik2_vmm.hpp) - verify per-stage `kv_cap`; INFO/memory lines (:11096-11114, the `gpus` count
  becomes N*S with a stage breakdown); saguaro.py's setup: offer the layout only when pairs test peer and the cross
  edges test clean (reuse P0); docs: INKLING2-MINI.md's layout table + a row "four T4s, 2+2 sockets: `--tp 2 --stage
  2`", SETTINGS.md rows (`SAGUARO_IK2_HOST_STAGE` already documented by mm3_link's messages), BENCHMARKS/SPEEDS rows
  once measured. ~2 days + the report's measurement pass.
- **P6 - deliberately out of phase 1.** Drafting stays off as under `--tp` today (window queued, taps at visits 5/23/41
  cross the cut - :6932-6937, g_final_tap 3 for the looped model :1849; the drafter-spare VRAM on stage B invites
  revisiting the dropped "4-card drafter split", DIVERGENCE.md:459-463, on its own merits); `--parallel` over tp
  (:8205) unchanged; EP/old-TP/CPU-lane/offload-path refusals stay refused (:8195-8203).

Ordering: P0 gates everything; P1-P2 land inert (`--stage` default 1 = today's behavior); two stages decode from P3
and read prompts from P4; answers must be
bit-identical to `--tp 2` (the hop moves whole fp32 states without touching sums - the same argument as :3561-3563,
and the same check: the `--dump` per-visit seams of ik2_main.cu:22-23, diffed; this tree's harness for the answer
level is tools/ik2/kl.py, docs/INKLING2.md:56 - `tools/ik2_compare.py` is named at ik2_main.cu:23 but is not in
tools/ here).

## 5. What to measure first on the card, if built

In order, on mangonel with clocks locked (the 72.6/1453 discipline), pair = GPUs 0+1 first:
1. **m1 - the cross edges, before any code**: P0 probe's `Links.say` for pairs (0,1) / (2,3) (expect peer, since
   `--tp 2` runs there) and edges {0,2} / {0,3} / {1,2} / {1,3} (expect "through host memory (no peer access)" or a
   passing driver copy) - and `pick_by_time`'s us a round trip at both hop sizes: ~55 KB (decode) and ~115 MB
   (chunk-2048). A driver copy that "delivered 99.6 % of the bytes wrong" (#1100, mm3_link.cuh:4-5) is exactly what
   the probe catches before any pipeline trusts it; the 20 s test-copy hang message (:164-168) names
   `SAGUARO_IK2_HOST_STAGE=1` as the escape hatch.
2. **m2 - decode hop cost in situ**: 10K-token answers at 8K deep, `--tp 2` vs `--tp 2 --stage 2`, cut pass-boundary
   vs layer-12; expect >= 97 % of 72.6 on the 1-hop cut. If not, the hop is inside a sync stall, not on the link.
3. **m3 - stage asymmetry**: per-stage ms/visit (the engine's own lap profiler, `g_pf` at :6905/6960, extended per
   stage) - a visit is not flat in ms across layers (layers 0-19's experts are NVFP4 on the tensor cores, 20-23 Q8_0,
   INKLING2.md:243-244, 266-267), so the 24/24 visit split need not split 24/24 in ms; measure both stages and slide
   the cut until they match (the pass cut can move layers 20-23's pass 0 to B, the layer-12 cut slides by layers -
   each full visit it moves also re-splits the growing cache, 4/4 -> 5/3).
4. **m4 - the VRAM rooms of section 3's table**: with `--stage 2` up, read the per-card free figures (the `tensor
   parallel: GPU %d %.1f GiB free` line, :6332-6333, per stage) at 128K/512K/1M FP16/FP8 and restate the spill
   thresholds from measured free bytes, not the (est.) rooms.
5. **m5 - read pipelining**: 30K-prompt reads, P4 vs P4b (`--chunk` 2048 and 8192): the read gain is the design's only
   speed claim; treat anything under +30 % as P4b not paying and keep the hop serialized.
6. **m6 - answers**: diff the `--dump` per-visit files (ik2_main.cu:22-23) against the same tokens through `--tp 2` -
   expect bit-equal (section 4's argument) - and tools/ik2/kl.py against SQ-20 unchanged (INKLING2.md:56; the
   6e-3..7e-3 router near-tie KL of INKLING2.md:245-247 is the floor, not a regression to chase).

## Open questions

1. **docs/TOPOLOGY.md is cited by the plan but does not exist here** (section 0). If Ken has it outside the repo, its
   numbers should replace the (est.) ones in section 2; if it was meant to be added to the tree, that is a separate
   small doc task (BENCHMARKS.md:21 + DIVERGENCE.md:442-443 + the :8432 message are the tree's current truth).
2. The live fleet already runs **two** `--tp 2` instances for 138 tok/s aggregate at 128K each
   (DIVERGENCE.md:442-445): IK3 serves one conversation at 2x context at ~1x speed - is that the goal (long-context
   users) or should the same work instead fund 2-instance orchestration? (Not asked to decide; the plan's premise was
   context.)
3. The u85 branch's `--gpus N` multi-peer split (kMaxPeers, 02610a5ec) is not in HEAD and is orthogonal (expert
   VRAM, not context); if it lands, does a stage want a *peer* inside it (2+2 becomes (1+1)+(1+1) experts-wise), and
   do the two designs share the Links plumbing? Needs the u85 merge's decision first.
4. `--parallel` over tp is refused (:8205); without it a stage pipeline's 2x aggregate ceiling is unreachable in one
   process - keep refusing, or is that the follow-up that makes IK3 also a multi-user box?
5. Pass-boundary vs layer-12 cut: m3 (stage asymmetry) decides; the design keeps both behind one flag value until the
   card says.
6. The layer-12 cut's 5 hops/token include 3 back-hops B->A; the pass cut needs a host->B leader copy per token -
   whether a *pull* (B leader reads A leader's pinned half, one DMA start instead of an event chain) is cheaper is a
   detail for P3, settled by m1's round-trip numbers.

## Method

Read-only audit: no source, test, or doc file was modified (this report is the only change), so no test module was
named by the plan and none was run; the engine does not build in this worktree as part of the audit. Everything cited
above was opened and read at the quoted lines; upstream's `--gpus N` was read from the worktree's git history (commit
02610a5ec on branch saguaro/q1-u85-merge, dumped to scratch/upstream-u85-ik2_main.cu, scratch/ is gitignored).
