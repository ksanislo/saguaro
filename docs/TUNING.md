# Tuning guide

What to try on **your** machine, and in what order. [SETTINGS.md](SETTINGS.md) is the complete reference for every
switch; this page is the path through it. Back to the [README](../README.md).

Read it with two things beside you: your config (`saguaro-<model>.json`) and `./saguaro.sh --report`
(`saguaro-report.txt`: this PC, the setup and the engine log's speed lines). Every number below says **where it was
measured** (card, count, CPU); a number measured on one machine is a starting point on another, not a promise.

## 1. First: measure, then change one thing at a time

1. `./saguaro.sh --setup` sizes the config for this PC (GPUs, RAM, SSD); `./saguaro.sh --calibrate` then measures
   what only this PC can answer (about 10-15 minutes, the GPU(s) to itself - stop a running server first). What it
   measures depends on the engine:
   - **Qwen3.8-Flash-Next**: the PCIe share (`--pcie-frac`), the draft floor (`--spec-min-p`) and the CPU worker
     count (`--pool-workers`), and the Lamina drafter on and off (`./saguaro.sh --speed-calibration` measures that
     one again any time). On a layer split the prompt pipeline rate `--prefill-pipe` is this PC's b/a in tokens,
     which the calibration measures too; an unmeasured PC gets `1` (even chunk counts only).
   - **GLM-5.3-Flash**: the CPU lane's threads and the PCIe share (`SAGUARO_GLM_CPU_LANE`, `SAGUARO_GLM_PCIE_SHARE`,
     `SAGUARO_GLM_READ_CHUNKS` when part of the model is on the SSD).
   - **DeepSeek-V4.1-Flash**: the GPU grouping (`--tp`) and `--cpu-threads`, one engine start each.
   - **MiniMax-M3.1-Flash**: the prompt chunk (`--chunk`) and the matrix products' library (`--prefill-gemm`).
   A setting is kept only when it beats the engine's own by over 3%; the result goes into the config, and a setup
   again keeps it.
2. `./saguaro.sh --bench` before and after **each** change (three greedy 256-token answers, the median, plus an
   8K-token prompt; it writes `saguaro-bench.txt`). Runs drift a few percent: repeat a comparison three times, and
   change one thing at a time.
3. `./saguaro.sh --report` to share what you see - a [GitHub issue](https://github.com/ksanislo/saguaro/issues)
   with it is how this guide learns real numbers for machines we do not own.

## 2. By machine shape

### Several cards (a layer split)

- **`--prefill-pipe auto`, measured by the engine.** A split reads a prompt through its stages at once; the chunks are
  sized by this PC's b/a in tokens (a chunk's fixed cost - the expert gather or stream - over a token's). Since 1.3.2
  the setup writes `--prefill-pipe auto`: each stage times the chunks it reads anyway, the engine fits b and a, logs
  `prefill-pipe auto: b/a N tokens from M reads` once and saves it beside the expert profile (`prefill-pipe.txt`) for
  the next start. Our 4x Tesla T4 box seeds it with its measured 1536 (UD-Q4_K_XL) / 6144 (Q8_0) (`auto:1536`); a
  2x P40 box settles near 500 (issue #4). A number (`--prefill-pipe 500`) still fixes it.
- **Balance the split by FREE VRAM per card, not by layer count.** The engine's `auto` split already prices each
  card's room for experts after its layers' weights and state; a hand-written split should leave the cards' free
  VRAM even, and the card that hosts the picture encoder (and the embeddings) takes fewer layers - it needs the
  room. The engine log's per-card slot line, `CUDA0 ... (budget ... free)`, says how much of a card's budget is
  left: one card near zero while another has room is the sign of an uneven split. GitHub #1's hand-written 2x P40
  config split the 48 layers 24/24 and left CUDA0 with a budget of about 2 MiB free while the other card had room:
  the vision encoder sat on that card. `--vram-reserve-mib` (700) and `--vram-reserve-later-mib` ("a card that
  drives no display needs less") set aside the room each card keeps.
- **Pin the clocks on cards that never ramp.** A Tesla T4 idles its clock down while it waits its turn in the
  split: Hy4-Flash on our 4x T4 wrote 7.6 tok/s with the clocks unlocked and 15.4 with them locked
  ([HY4-FLASH.md](HY4-FLASH.md)); our T4 figures are taken locked, as the serving setup runs them:
  `sudo nvidia-smi -lgc 1590,1590` (undo: `sudo nvidia-smi -rgc`). The power cap still applies, so this cannot
  overheat the cards.
- **`--pcie-frac` and the slots.** The share of the RAM-tier experts copied over PCIe and run on the GPU instead
  of on the CPU: a fast link and a slow CPU want more, a laptop's x8 link or a fast CPU want less - `--calibrate`
  measures it. A card behind a narrow slot wants a different CPU-lane count from its neighbour: GLM's
  `SAGUARO_GLM_CPU_LANE0` / `SAGUARO_GLM_CPU_LANE1` (an RTX 4070 Ti SUPER on PCIe 3.0 x4 beside an RTX 5070 Ti on
  4.0 x16: 6 / 2 threads beat the default 4 / 4, [SETTINGS.md](SETTINGS.md)).
- Everything in this subsection was measured on our 4x Tesla T4 (or documented from user reports). **We have never
  measured a multi-P40 split ourselves**: on such a box treat these as "try and `--bench`", and send a
  `--report` back - the guide will cite real multi-P40 numbers when they arrive.

### Qwen4-35B-A3B on several GPUs

The setup splits the 35B's layers across the cards (`--split-gpus N`): every card of a box of matching ones, on mixed
cards the fewest that hold its experts (CHANGELOG 1.2.10). Each card keeps its own layers' hottest experts and its
layers' K/V; what VRAM does not hold is computed on the CPU from RAM. `--split-layers a,b` forces the per-card layer
counts (mixed cards are split by their timed speed and free VRAM). Lock the T4 clocks for any layer split - the
"Pin the clocks" item above; the setup says so.

- **What a split writes** (our 4x Tesla T4, clocks locked, UD-Q4_K_XL; CHANGELOG 1.2.10), tokens/s alone / two chats:
  **33.3 / 54.6** on one card, **46.1 / 81.0** on two, **47.8 / 83.7** on four - more cards never lost. Since 1.2.11
  every expert fits in VRAM on 2 T4s and each card holds ~1 GB more (the split planner counts the engine's real buffers
  and tries smaller ones); `SAGUARO_Q36_VRAM_LEDGER=1` prints what each card's VRAM holds.
- **An uneven split no longer faults reading a prompt** (1.2.12). On an uneven layout - mixed cards, or a hand-written
  `--split-layers` - a prompt read could stop with "an illegal memory access": llama.cpp's MMQ expert kernel reads one
  tile of the row table past an expert's rows before it checks the count, and the tables were sized exactly. They now
  carry 4096 spare zero entries (32 KB a card; the answers are unchanged). `SAGUARO_Q36_MMQ_PAD=0` gives the old exact
  sizes (the crash's repro).
- **Drafting on a split** (1.2.11): a Qwen4 MoE split drafts with the model file's MTP block on its last card - the
  setup turns it on for one conversation decoding alone (`--mtp 3`, a step's drafts chosen by measured cost). On 4x
  Tesla T4 (clocks locked, UD-Q4_K_XL): **1.28-1.31x** alone, the same text as without drafting. Since 1.2.13 the draft
  head reads only the first 65536 token ids (`--draft-vocab`) and the draft chain stays on the GPU: **1.42x** over no
  drafting alone. Several conversations decoding together on a split do **not** draft - in a batch it broke even there,
  so the setup writes `SAGUARO_Q36_MTP_BATCH_MAX=0` for a MoE split (the engine default is 4; on one card up to 4
  conversations draft in one verify window).
- **Pipelined conversations through the cards** (1.2.13). The config's `"parallel"` (the engine's `--batch N`) is how
  many conversations decode together; on a split each GPU now works on another conversation's window instead of the
  cards taking turns - lanes of conversations, a CUDA graph per card part (`SAGUARO_Q36_PIPE=n`, default 4 with the head
  split, else 2; `0` off). On 4x Tesla T4 (UD-Q4_K_XL), counted together: **1.22x** at two conversations, **1.38x** at
  four, **1.70x** at eight (eight conversations **144 -> 253** tok/s); the same text as before (CHANGELOG 1.2.13).
- **The head split** (1.2.13): the last card was the pipeline's slowest, so the output head splits over the last two
  cards when they have P2P (`SAGUARO_Q36_HEAD_SPLIT`; on by default then, f = 0.5; `0` off, a fraction in (0, 1) sets
  f). On 4x Tesla T4, **+4.5%** alone, **+19%** at four conversations (CHANGELOG 1.2.13).
- **Reads beside decoding** (1.2.14 + 1.2.16). A long prompt read on a split pipelines its chunks through the cards
  (1.2.14; `SAGUARO_Q36_READ_PIPE=0` reads as before), and since 1.2.16 each card also runs a small decode copy (a
  decode twin, ~116-156 MiB a card) on high-priority streams beside the read, so the other conversations keep writing
  while it fills the cards: 4x Tesla T4, a 64K-token read while 3 chats write - the read 49.7 s, the chats keep 51 %
  of their speed (1.2.14's pipeline drained after every chunk whenever another chat was writing, so reads went one
  card at a time under load). `SAGUARO_Q36_READ_BESIDE=0` is 1.2.14's behaviour; `SAGUARO_Q36_BESIDE_LANES` (the
  twins' windows in flight, the split's lanes by default; `1` or `0` one at a time) and `SAGUARO_Q36_BESIDE_GRAPHS`
  (the twins' windows as CUDA graphs) tune how much writing runs beside the read. A card with less than 1 GiB of VRAM
  free beside the K/V room makes no twin.
- **Diagnosis:** `SAGUARO_Q36_VRAM_LEDGER=1` (where each card's VRAM goes) and `SAGUARO_Q36_MTP_TRACE=3` (names each
  MMQ step of a prompt read) (1.2.12 / 1.2.13).

**int8 K/V, the RAM spill and the 1M context.** The attention cache is int8 (a scale per 64 values, ~15 KB a position
instead of ~46 KB; `SAGUARO_Q36_KV=f32` is the fp32 reference - it changes the answers) and is backed as a conversation
fills: nothing is set aside at load. Past 32K the setup writes `--kv-resident 32768`: the newest 32768 positions stay on
the card, every position is also kept in pinned RAM, and the older blocks the sparse attention selects are read into a
slot pool on the card - the same bytes, the same answer (CHANGELOG 1.2.10). The context menu runs 32768 to 1048576 (the
native 1M); the setup picks the largest of 1M / 512K / 256K the card and RAM serve - **1M on one T4 with 64 GB of RAM**
(CHANGELOG 1.2.10; [MODELS.md](MODELS.md#qwen4-saguaro-qfn)).

### CPU / RAM

- **The CPU expert pool.** The default is one worker per physical core but the host's (`--pool-workers`);
  `--pool-cores` pins the workers to exact logical processors, `--host-core` picks the host thread's core
  (`first`, `last`, `sibling`), `--pool-affinity auto` puts P-cores first on a hybrid CPU, and `--aux-cpus` says
  where the neither-pool-nor-host threads run. On 2+ sockets `SAGUARO_NUMA_POOL` splits the workers across the
  NUMA nodes (tried by default; `0` turns the split-try off) and `SAGUARO_NUMA_PLACE` places the experts' RAM
  copies on the GPU's node. GitHub #1's 2-socket Ivy Bridge box ran `--pool-workers 15` of its 24 cores with
  `SAGUARO_NUMA_POOL=0`: on a box like that, try the NUMA pool on and more workers, and `--bench` both ways.
- **AVX1 / AVX2 / AVX-512 are chosen at build time**, when setup.py compiles the engine for this CPU - there is no
  switch to change them. A CPU without AVX2 (Ivy Bridge, the #1 box) runs the engine's AVX1 rows; Zen 4 and
  Skylake-SP and later get the AVX-512 rows (DeepSeek's log says `ds4: CPU lane iq2_xs rows: AVX-512` when they
  apply).
- **RAM vs model size.** When the model is bigger than the RAM, the experts it does not hold are read from the
  SSD and the box is disk-bound: MiniMax-M3.1-Flash Maya-S (122 GB) on a 91 GB RAM / RX 9070 XT machine wrote
  6.1 tok/s with the disk as the limit (our single-card survey, 12-03). Keep the model files on NVMe, and note
  that the first answers after a start are the slowest while the page cache fills. `--conversation-cache-mib auto`
  sizes the parked-conversation RAM from what is free, under the `--conversation-cache-min-free-mib` floor.
- **Containers (LXC / VM).** A container's core and RAM limits are the first thing the engine gets wrong: it
  counts the host's cores for the pool unless confined (`taskset`, a cpuset), so set `--pool-workers` to the cores
  you actually gave it; DeepSeek's lane already uses only the CPUs the engine may run on. When the engine cannot
  see its cgroup limit, `--memory-limit-mib` tells it the RAM the container may use. Inside a container
  `nvidia-smi`'s process list shows the engine's pid as "Not Found" - PID namespaces, not a fault.

### One fast card

Our 12-03 single-card survey (one engine at a time, solo / two chats at once / a long read; RX 9070 XT 16 GB on a
Ryzen 7 9800X3D with 91 GB RAM, and one Tesla P40 24 GB on a Ryzen 5 3600 with 31 GB) says where each engine's
limit sits on a single card:

- **CPU-lane bound** (QFN 42.5 tok/s solo on the 9070 XT, GLM 19.4, DeepSeek 12.9, Ling 42.3): the card waits on
  the host, not the other way round. A second chat does **not** add throughput there (QFN duo 32.5 against 42.5
  solo); what helps is keeping more experts off the CPU - more of them on the card (`--expert-cache auto`,
  `--kv-resident` / KV streaming to free VRAM for experts), smaller quants for the cold ones.
- **Where the card idles, batching helps**: Hy4 +46% and DeepSeek +34% with two chats on the 9070 XT, Ling +24% on
  the P40 (GPU half idle: kernel-launch / host gaps).
- **The P40 itself** (one card, Ryzen 5 3600): QFN 33.2 tok/s compute-bound (no tensor cores, per-row math),
  Inkling 44.0 at the VRAM bandwidth, Ling 27.3 launch-gap bound. These are one-P40 numbers - not a multi-P40
  split's.

### Per architecture: what is automatic, what to leave alone

- **Turing (T4 / RTX 20, sm_75) and Volta (V100, sm_70): the exact kernel series are ON by default** since K1 -
  `SAGUARO_SM75_PERF`, `SAGUARO_SM75_STACK`, `SAGUARO_KQL`, `SAGUARO_SM75_Q8G`, `SAGUARO_GDN_KEYHEAD`,
  `SAGUARO_ARGMAX_ROWS_SM70` on a 7.5 card, `SAGUARO_SM70_TABLE` on a 7.0 card. They give bitwise the same
  tokens; leave them alone (`0` only for an A/B).
- **Pascal (P40 / P100, sm_60/61): the packed Q8 kernels are ON by default** since PA9 - `SAGUARO_Q8_SM60` /
  `SAGUARO_MTP_Q8_SM60` (not bitwise the exact kernels': float rounding only, `0` opts out) and `SAGUARO_PATTN_SM60`
  (1.3.2, bit for bit). The setup also writes the two Q8 keys for all-sm_6x PCs, so a P40 config's `"env"` still
  carries them. The exact twins (`SAGUARO_ATTN_V3`, `SAGUARO_ARGMAX_ROWS_SM61`, `SAGUARO_SM61_Q8ROWS1`) stay opt-in
  until `tools/card_tests/p40_sweep.sh` measures them. Our P40 figures are from **one** P40 (Ryzen 5 3600): 17.8 tok/s
  GSQ-RCO IQ3_S ([BENCHMARKS.md](BENCHMARKS.md)); the 2x P40 30.8 / 18.1 tok/s row is a user's report (#1, 2x Xeon
  E5-2697 v2).
- **Power caps cost little on these cards**: #1's 2x P40 at a 125 W cap kept its decode speed (30.8 tok/s, the
  user's measurement) - `--bench` your own cap rather than raising it.
- **RDNA4 (9070 XT)**: GLM's fused int8 prompt path is automatic on gfx1100 / gfx1151
  (`SAGUARO_GLM_PREFILL_FUSED`); the EXL3 prompt matrix kernels are opt-in (`EXL3_WMMA_GFX12=1`, and its
  floating-point results can differ from the portable path - [SETUP.md](SETUP.md#rdna4-exl3-prefill)).
- **Apple (Metal)**: unified memory - `SAGUARO_GLM_RAM_HEADROOM_GB` is the memory left free beside the expert
  pool; the Qwen setup there runs the two SSD-streaming quants ([METAL.md](METAL.md)).

## 3. Several conversations at once

The config's `"parallel"` (QFN: the server passes it as `--batch N`; MiniMax: `--parallel N`; GLM:
`SAGUARO_GLM_SEQS`). Batching pays where the cards idle and not where one card is already fed from RAM:

- 4x Tesla T4 (2x Xeon E5-2660 v2), Qwen3.8-Flash-Next UD-Q4_K_XL: **37.3** tok/s for one chat, **61.1** for two,
  **95.0** for four, counted together ([BENCHMARKS.md](BENCHMARKS.md)).
- Qwen4-35B-A3B on a layer split pipelines its conversations through the cards (1.2.13): on 4x Tesla T4, UD-Q4_K_XL,
  **1.22x** at two chats, **1.38x** at four, **1.70x** at eight over the cards taking turns - the
  [Qwen4 section](#qwen4-35b-a3b-on-several-gpus) above.
- One card with the experts outside VRAM: a second chat usually costs, not gains (the 12-03 survey above).
- The batch window is eight rows; above 8 the server says so and the engine adjusts, and `--batch-groups G`
  pipelines the slots through a split's GPUs.
- Priority: a request can ask `low` and waits for the model to be idle - the grace is
  `SAGUARO_PRIORITY_IDLE_S` (5 s), so a person's follow-up a few seconds after an answer finds the model where
  they left it.

## 4. Per engine: the keys that matter first

- **Qwen4-35B-A3B** ([SETTINGS.md](SETTINGS.md#qwen4-35b-a3b-saguaro-qfn), the
  [Qwen4 section](#qwen4-35b-a3b-on-several-gpus) above): the config's `"layer_split"` (the layer split), QFN's
  split tuning keys (several chats on a split - the Flash-Next section's rows), `--mtp` (drafting with the
  model's own MTP block), `--kv-resident` (the RAM spill), `"parallel"` (conversations at once).
- **Qwen3.8-Flash-Next** ([SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn)): `--prefill-pipe` (calibrated),
  `--pcie-frac`, `--pool-workers` / `--pool-cores` / `--host-core`, `SAGUARO_NUMA_POOL`, `--kv-resident`.
- **GLM-5.3-Flash** ([SETTINGS.md](SETTINGS.md#tuning-and-settings)): `SAGUARO_GLM_SPLIT` (`auto` prices every
  placement before loading), `SAGUARO_GLM_CPU_LANE` + `SAGUARO_GLM_PCIE_SHARE` (the calibration's two values),
  `SAGUARO_GLM_NUMA` and `SAGUARO_GLM_ROW_HALVES` (two sockets), `SAGUARO_GLM_READ_CHUNKS` (SSD reads).
- **DeepSeek-V4.1-Flash** ([SETTINGS.md](SETTINGS.md#deepseek-the-cpu-lanes-threads)): `--tp` (the GPU grouping,
  `--calibrate` measures it), `--cpu-threads`, `--mmap-experts`, `SAGUARO_DS4_CPU_LANE`.
- **MiniMax-M3.1-Flash** ([SETTINGS.md](SETTINGS.md#minimax-m31-flash)): `--chunk` and `--prefill-gemm` (the
  prefill calibration's two), `--tp`, `--parallel`, `--kv-cache`.
- **Hy4-Flash** ([HY4-FLASH.md](HY4-FLASH.md)): `--tp`, `--chunk`, `--reserve-gb`, `HY4_HOT` (the measured 4x T4
  config is `--tp 4 --chunk 2048 --reserve-gb 0.5` with `HY4_HOT=1`).
- **Ling-3.2-air** ([SETTINGS.md](SETTINGS.md#ling-32-air-saguaro-ling)): `SAGUARO_LING_ELASTIC_KV`,
  `SAGUARO_LING_YARN_ELASTIC`.
- **Inkling 2 Mini** ([INKLING2.md](INKLING2.md)): `SAGUARO_IK2_KV` (f16 / fp8), `SAGUARO_IK2_TIER_CACHE_MIN`
  (Windows offload plans).

## 5. What not to touch

- **Debug overrides of a calibrated value**: `SAGUARO_GLM_CPU_LANE`, `SAGUARO_DS4_CPU_LANE` / `--cpu-threads`,
  `SAGUARO_GLM_PCIE_SHARE`, `--pcie-frac`. They stop the engine's own measuring and keep your number; set them
  only to A/B against `--calibrate`.
- **Switches that change the answers** (their SETTINGS.md rows say so): `SAGUARO_MMQ_KQ`, `SAGUARO_BF16_TC`,
  `SAGUARO_SELECT_SM75`, `SAGUARO_MMQ_SWIGLU_Q8`, Turbo, `SAGUARO_GLM_DISK_SKIP_W` / `SAGUARO_GLM_DISK_SKIP_FROM`
  and `SAGUARO_DS4_DISK_SKIP_W` (they leave experts out of a token as an approximation).
- **K/V quantisation below int8**: `--kv q4_0` / `k8v4` (Qwen), `--kv-cache fp4` (MiniMax), `SAGUARO_IK2_KV fp8`
  round the attention differently and a few top tokens can differ. int8 or fp16 is the floor for a setup you have
  not re-checked by reading its answers.
- **The launcher's and server's own names**, never to set by hand: `SAGUARO_SWITCH`, `SAGUARO_RESERVE_RESTARTED`,
  `SAGUARO_NO_PRESET`.
- **Dead switches**: `SAGUARO_BATCH_READS_OVERTAKE` and `SAGUARO_PARK_STAGING_MIB` are read nowhere - a config
  that carries them can drop them.
