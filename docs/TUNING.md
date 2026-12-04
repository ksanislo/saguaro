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

- **`--prefill-pipe`, calibrated.** A split reads a prompt through its stages at once; `--prefill-pipe R` sizes the
  chunks to this PC's b/a in tokens, which `--calibrate` measures. Our 4x Tesla T4 box (2x Xeon E5-2660 v2) runs
  1536 for UD-Q4_K_XL and 6144 for Q8_0; an unmeasured PC gets `1`. On other multi-card boxes: try and `--bench`.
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

### CPU / RAM

- **The CPU expert pool.** The default is one worker per physical core but the host's (`--pool-workers`);
  `--pool-cores` pins the workers to exact logical processors, `--host-core` picks the host thread's core
  (`first`, `last`, `sibling`), `--pool-affinity auto` puts P-cores first on a hybrid CPU, and `--aux-cpus` says
  where the neither-pool-nor-host threads run. On 2+ sockets `SAGUARO_NUMA_POOL` splits the workers across the
  NUMA nodes (tried by default; `0` turns the split-try off) and `SAGUARO_NUMA_PLACE` places the experts' RAM
  copies on the GPU's node. GitHub #1's 2-socket Ivy Bridge box ran `--pool-workers 15` of 24 threads with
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
