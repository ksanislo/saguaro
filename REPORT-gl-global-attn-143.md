# REPORT-gl-global-attn-143: Glimmer's global layers in a long prompt read, Tesla T4

Nothing ran on a card. Measured numbers below are older card runs; everything about the new kernel's speed is a prediction.

## What limits the kernel today

1. **The card is not filled.** A pass is 256 positions, a block takes 8, and a card of a pair has one K/V head: 32 blocks for
   40 SMs that hold two each, so 32 of 80 places. The older card run (bench/gl-speed1/rd-sus.out) shows it: 256 rows at 32K keys
   5,265 us = 6.4 TMAC/s, 512 rows at 7K keys (64 blocks) 1,429 us = 10.7 TMAC/s with the same kernel.
2. **A tile's work waits.** From the compiled kernel (nvdisasm): a warp runs about 1,280 instructions for 32 keys, 128 of them
   matrix products. The tile is loaded in four rounds that each wait for the card's memory; the INT4 unpack converts value
   by value (16 conversions a round; the programming guide gives 16 results a clock for conversions, 64 for FP32, 128 for
   FP16); each of the 16 weights a thread computes takes a branch and a full `expf`; two barriers a tile; and the kernel
   spills registers (96 bytes of stack).

Corrections to REPORT-gl-deep-read-143:
- It compares multiply-adds with operations. The attention does 5.2 T multiply-adds a second in the engine = 10.3 TFLOPS, about
  61 % of the dense matrices' 16.9, not a third.
- The unpack is not the main cost: FP16 records, which need none, took 5.7 us a tile against 6.3 for INT4 (same run).
- `GLM_READ_WIDE=512` is not a 1-4 % matter for this kernel: it doubles the blocks (10.7 against 6.4 TMAC/s above).
- The fit holds (it gives 610 s at 220K and 1,367 s at 380K; measured about 603 and 1,377). A free fit over all points of the long run gives
  1.45 ms + 11.5 ns x depth, so the depth term is 10.3-11.7 ns. That run had short chats beside it all the time and
  stood back 193 s for them. The kernel alone is 8.3 ns (13 layers x 5,265 us / 256 / 32K).

NVIDIA's documents used: CUDA programming guide 12.9.1 (8.4.1 throughput table, 8.4.3 barriers: 16 a clock, 20.6.4 shared memory of
Turing: 32 or 64 KB), PTX ISA (mma, ldmatrix, ex2). `memcpy_async` has hardware support only from compute capability 8.0, so on a T4 the
kernel does it by hand: the loads are issued a tile early into registers. NVIDIA publishes no latency for the matrix products.

## What changed (switch `GLM_READ_SPLIT=1`, off by default, one log line at load)

`kernels/glm_read_split.cuh` + `.hpp`, for global INT4 layers on compute capability 7.5 and later:
- the keys are cut into ranges (the decode's split-K partials and merge) so the blocks fill the SMs: 256 positions
  x 5 ranges = 80 blocks on 40 SMs; 22 positions x 40 ranges;
- 16 positions share a staged tile (one block an SM), two tile buffers in turn: one barrier a tile, the next load hidden
  behind the work;
- the unpack in packed FP16 arithmetic, no conversions; the weights by `ex2` without branches; the softmax rescales only
  when a score passes its reference by 4 (log2).
- 485 instructions a warp and tile instead of 1,280. Still 16 bytes of spill (4 loads a tile).
- Buffers: 10.6 MB a lane, 21.3 MB a card at 256 rows, booked in the plan. K/V format, append, local layers, P40, AMD and Mac paths: unchanged.

QFN's prompt attention is sparse (2,048 picked keys), so it has no answer for a dense read; the split comes from Glimmer's own decode.

## Expected

`scratch/k/sim.py` (not committed) steps one SM through the compiled instructions with their encoded waits, the guide's rates and guessed
latencies. For today's kernel it gives 5.1 us a tile alone and 6.4 with two blocks an SM; the card measured 5.2 and 6.3. For the new
one: 3.9 us for 16 positions at 1,590 MHz, about 21 TMAC/s. The T4 will not hold that clock: dense reads run at 1,000-1,250 MHz at 70 W.
At 1,050 MHz: about 14 TMAC/s, 2.2 x today's bench. With the engine's own loss (1.25 x) the depth term is about 4.7 ns.

| read | today | expected | range |
|---|---|---|---|
| 100K | 215 s | 188 s | 182-197 |
| 220K | 610 s | 475 s | 446-518 |
| 380K | 1,367 s | 960 s | 875-1,090 |

(1.64 ms a token + 4.7 ns x depth; range 3.5-6.5 ns.) The direction is close to certain, because the idle SMs are measured. The size is not: power draw is
unknown and the model was checked against the old kernel only. The other 1.64 ms a token are untouched, so
380K cannot go below 623 s this way. Short follow-ups in a long chat should gain most: 22 tokens at 200K take 3 blocks
today, about 0.4 s of attention, and should take a few hundredths of a second.

## Tests

- `glm_read_split_test` (new, CPU): 8,997 checks passed. It runs the kernel's own source on the host, a fiber a thread, with the
  matrix instructions written after the PTX description, against the exact softmax: 10 reads (up to 9 ranges, one and two K/V heads, RAM tier,
  sharp scores). Largest difference over RMS 1.2e-3 to 4.3e-3; 8.9e-3 for the sharp case, where the
  old unpack in the same kernel gives 1.1e-2. It cannot show races, timing or a wrong idea of the hardware.
- `glm_read_host_test`: 257 checks passed.
- `glm_kv_fmt_test`, `glm_attn_ref_test`, `glimmer_fixtures`: pass. The other Glimmer tests were not run.
- Builds: CUDA 13.1 sm_75 (`glimmer_model`, `glm_read_split_bench`, `glm_read_bench`) and CPU (`glimmer_model`). No engine binary was built or linked.
- sm_61 (nvcc 12.9): glm_read.cu and glm_attn.cu compile. HIP syntax: glm_read.cu, glm_attn.cu, glm_model.cpp pass (flags of the earlier configure). Metal: stub added, not compiled.
- `tools/card_tests/rc2_window/switches.json` pinned a stale line for GLM_TP_FUSE (256; it was 285, now 299): corrected.

## Card check (one free T4, under a minute, clocks locked)

    CUDA_VISIBLE_DEVICES=0 /data/llm/saguaro-q1-gl-global-attn-143/scratch/build-cuda/models/glimmer/glm_read_split_bench

It prints old and new time, TMAC/s and the distance from the exact softmax at 4K, 32K, 128K and 380K keys for 22 and 256
rows, the old kernel at 512 rows, then 6 s of each at 128K keys so that the power limit counts.
Pass: exit code 0 ("answers fine (0 off)") and the sustained split line at least 1.5 x the old one. Expected at 128K, 256 rows: old about
21,000 us, split 6,500-10,000 us.
Then a pair: `GLM_READ_SPLIT=1 GLM_READ_TIMING=1`, a 100K and a 220K read against the same without the switch, a needle question each and a
KL check (rounding differs, D-064).

## Open

- If the bench passes: try `GLM_READ_WIDE=512` with it, and the local layers in the same form (their 32 blocks do not fill the card either; about 3 % of a read).
- If the sustained gain is far below the first table's, power is the limit, and the next lever is fewer joules a product, not more filling.
